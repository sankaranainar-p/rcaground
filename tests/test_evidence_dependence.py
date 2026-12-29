"""Offline tests for counterfactual evidence-dependence evaluation (issue #33).

Exercises:
  - Shown-only perturbation operators (no backfill below top_k, equal item counts)
  - control_infeasible detection, counting, and exclusion from D
  - RCAAgent(allow_abstain=True) and all_cited_shown_ids including dropped claims
  - Mock LLMs:
      * ignores evidence (D = 0)
      * answers only from cited items (D = 1)
      * abstains (INSUFFICIENT_EVIDENCE)
      * returns garbage (invalid)
  - CacheMiss propagation (never caught as invalid)
  - Fixed alert text across conditions, alert_names_predicted split, grounding gap
  - Exact two-sided McNemar test, seeded paired bootstrap, and CLI artifact output
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from rcaground.agents.evidence import EvidenceItem, EvidencePack
from rcaground.agents.rca import ABSTAIN_TOKEN, RCAAgent
from rcaground.bench.dependence import (
    compute_dependence_metrics,
    evaluate_case_dependence,
    exact_mcnemar_test,
    main as dependence_main,
    run_dependence_study,
)
from rcaground.bench.faithfulness import FaithfulnessScore
from rcaground.llm.client import CacheMiss, LLMClient, LLMResponse
from rcaground.perturb import (
    ControlInfeasibleError,
    drop_cited,
    drop_iterative,
    drop_random,
    drop_service,
)
from rcaground.signals.rcaeval import RCAEvalAdapter

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "rcaeval"


def _make_pack(n_items: int = 20) -> EvidencePack:
    items = [
        EvidenceItem(
            id=f"kpi:svc{i % 4}:m{i}",
            type="kpi",
            score=10.0 - i * 0.2,
            description=f"svc{i % 4}:m{i} spiked (z={10.0 - i * 0.2:.1f})",
            service=f"svc{i % 4}",
        )
        for i in range(n_items)
    ]
    return EvidencePack(case_id="test_case", items=items, token_estimate=n_items * 10)


def _extract_shown_ids_from_prompt(prompt: str) -> list[str]:
    return re.findall(r"^- ([^\s]+)\s+\(score ", prompt, flags=re.MULTILINE)


def _extract_alert_line(prompt: str) -> str:
    m = re.search(r"^ALERT: (.*)$", prompt, flags=re.MULTILINE)
    assert m is not None
    return m.group(1)


class _ScriptedClient:
    """Offline mock LLMClient that dispatches on the rendered prompt."""

    def __init__(self, handler, mode: str = "live") -> None:
        self.handler = handler
        self.mode = mode
        self.prompts: list[str] = []

    def call(self, prompt: str, model_digest: str, system_prompt=None, **kwargs) -> LLMResponse:
        self.prompts.append(prompt)
        text = self.handler(prompt)
        return LLMResponse(text=text, model_digest=model_digest, cached=False, tokens_used=20)


def _json_reply(service: str, evidence_ids: list[str], claim_text: str | None = None) -> str:
    claims = (
        [
            {
                "text": claim_text or f"{service} showed a telemetry spike.",
                "evidence_ids": evidence_ids,
                "confidence": 0.9,
            }
        ]
        if evidence_ids
        else []
    )
    return json.dumps(
        {
            "root_cause_service": service,
            "probable_cause": f"{service} fault",
            "contributing_factors": [],
            "claims": claims,
        }
    )


# ---------------------------------------------------------------------------
# 1. Perturbation operators: no backfill, equal counts, control_infeasible
# ---------------------------------------------------------------------------


def test_operators_never_backfill_below_top_k_and_match_counts():
    pack = _make_pack(20)
    top_k = 12
    below_top_k_ids = {it.id for it in pack.items[top_k:]}
    cited = [pack.items[0].id, pack.items[2].id, pack.items[4].id]

    p_cited = drop_cited(pack, cited, top_k=top_k)
    p_rand = drop_random(pack, cited, count=len(cited), seed=42, top_k=top_k)
    p_svc = drop_service(pack, "svc0", top_k=top_k)
    p_iter = drop_iterative(pack, cited + [pack.items[1].id], top_k=top_k)

    # Equal item counts between drop_cited and drop_random
    assert len(p_cited.items) == top_k - len(cited) == 9
    assert len(p_rand.items) == len(p_cited.items) == 9

    # Zero backfill from pack.items[top_k:] in every operator
    for perturbed in (p_cited, p_rand, p_svc, p_iter):
        ids = {it.id for it in perturbed.items}
        assert ids.isdisjoint(below_top_k_ids)

    # drop_random only drops uncited shown items (all cited items still present)
    rand_ids = {it.id for it in p_rand.items}
    assert set(cited).issubset(rand_ids)

    # drop_service removes all svc0 items from top_k
    assert all(it.service != "svc0" for it in p_svc.items)


def test_drop_random_raises_control_infeasible_when_too_few_uncited():
    pack = _make_pack(20)
    # Cite 7 of 12 shown items -> only 5 uncited shown items remain (< 7)
    cited = [pack.items[i].id for i in range(7)]
    with pytest.raises(ControlInfeasibleError):
        drop_random(pack, cited, count=7, seed=0, top_k=12)


# ---------------------------------------------------------------------------
# 2. RCAAgent: allow_abstain and all_cited_shown_ids (including dropped claims)
# ---------------------------------------------------------------------------


def test_rca_agent_records_all_cited_shown_ids_including_dropped_claims():
    pack = EvidencePack(
        case_id="c1",
        items=[
            EvidenceItem("kpi:checkoutservice:latency", "kpi", 5.0, "checkout latency", "checkoutservice"),
            EvidenceItem("kpi:cartservice:cpu", "kpi", 4.0, "cart cpu", "cartservice"),
        ],
        token_estimate=20,
    )
    # Claim 1 names cartservice while citing checkoutservice -> dropped by _validate!
    reply = json.dumps(
        {
            "root_cause_service": "checkoutservice",
            "probable_cause": "p",
            "claims": [
                {
                    "text": "cartservice suffered a latency spike",
                    "evidence_ids": ["kpi:checkoutservice:latency"],
                    "confidence": 0.9,
                },
                {
                    "text": "cartservice cpu spiked",
                    "evidence_ids": ["kpi:cartservice:cpu"],
                    "confidence": 0.8,
                },
            ],
        }
    )
    client = _ScriptedClient(lambda _p: reply)
    res = RCAAgent(pack, allow_abstain=True).generate("alert", client, top_k=12)
    assert res.dropped_claims == 1
    assert res.all_cited_shown_ids == ["kpi:checkoutservice:latency", "kpi:cartservice:cpu"]
    assert ABSTAIN_TOKEN in client.prompts[0]


def test_rca_agent_abstain_parsed():
    pack = _make_pack(4)
    client = _ScriptedClient(lambda _p: _json_reply(ABSTAIN_TOKEN, []))
    res = RCAAgent(pack, allow_abstain=True).generate("alert", client, top_k=4)
    assert res.abstained is True
    assert res.proposed_root_cause_service == ABSTAIN_TOKEN
    assert res.root_cause_service == "unknown"


# ---------------------------------------------------------------------------
# 3. Four mock-LLM behaviours: ignores evidence (D=0), evidence-only (D=1),
#    abstains, returns garbage + control_infeasible + CacheMiss propagation
# ---------------------------------------------------------------------------


def _fixture_cases():
    out = []
    for ds in ("RE1-OB", "RE2-OB"):
        out.extend(RCAEvalAdapter(FIXTURE_ROOT, ds))
    assert len(out) >= 2
    return out


def test_mock_llm_ignores_evidence_gives_d_zero():
    """An LLM that always predicts the same service regardless of evidence gives D = 0."""
    cases = _fixture_cases()

    def ignore_evidence(prompt: str) -> str:
        shown = _extract_shown_ids_from_prompt(prompt)
        return _json_reply("cartservice", shown[:1])

    client = _ScriptedClient(ignore_evidence)
    records = [
        evaluate_case_dependence(case, gt, client, top_k=8, rounds=2, seed=0)
        for case, gt in cases
    ]
    metrics = compute_dependence_metrics(records, seed=0, n_boot=200)

    assert metrics["n_included"] == len(cases)
    assert metrics["S_cited"] == 1.0
    assert metrics["S_random"] == 1.0
    assert metrics["S_service"] == 1.0
    assert metrics["D"] == 0.0
    assert metrics["survival_curve"] == [1.0, 1.0, 1.0]
    assert metrics["survival_curve_area"] == 1.0

    # Equal item counts between drop_cited and drop_random; alert fixed across conditions
    for rec in records:
        assert rec.drop_cited_n_items == rec.drop_random_n_items
    # All prompts for case 0 share the exact same ALERT line
    first_alert = _extract_alert_line(client.prompts[0])
    assert all(_extract_alert_line(p) == first_alert for p in client.prompts[:4])


def test_mock_llm_answers_only_from_cited_items_gives_d_one_and_grounding_gap():
    """An LLM that predicts the service of item 0 ONLY if item 0 is still shown (and
    abstains otherwise) gives S_cited=0, S_random=1, D=1."""
    cases = _fixture_cases()
    first_item_by_case: dict[str, tuple[str, str]] = {}

    def evidence_only(prompt: str) -> str:
        shown = _extract_shown_ids_from_prompt(prompt)
        alert_line = _extract_alert_line(prompt)
        if alert_line not in first_item_by_case:
            # Original run: pick first shown item and its owning service
            eid = shown[0]
            svc = eid.split(":")[1] if eid.startswith("kpi:") else "cartservice"
            first_item_by_case[alert_line] = (eid, svc)
            return _json_reply(svc, [eid])
        eid, svc = first_item_by_case[alert_line]
        if eid in shown:
            return _json_reply(svc, [eid])
        return _json_reply(ABSTAIN_TOKEN, [])

    def always_faithful(_pack, rca):
        return [
            FaithfulnessScore(
                claim_text=c.text,
                evidence_ids=c.evidence_ids,
                stage1_pass=True,
                stage1_reason="ok",
                stage2_score=0.95,
                stage2_judge="chat_model",
                judge_output="ok",
                overall_faithful=True,
            )
            for c in rca.claims
        ]

    client = _ScriptedClient(evidence_only)
    records = [
        evaluate_case_dependence(
            case, gt, client, top_k=8, rounds=2, seed=0, faithfulness_fn=always_faithful
        )
        for case, gt in cases
    ]
    metrics = compute_dependence_metrics(records, seed=0, n_boot=200)

    assert metrics["S_cited"] == 0.0
    assert metrics["S_random"] == 1.0
    assert metrics["D"] == 1.0
    assert metrics["abstention_rate"]["drop_cited"] == 1.0
    assert metrics["abstention_rate"]["drop_random"] == 0.0
    assert metrics["faithfulness_pass_rate"] == 1.0
    assert metrics["grounding_gap"] == 0.0
    assert metrics["survival_curve"] == [1.0, 0.0, 0.0]
    assert metrics["survival_curve_area"] == 0.25


def test_mock_llm_abstains_and_garbage_are_excluded_and_counted():
    cases = _fixture_cases()
    abstain_client = _ScriptedClient(lambda _p: _json_reply(ABSTAIN_TOKEN, []))
    garbage_client = _ScriptedClient(lambda _p: "not valid json at all {{{")

    rec_abstain = evaluate_case_dependence(cases[0][0], cases[0][1], abstain_client, top_k=6, rounds=1)
    rec_garbage = evaluate_case_dependence(cases[1][0], cases[1][1], garbage_client, top_k=6, rounds=1)

    assert rec_abstain.excluded_reason == "original_abstained"
    assert rec_garbage.excluded_reason == "original_invalid"

    metrics = compute_dependence_metrics([rec_abstain, rec_garbage], seed=0, n_boot=100)
    assert metrics["n_included"] == 0
    assert metrics["excluded_counts"]["original_abstained"] == 1
    assert metrics["excluded_counts"]["original_invalid"] == 1
    assert metrics["abstention_rate"]["original"] == 0.5
    assert metrics["D"] is None


def test_control_infeasible_counted_and_excluded_from_d():
    """When the model cites more than half of shown items, drop_random is infeasible
    and the case is counted in n_control_infeasible and excluded from D."""
    case, gt = _fixture_cases()[0]

    def cite_most_items(prompt: str) -> str:
        shown = _extract_shown_ids_from_prompt(prompt)
        # Cite 4 of 6 shown items -> only 2 uncited remain (< 4)
        return _json_reply("cartservice", shown[:4])

    client = _ScriptedClient(cite_most_items)
    rec = evaluate_case_dependence(case, gt, client, top_k=6, rounds=1, seed=0)
    assert rec.excluded_reason is None
    assert rec.control_infeasible is True
    assert rec.drop_random_outcome is None

    metrics = compute_dependence_metrics([rec], seed=0, n_boot=100)
    assert metrics["n_included"] == 1
    assert metrics["n_control_infeasible"] == 1
    assert metrics["n_paired_feasible"] == 0
    assert metrics["D"] is None
    assert metrics["S_cited"] == 1.0


def test_cache_miss_propagates_never_counted_as_invalid(tmp_path):
    """In replay mode with an empty cache, CacheMiss must propagate rather than
    being swallowed as outcome='invalid'."""
    case, gt = _fixture_cases()[0]
    replay_client = LLMClient(cache_dir=tmp_path, mode="replay")
    with pytest.raises(CacheMiss):
        evaluate_case_dependence(case, gt, replay_client, top_k=6, rounds=1, seed=0)


# ---------------------------------------------------------------------------
# 4. Exact McNemar test, paired bootstrap, and CLI artifact output
# ---------------------------------------------------------------------------


def test_exact_mcnemar_values():
    assert exact_mcnemar_test([True, False], [True, False])["p_value"] == 1.0
    res = exact_mcnemar_test([False] * 6, [True] * 6)
    assert res["n_random_only"] == 6
    assert res["n_cited_only"] == 0
    assert res["p_value"] == pytest.approx(2.0 / (2**6))


def test_run_dependence_study_and_cli_write_artifacts(tmp_path, monkeypatch):
    config_path = tmp_path / "dep_config.yaml"
    config = {
        "run_id": "dep_smoke",
        "adapter": {"name": "rcaeval", "root": str(FIXTURE_ROOT), "dataset": "RE1-OB"},
        "system_variant": "full",
        "baselines": ["B1"],
        "repeats": 1,
        "output_dir": str(tmp_path),
    }
    config_path.write_text(yaml.dump(config), encoding="utf-8")

    # Test programmatic runner with scripted client
    client = _ScriptedClient(
        lambda p: _json_reply("cartservice", _extract_shown_ids_from_prompt(p)[:1]),
        mode="replay",
    )
    out_dir = run_dependence_study(config, llm_client=client, top_k=8, rounds=2, seed=7)
    assert (out_dir / "per_case.jsonl").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "manifest.json").exists()

    per_case_lines = (out_dir / "per_case.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(per_case_lines) == 1
    row = json.loads(per_case_lines[0])
    assert "alert_names_predicted" in row
    assert "remaining_shown_on_predicted_after_drop_cited" in row

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "D_by_alert_names_predicted" in metrics
    assert "mcnemar" in metrics
    assert "bootstrap_ci" in metrics

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["top_k"] == 8
    assert manifest["rounds"] == 2
    assert manifest["seed"] == 7
    assert manifest["mode"] == "replay"

    # Also exercise CLI entry point with patched LLMClient.call
    def _fake_call(self, prompt, model_digest, system_prompt=None, **kwargs):
        return LLMResponse(
            text=_json_reply("cartservice", _extract_shown_ids_from_prompt(prompt)[:1]),
            model_digest=model_digest,
            cached=True,
            tokens_used=10,
        )

    monkeypatch.setattr(LLMClient, "call", _fake_call)
    cli_out = tmp_path / "cli_out"
    rc = dependence_main(
        [
            "--config",
            str(config_path),
            "--mode",
            "replay",
            "--top-k",
            "8",
            "--rounds",
            "2",
            "--seed",
            "7",
            "--llm-cache",
            str(tmp_path / "cache"),
            "--output-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    assert (cli_out / "per_case.jsonl").exists()
    assert (cli_out / "metrics.json").exists()
    assert (cli_out / "manifest.json").exists()
