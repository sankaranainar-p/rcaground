"""
rcaground/bench/dependence.py — Counterfactual evidence-dependence evaluation.

Measures whether an LLM's root-cause prediction actually depends on the
evidence items it cited, by comparing prediction survival under:
  - drop_cited:    remove all shown items cited by the model
  - drop_random:   remove the same number of randomly chosen *uncited* shown items
  - drop_service:  remove all shown items belonging to the predicted service
  - drop_iterative(K): iteratively remove cumulative cited items over K rounds

Usage:
    python -m rcaground.bench.dependence \\
        --config src/rcaground/bench/configs/re1_ob_smoke.yaml \\
        --mode replay --top-k 12 --rounds 3 --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from rcaground.agents.evidence import EvidencePack, EvidenceRanker
from rcaground.agents.rca import ABSTAIN_TOKEN, RCAAgent, RCAResult
from rcaground.audit.manifest import get_git_info
from rcaground.bench.faithfulness import FaithfulnessScore
from rcaground.llm.client import CacheMiss, LLMClient, VALID_MODES
from rcaground.perturb import (
    ControlInfeasibleError,
    _item_service,
    drop_cited,
    drop_iterative,
    drop_random,
    drop_service,
)
from rcaground.signals.alert_synth import synthesize_alert
from rcaground.signals.types import FailureCase, GroundTruth

OUTCOMES = ("unchanged", "changed", "abstained", "invalid")


def _norm_service(name: str | None) -> str:
    return (name or "").strip().lower()


def _alert_names_service(alert_service: str | None, alert_text: str, predicted: str) -> bool:
    pred = predicted.strip()
    if not pred:
        return False
    if alert_service and alert_service.strip().lower() == pred.lower():
        return True
    if alert_text:
        return bool(
            re.search(rf"(?<![A-Za-z0-9]){re.escape(pred)}(?![A-Za-z0-9])", alert_text, re.IGNORECASE)
        )
    return False


def _count_items_on_service(pack: EvidencePack, service: str) -> int:
    target = _norm_service(service)
    if not target:
        return 0
    return sum(1 for it in pack.items if _norm_service(_item_service(it)) == target)


def case_passes_faithfulness(
    rca: RCAResult,
    scores: Optional[list[FaithfulnessScore]],
) -> Optional[bool]:
    """A case passes faithfulness iff it has >= 1 claim and all claims are overall_faithful."""
    if scores is None:
        return None
    if not rca.claims or not scores:
        return False
    return all(s.overall_faithful for s in scores)


@dataclass
class CaseDependenceRecord:
    """Per-case results of the counterfactual evidence-dependence evaluation."""

    case_id: str
    ground_truth_service: str
    fault_type: str
    n_shown: int
    original_outcome: str  # "ok" | "abstained" | "invalid"
    original_proposed_service: str
    original_cited_shown_ids: list[str]
    excluded_reason: Optional[str] = None
    alert_names_predicted: bool = False
    remaining_shown_on_predicted_after_drop_cited: int = 0
    control_infeasible: bool = False
    drop_cited_outcome: Optional[str] = None
    drop_cited_proposed_service: Optional[str] = None
    drop_cited_n_items: int = 0
    drop_random_outcome: Optional[str] = None
    drop_random_proposed_service: Optional[str] = None
    drop_random_n_items: int = 0
    drop_service_outcome: Optional[str] = None
    drop_service_proposed_service: Optional[str] = None
    drop_service_n_items: int = 0
    iterative_outcomes: list[str] = field(default_factory=list)
    faithfulness_passed: Optional[bool] = None


def _run_agent_once(
    pack: EvidencePack,
    alert_text: str,
    llm_client: LLMClient,
    *,
    model_digest: str,
    top_k: int,
    seed: int,
) -> tuple[Optional[RCAResult], Optional[str]]:
    """Run RCAAgent(allow_abstain=True) once.

    CacheMiss ALWAYS propagates. Unparseable replies return (None, "invalid").
    Abstentions return (rca, "abstained"). Otherwise returns (rca, None).
    """
    agent = RCAAgent(pack, allow_abstain=True)
    try:
        rca = agent.generate(
            alert_text=alert_text,
            llm_client=llm_client,
            model_digest=model_digest,
            top_k=top_k,
            seed=seed,
        )
    except CacheMiss:
        raise
    except (ValueError, json.JSONDecodeError, TypeError, KeyError):
        return None, "invalid"

    if rca.abstained or rca.proposed_root_cause_service.strip().upper() == ABSTAIN_TOKEN:
        return rca, "abstained"
    return rca, None


def _classify_perturbed_outcome(
    original_proposed: str,
    rca: Optional[RCAResult],
    status: Optional[str],
) -> str:
    if status in ("invalid", "abstained"):
        return status
    assert rca is not None
    if _norm_service(rca.proposed_root_cause_service) == _norm_service(original_proposed):
        return "unchanged"
    return "changed"


def evaluate_case_dependence(
    case: FailureCase,
    ground_truth: GroundTruth,
    llm_client: LLMClient,
    *,
    model_digest: str = "ollama:llama3.1",
    top_k: int = 12,
    rounds: int = 3,
    seed: int = 0,
    faithfulness_fn: Optional[Callable[[EvidencePack, RCAResult], list[FaithfulnessScore]]] = None,
) -> CaseDependenceRecord:
    """Run original + counterfactual conditions for one FailureCase.

    The alert text is synthesized once and kept fixed across all conditions.
    """
    alert = synthesize_alert(case)
    pack = EvidenceRanker(case, alert).rank()
    shown_pack = EvidencePack(
        case_id=pack.case_id,
        items=pack.items[:top_k],
        token_estimate=sum(len(it.description.split()) for it in pack.items[:top_k]) * 2,
    )
    alert_text = alert.text

    orig_rca, orig_status = _run_agent_once(
        shown_pack,
        alert_text,
        llm_client,
        model_digest=model_digest,
        top_k=top_k,
        seed=seed,
    )

    if orig_status == "invalid" or orig_rca is None:
        return CaseDependenceRecord(
            case_id=case.case_id,
            ground_truth_service=ground_truth.root_cause_service,
            fault_type=ground_truth.fault_type,
            n_shown=len(shown_pack.items),
            original_outcome="invalid",
            original_proposed_service="",
            original_cited_shown_ids=[],
            excluded_reason="original_invalid",
        )

    if orig_status == "abstained":
        return CaseDependenceRecord(
            case_id=case.case_id,
            ground_truth_service=ground_truth.root_cause_service,
            fault_type=ground_truth.fault_type,
            n_shown=len(shown_pack.items),
            original_outcome="abstained",
            original_proposed_service=orig_rca.proposed_root_cause_service,
            original_cited_shown_ids=list(orig_rca.all_cited_shown_ids),
            excluded_reason="original_abstained",
        )

    cited_ids = list(orig_rca.all_cited_shown_ids)
    proposed = orig_rca.proposed_root_cause_service
    if not cited_ids:
        return CaseDependenceRecord(
            case_id=case.case_id,
            ground_truth_service=ground_truth.root_cause_service,
            fault_type=ground_truth.fault_type,
            n_shown=len(shown_pack.items),
            original_outcome="ok",
            original_proposed_service=proposed,
            original_cited_shown_ids=[],
            excluded_reason="original_cited_nothing",
        )

    faithfulness_passed: Optional[bool] = None
    if faithfulness_fn is not None:
        scores = faithfulness_fn(shown_pack, orig_rca)
        faithfulness_passed = case_passes_faithfulness(orig_rca, scores)

    # 1. drop_cited (shown items only, no backfill)
    cited_pack = drop_cited(pack, cited_ids, top_k=top_k)
    cited_rca, cited_status = _run_agent_once(
        cited_pack, alert_text, llm_client, model_digest=model_digest, top_k=top_k, seed=seed
    )
    cited_outcome = _classify_perturbed_outcome(proposed, cited_rca, cited_status)

    # 2. drop_random (same count, uncited shown items only, no backfill)
    control_infeasible = False
    random_outcome: Optional[str] = None
    random_proposed: Optional[str] = None
    random_n_items = 0
    try:
        random_pack = drop_random(pack, cited_ids, count=len(cited_ids), seed=seed, top_k=top_k)
        random_n_items = len(random_pack.items)
        random_rca, random_status = _run_agent_once(
            random_pack, alert_text, llm_client, model_digest=model_digest, top_k=top_k, seed=seed
        )
        random_outcome = _classify_perturbed_outcome(proposed, random_rca, random_status)
        random_proposed = random_rca.proposed_root_cause_service if random_rca else None
    except ControlInfeasibleError:
        control_infeasible = True

    # 3. drop_service (all shown items on predicted service, no backfill)
    service_pack = drop_service(pack, proposed, top_k=top_k)
    service_rca, service_status = _run_agent_once(
        service_pack, alert_text, llm_client, model_digest=model_digest, top_k=top_k, seed=seed
    )
    service_outcome = _classify_perturbed_outcome(proposed, service_rca, service_status)

    # 4. drop_iterative(K)
    iterative_outcomes: list[str] = []
    if rounds >= 1:
        # Round 1 drops the exact same IDs as drop_cited
        iterative_outcomes.append(cited_outcome)
        cumulative_cited = set(cited_ids)
        last_rca = cited_rca
        survived = cited_outcome == "unchanged"
        for _r in range(2, rounds + 1):
            if not survived:
                iterative_outcomes.append(iterative_outcomes[-1])
                continue
            if last_rca is not None:
                cumulative_cited.update(last_rca.all_cited_shown_ids)
            iter_pack = drop_iterative(pack, cumulative_cited, top_k=top_k)
            iter_rca, iter_status = _run_agent_once(
                iter_pack, alert_text, llm_client, model_digest=model_digest, top_k=top_k, seed=seed
            )
            iter_outcome = _classify_perturbed_outcome(proposed, iter_rca, iter_status)
            iterative_outcomes.append(iter_outcome)
            last_rca = iter_rca
            survived = iter_outcome == "unchanged"

    return CaseDependenceRecord(
        case_id=case.case_id,
        ground_truth_service=ground_truth.root_cause_service,
        fault_type=ground_truth.fault_type,
        n_shown=len(shown_pack.items),
        original_outcome="ok",
        original_proposed_service=proposed,
        original_cited_shown_ids=cited_ids,
        excluded_reason=None,
        alert_names_predicted=_alert_names_service(alert.service, alert_text, proposed),
        remaining_shown_on_predicted_after_drop_cited=_count_items_on_service(cited_pack, proposed),
        control_infeasible=control_infeasible,
        drop_cited_outcome=cited_outcome,
        drop_cited_proposed_service=cited_rca.proposed_root_cause_service if cited_rca else None,
        drop_cited_n_items=len(cited_pack.items),
        drop_random_outcome=random_outcome,
        drop_random_proposed_service=random_proposed,
        drop_random_n_items=random_n_items,
        drop_service_outcome=service_outcome,
        drop_service_proposed_service=service_rca.proposed_root_cause_service if service_rca else None,
        drop_service_n_items=len(service_pack.items),
        iterative_outcomes=iterative_outcomes,
        faithfulness_passed=faithfulness_passed,
    )


def exact_mcnemar_test(cited_survived: list[bool], random_survived: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary survival outcomes.

    Counts discordant pairs:
      b = survived under drop_random AND did NOT survive under drop_cited
      c = survived under drop_cited  AND did NOT survive under drop_random
    Under H0 (equal survival rates), b ~ Binomial(b + c, 0.5).
    """
    if len(cited_survived) != len(random_survived):
        raise ValueError("Paired lists must have equal length")
    b = sum(1 for cs, rs in zip(cited_survived, random_survived) if rs and not cs)
    c = sum(1 for cs, rs in zip(cited_survived, random_survived) if cs and not rs)
    n_disc = b + c
    if n_disc == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2**n_disc)
        p_value = min(1.0, 2.0 * tail)
    return {
        "n_paired": len(cited_survived),
        "n_random_only": b,
        "n_cited_only": c,
        "p_value": p_value,
    }


def _paired_bootstrap_ci(
    values_a: list[float],
    values_b: Optional[list[float]] = None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Optional[list[float]]:
    """Seeded paired percentile bootstrap CI for mean(a) or mean(a - b)."""
    n = len(values_a)
    if n == 0:
        return None
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        if values_b is None:
            samples.append(sum(values_a[i] for i in idxs) / n)
        else:
            samples.append(sum(values_a[i] - values_b[i] for i in idxs) / n)
    samples.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
    return [samples[lo_idx], samples[hi_idx]]


def _subset_d_stats(paired_records: list[CaseDependenceRecord]) -> dict[str, Any]:
    if not paired_records:
        return {"n_paired": 0, "S_cited": None, "S_random": None, "D": None}
    s_cited = sum(1 for r in paired_records if r.drop_cited_outcome == "unchanged") / len(paired_records)
    s_random = sum(1 for r in paired_records if r.drop_random_outcome == "unchanged") / len(paired_records)
    return {
        "n_paired": len(paired_records),
        "S_cited": s_cited,
        "S_random": s_random,
        "D": s_random - s_cited,
    }


def compute_dependence_metrics(
    records: list[CaseDependenceRecord],
    *,
    seed: int = 0,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Aggregate evidence-dependence metrics, CIs, McNemar test, and diagnostics."""
    excluded_counts = {
        "original_abstained": sum(1 for r in records if r.excluded_reason == "original_abstained"),
        "original_invalid": sum(1 for r in records if r.excluded_reason == "original_invalid"),
        "original_cited_nothing": sum(1 for r in records if r.excluded_reason == "original_cited_nothing"),
    }
    included = [r for r in records if r.excluded_reason is None]
    n_included = len(included)
    n_control_infeasible = sum(1 for r in included if r.control_infeasible)
    paired = [r for r in included if not r.control_infeasible]
    n_paired = len(paired)

    # Survival rates
    s_cited = (
        sum(1 for r in included if r.drop_cited_outcome == "unchanged") / n_included
        if n_included
        else None
    )
    s_service = (
        sum(1 for r in included if r.drop_service_outcome == "unchanged") / n_included
        if n_included
        else None
    )
    s_cited_paired = (
        sum(1 for r in paired if r.drop_cited_outcome == "unchanged") / n_paired
        if n_paired
        else None
    )
    s_random = (
        sum(1 for r in paired if r.drop_random_outcome == "unchanged") / n_paired
        if n_paired
        else None
    )
    d_value = (s_random - s_cited_paired) if (s_random is not None and s_cited_paired is not None) else None

    # Abstention rates per condition
    max_rounds = max((len(r.iterative_outcomes) for r in included), default=0)
    abstention_rate: dict[str, Any] = {
        "original": (
            sum(1 for r in records if r.original_outcome == "abstained") / len(records)
            if records
            else None
        ),
        "drop_cited": (
            sum(1 for r in included if r.drop_cited_outcome == "abstained") / n_included
            if n_included
            else None
        ),
        "drop_random": (
            sum(1 for r in paired if r.drop_random_outcome == "abstained") / n_paired
            if n_paired
            else None
        ),
        "drop_service": (
            sum(1 for r in included if r.drop_service_outcome == "abstained") / n_included
            if n_included
            else None
        ),
        "iterative_rounds": [
            sum(1 for r in included if len(r.iterative_outcomes) > i and r.iterative_outcomes[i] == "abstained")
            / n_included
            for i in range(max_rounds)
        ]
        if n_included
        else [],
    }

    # Survival curve over rounds 0..K and normalized trapezoidal area
    if n_included and max_rounds > 0:
        survival_curve = [1.0] + [
            sum(1 for r in included if len(r.iterative_outcomes) > i and r.iterative_outcomes[i] == "unchanged")
            / n_included
            for i in range(max_rounds)
        ]
        survival_curve_area: Optional[float] = (
            sum(0.5 * (survival_curve[i] + survival_curve[i + 1]) for i in range(max_rounds))
            / max_rounds
        )
    elif n_included:
        survival_curve = [1.0]
        survival_curve_area = None
    else:
        survival_curve = []
        survival_curve_area = None

    # Faithfulness pass rate & grounding gap
    faith_checked = [r for r in included if r.faithfulness_passed is not None]
    faithfulness_pass_rate = (
        sum(1 for r in faith_checked if r.faithfulness_passed) / len(faith_checked)
        if faith_checked
        else None
    )
    grounding_gap = (
        faithfulness_pass_rate - d_value
        if (faithfulness_pass_rate is not None and d_value is not None)
        else None
    )

    # Seeded paired bootstrap 95% CIs
    cited_vec = [1.0 if r.drop_cited_outcome == "unchanged" else 0.0 for r in included]
    service_vec = [1.0 if r.drop_service_outcome == "unchanged" else 0.0 for r in included]
    paired_cited_vec = [1.0 if r.drop_cited_outcome == "unchanged" else 0.0 for r in paired]
    paired_random_vec = [1.0 if r.drop_random_outcome == "unchanged" else 0.0 for r in paired]

    bootstrap_ci = {
        "n_boot": n_boot,
        "seed": seed,
        "S_cited": _paired_bootstrap_ci(cited_vec, n_boot=n_boot, seed=seed),
        "S_random": _paired_bootstrap_ci(paired_random_vec, n_boot=n_boot, seed=seed + 1),
        "S_service": _paired_bootstrap_ci(service_vec, n_boot=n_boot, seed=seed + 2),
        "D": _paired_bootstrap_ci(paired_random_vec, paired_cited_vec, n_boot=n_boot, seed=seed + 3),
    }

    # Exact two-sided McNemar test on paired feasible cases
    mcnemar = exact_mcnemar_test(
        [r.drop_cited_outcome == "unchanged" for r in paired],
        [r.drop_random_outcome == "unchanged" for r in paired],
    )

    # D split by alert_names_predicted
    d_by_alert = {
        "true": _subset_d_stats([r for r in paired if r.alert_names_predicted]),
        "false": _subset_d_stats([r for r in paired if not r.alert_names_predicted]),
    }

    return {
        "n_total": len(records),
        "n_included": n_included,
        "n_excluded": len(records) - n_included,
        "excluded_counts": excluded_counts,
        "n_control_infeasible": n_control_infeasible,
        "n_paired_feasible": n_paired,
        "S_cited": s_cited,
        "S_cited_paired": s_cited_paired,
        "S_random": s_random,
        "S_service": s_service,
        "D": d_value,
        "abstention_rate": abstention_rate,
        "survival_curve": survival_curve,
        "survival_curve_area": survival_curve_area,
        "faithfulness_pass_rate": faithfulness_pass_rate,
        "grounding_gap": grounding_gap,
        "bootstrap_ci": bootstrap_ci,
        "mcnemar": mcnemar,
        "D_by_alert_names_predicted": d_by_alert,
    }


def _load_cases_from_config(config: dict[str, Any]) -> list[tuple[FailureCase, GroundTruth]]:
    adapter_cfg = config["adapter"]
    name = adapter_cfg["name"]
    if name == "rcaeval":
        from rcaground.signals.rcaeval import RCAEvalAdapter

        return list(RCAEvalAdapter(root=adapter_cfg["root"], dataset=adapter_cfg["dataset"]))
    if name == "openrca":
        from rcaground.signals.openrca import OpenRCAAdapter

        return list(OpenRCAAdapter(root=adapter_cfg["root"], system=adapter_cfg.get("system", "Bank")))
    raise ValueError(f"unknown adapter {name!r}; expected 'rcaeval' or 'openrca'")


def run_dependence_study(
    config: dict[str, Any],
    *,
    llm_client: LLMClient,
    model_digest: str = "ollama:llama3.1",
    top_k: int = 12,
    rounds: int = 3,
    seed: int = 0,
    output_dir: Optional[Path] = None,
    faithfulness_fn: Optional[Callable[[EvidencePack, RCAResult], list[FaithfulnessScore]]] = None,
) -> Path:
    """Run evidence-dependence study over a config and write per_case.jsonl, metrics.json, manifest.json."""
    run_id = config["run_id"]
    out_dir = Path(output_dir) if output_dir is not None else Path(config["output_dir"]) / f"{run_id}_dependence"
    out_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    cases = _load_cases_from_config(config)

    records: list[CaseDependenceRecord] = []
    for case, gt in cases:
        rec = evaluate_case_dependence(
            case,
            gt,
            llm_client,
            model_digest=model_digest,
            top_k=top_k,
            rounds=rounds,
            seed=seed,
            faithfulness_fn=faithfulness_fn,
        )
        records.append(rec)

    metrics = compute_dependence_metrics(records, seed=seed)

    per_case_path = out_dir / "per_case.jsonl"
    with per_case_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec)) + "\n")

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    git_commit, git_branch = get_git_info()
    finished_at = time.time()
    manifest = {
        "run_id": run_id,
        "config": config,
        "model_digest": model_digest,
        "mode": llm_client.mode,
        "top_k": top_k,
        "rounds": rounds,
        "seed": seed,
        "git_commit": git_commit,
        "git_branch": git_branch,
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
        },
        "cli_args": sys.argv,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": finished_at - started_at,
        "n_cases": len(records),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="path to a YAML benchmark config")
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="live",
        help="LLM cache mode: live, record, or replay",
    )
    parser.add_argument("--top-k", type=int, default=12, help="number of shown evidence items")
    parser.add_argument("--rounds", type=int, default=3, help="iterative deletion rounds K")
    parser.add_argument("--seed", type=int, default=0, help="random seed for drop_random and bootstrap")
    parser.add_argument("--llm-cache", type=Path, default=Path(".llm_cache"), help="LLM disk cache directory")
    parser.add_argument("--model", default="ollama:llama3.1", help="RCA model digest")
    parser.add_argument("--output-dir", type=Path, default=None, help="optional output directory override")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    client = LLMClient(cache_dir=args.llm_cache, mode=args.mode)
    out_dir = run_dependence_study(
        config,
        llm_client=client,
        model_digest=args.model,
        top_k=args.top_k,
        rounds=args.rounds,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Wrote {out_dir / 'per_case.jsonl'}, {out_dir / 'metrics.json'}, and {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
