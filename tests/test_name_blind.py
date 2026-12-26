"""Tests for rcaground.perturb.anonymize and run_benchmark --name-blind mode."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import networkx as nx
import pytest
import yaml

from rcaground.agents.evidence import EvidenceRanker
from rcaground.bench.baselines.rules import rank as b1_rank
from rcaground.bench.run_benchmark import main as bench_main
from rcaground.bench.run_benchmark import run_one_baseline
from rcaground.perturb import (
    anonymize,
    anonymize_alert,
    anonymize_evidence_pack,
    deanonymize_ranking,
)
from rcaground.signals.alert_synth import synthesize_alert
from rcaground.signals.rcaeval import RCAEvalAdapter
from rcaground.signals.types import FailureCase, LogEvent, MetricSeries, Span

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "rcaeval"


def _all_strings(obj) -> list[str]:
    """Recursively collect every string value from a FailureCase or nested container."""
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_all_strings(k))
            out.extend(_all_strings(v))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            out.extend(_all_strings(item))
    elif isinstance(obj, nx.DiGraph):
        for node, attrs in obj.nodes(data=True):
            out.extend(_all_strings(node))
            out.extend(_all_strings(attrs))
        for u, v, attrs in obj.edges(data=True):
            out.extend(_all_strings(u))
            out.extend(_all_strings(v))
            out.extend(_all_strings(attrs))
    elif isinstance(obj, FailureCase):
        out.extend(_all_strings(obj.case_id))
        out.extend(_all_strings(obj.dataset))
        out.extend(_all_strings(obj.system))
        out.extend(_all_strings(obj.metrics))
        out.extend(_all_strings(obj.logs))
        out.extend(_all_strings(obj.traces))
        out.extend(_all_strings(obj.topology))
    elif isinstance(obj, MetricSeries):
        out.append(obj.key)
    elif isinstance(obj, LogEvent):
        out.extend([obj.service, obj.message, obj.template])
        out.extend(_all_strings(obj.raw))
    elif isinstance(obj, Span):
        out.extend([obj.span_id, obj.trace_id, obj.service, obj.operation])
        if obj.parent_span_id is not None:
            out.append(obj.parent_span_id)
    return out


def _synthetic_edge_case() -> FailureCase:
    """Case exercising prefix collisions (cart vs cartservice), pod names
    (cartservice-7d9f), RE1-SS keys (carts_container-cpu), logs, spans, and topology."""
    topo = nx.DiGraph()
    topo.add_edge("frontend", "cartservice", protocol="grpc")
    topo.add_edge("cartservice", "cart", protocol="tcp")

    metrics = {
        "cart:cpu": MetricSeries("cart:cpu", (1, 2, 3, 4), (0.1, 0.1, 0.2, 0.2)),
        "cartservice:cpu": MetricSeries("cartservice:cpu", (1, 2, 3, 4), (0.2, 0.2, 0.9, 0.95)),
        "cartservice:latency": MetricSeries("cartservice:latency", (1, 2, 3, 4), (10.0, 10.0, 500.0, 600.0)),
        "frontend:mem": MetricSeries("frontend:mem", (1, 2, 3, 4), (0.5, 0.5, 0.5, 0.5)),
        "cluster:carts_container-cpu": MetricSeries(
            "cluster:carts_container-cpu", (1, 2, 3, 4), (0.1, 0.1, 0.8, 0.85)
        ),
    }
    logs = [
        LogEvent(
            time=3,
            service="cartservice",
            message="pod cartservice-7d9f failed calling cart over grpc from frontend",
            template="pod cartservice-<*> failed calling cart over grpc from frontend",
            template_hash="abcd1234",
            level="ERROR",
            raw={"pod": "cartservice-7d9f", "peer": "cart"},
        )
    ]
    traces = [
        Span(
            span_id="s1",
            trace_id="t1",
            service="frontend",
            operation="POST /cartservice/checkout",
            start_time_ms=1000,
            duration_us=50000,
            status_code=500.0,
        ),
        Span(
            span_id="s2",
            trace_id="t1",
            service="cartservice",
            operation="cartservice.AddItem -> cart",
            start_time_ms=1010,
            duration_us=45000,
            status_code=500.0,
            parent_span_id="s1",
        ),
    ]
    return FailureCase(
        case_id="RE1-OB_cartservice_cpu_1",
        dataset="RE1-OB",
        system="online_boutique",
        metrics=metrics,
        logs=logs,
        traces=traces,
        topology=topo,
    )


def test_anonymize_mapping_consistent_invertible_and_sorted():
    case = _synthetic_edge_case()
    anon, mapping = anonymize(case, seed=0)

    # Sorted order preserved: cart < carts < cartservice < frontend
    expected_order = ["cart", "carts", "cartservice", "frontend"]
    assert list(mapping.keys()) == expected_order
    assert list(mapping.values()) == ["svc_00", "svc_01", "svc_02", "svc_03"]

    # Invertible bijection
    inv = {v: k for k, v in mapping.items()}
    assert len(inv) == len(mapping)
    assert deanonymize_ranking(["svc_02", "svc_00"], mapping) == ["cartservice", "cart"]

    # Pod form cartservice-7d9f becomes svc_02-7d9f (cart did not corrupt cartservice)
    assert "svc_02-7d9f" in anon.logs[0].message
    assert anon.logs[0].raw["pod"] == "svc_02-7d9f"
    assert anon.logs[0].raw["peer"] == "svc_00"

    # RE1-SS key replaces service prefix without touching metric suffix
    assert "cluster:svc_01_container-cpu" in anon.metrics

    # Metric suffixes preserved untouched
    assert "svc_02:cpu" in anon.metrics
    assert "svc_02:latency" in anon.metrics
    assert "svc_03:mem" in anon.metrics

    # Topology nodes and edge attributes preserved
    assert set(anon.topology.nodes) == {"svc_00", "svc_02", "svc_03"}
    assert anon.topology.has_edge("svc_03", "svc_02")
    assert anon.topology["svc_03"]["svc_02"]["protocol"] == "grpc"


def test_no_original_service_name_survives_anywhere():
    """Search every string field of the anonymized case and EvidencePack."""
    cases = [_synthetic_edge_case()]
    for ds in ("RE1-OB", "RE2-OB"):
        for case, _gt in RCAEvalAdapter(FIXTURE_ROOT, ds):
            cases.append(case)

    for case in cases:
        anon, mapping = anonymize(case, seed=0)
        all_text = _all_strings(anon)
        orig_alert = synthesize_alert(case)
        anon_alert = anonymize_alert(orig_alert, mapping)
        all_text.extend([anon_alert.case_id, anon_alert.text])
        if anon_alert.service:
            all_text.append(anon_alert.service)
        if anon_alert.metric_key:
            all_text.append(anon_alert.metric_key)

        # Also verify EvidencePack built from anon_case + anon_alert and via anonymize_evidence_pack
        pack_from_anon = EvidenceRanker(anon, anon_alert).rank()
        pack_from_orig = anonymize_evidence_pack(
            EvidenceRanker(case, orig_alert).rank(), mapping
        )
        for pack in (pack_from_anon, pack_from_orig):
            all_text.append(pack.case_id)
            for item in pack.items:
                all_text.extend([item.id, item.description])
                if item.service:
                    all_text.append(item.service)

        for orig_name in mapping:
            pat = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(orig_name)}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            for text in all_text:
                assert not pat.search(text), (
                    f"Original service name {orig_name!r} leaked into anonymized text: {text!r}"
                )


@pytest.mark.parametrize("dataset", ["RE1-OB", "RE2-OB"])
def test_b1_mapped_back_rankings_equal_original(dataset: str):
    """B1 is purely numerical with alphabetical tie-breaking, so mapped-back
    name-blind rankings must equal original rankings exactly."""
    for case, gt in RCAEvalAdapter(FIXTURE_ROOT, dataset):
        orig_ranking = b1_rank(case, inject_time=gt.inject_time)
        anon_case, mapping = anonymize(case, seed=0)
        anon_ranking = b1_rank(anon_case, inject_time=gt.inject_time)
        mapped_back = deanonymize_ranking(anon_ranking, mapping)
        assert mapped_back == orig_ranking


def test_llm_baseline_svc_nn_maps_back_and_benchmark_reports_side_by_side(tmp_path, monkeypatch):
    """Mock B4 (single_prompt_llm) returning svc_NN tokens under --name-blind,
    verifying inverse mapping and side-by-side original vs name-blind CSV columns."""
    cases = list(RCAEvalAdapter(FIXTURE_ROOT, "RE1-OB"))
    case0, gt0 = cases[0]
    _anon0, mapping0 = anonymize(case0, seed=0)
    expected_anon_target = mapping0[gt0.root_cause_service]

    def _fake_post(url, json=None, headers=None, timeout=None):
        user_msg = json["messages"][1]["content"]
        # If anonymized prompt (contains svc_00), return the anonymized ground truth;
        # if original prompt, return the original ground truth.
        answer = [expected_anon_target] if "svc_00" in user_msg else [gt0.root_cause_service]
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"choices": [{"message": {"content": str(answer).replace("'", '"')}}]}
        return resp

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(httpx, "post", _fake_post)

    nb_stats = run_one_baseline("B4", cases, name_blind=True)
    assert nb_stats["cpu"]["ac_at_1"] == 1.0
    assert nb_stats["cpu"]["avg_at_5"] == 1.0
    assert nb_stats["cpu"]["mrr"] == 1.0

    # End-to-end CLI --name-blind test
    config_path = tmp_path / "nb_config.yaml"
    config_path.write_text(
        yaml.dump(
            {
                "run_id": "nb_test",
                "adapter": {"name": "rcaeval", "root": str(FIXTURE_ROOT), "dataset": "RE1-OB"},
                "system_variant": "full",
                "baselines": ["B1", "B4"],
                "repeats": 1,
                "output_dir": str(tmp_path),
            }
        )
    )
    rc = bench_main(["--config", str(config_path), "--name-blind"])
    assert rc == 0

    out_dir = tmp_path / "nb_test"
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["name_blind"] is True

    with (out_dir / "metrics.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    by_base = {r["baseline"]: r for r in rows}

    # B1 original == name-blind across AC@k, Avg@5, MRR
    for col in ("ac_at_1", "ac_at_3", "ac_at_5", "avg_at_5", "mrr"):
        assert float(by_base["B1"][col]) == float(by_base["B1"][f"nb_{col}"])

    # B4 mock mapped back svc_NN -> ground truth service cleanly
    assert float(by_base["B4"]["nb_ac_at_1"]) == 1.0
    assert float(by_base["B4"]["nb_avg_at_5"]) == 1.0
    assert float(by_base["B4"]["nb_mrr"]) == 1.0


def test_anonymize_alert_differs_only_in_service_names():
    """anonymize_alert preserves template_style, monitor_id, and all non-service text,
    differing from the original alert text only in service names."""
    cases = [_synthetic_edge_case()]
    for ds in ("RE1-OB", "RE2-OB"):
        for case, _gt in RCAEvalAdapter(FIXTURE_ROOT, ds):
            cases.append(case)

    for case in cases:
        orig_alert = synthesize_alert(case)
        _anon_case, mapping = anonymize(case, seed=0)
        anon_alert = anonymize_alert(orig_alert, mapping)

        assert anon_alert.silent == orig_alert.silent
        assert anon_alert.template_style == orig_alert.template_style
        assert anon_alert.rule_id == orig_alert.rule_id
        assert anon_alert.z_score == orig_alert.z_score
        assert anon_alert.breach_time == orig_alert.breach_time
        assert anon_alert.t0 == orig_alert.t0

        # Replacing svc_NN tokens back with original names must recover orig_alert.text verbatim
        inv = {anon: orig for orig, anon in mapping.items()}
        inv_pat = re.compile(
            r"(?<![A-Za-z0-9])(" + "|".join(re.escape(tok) for tok in sorted(inv, key=len, reverse=True)) + r")(?![A-Za-z0-9])"
        )
        restored_text = inv_pat.sub(lambda m: inv[m.group(1)], anon_alert.text)
        assert restored_text == orig_alert.text

        # No original service name may survive case-insensitively in the anonymized alert
        for orig_name in mapping:
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(orig_name)}(?![A-Za-z0-9])", re.IGNORECASE)
            assert not pat.search(anon_alert.text)
            if anon_alert.service:
                assert not pat.search(anon_alert.service)
            if anon_alert.metric_key:
                assert not pat.search(anon_alert.metric_key)
