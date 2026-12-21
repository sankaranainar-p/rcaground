"""
rcaground/bench/run_benchmark.py — YAML-config-driven benchmark harness.

Usage:
    python -m rcaground.bench.run_benchmark --config src/rcaground/bench/configs/re1_ob_smoke.yaml

A config selects:
    adapter        which rcaground.signals adapter to pull FailureCase/GroundTruth
                   pairs from, and its constructor args (root, dataset)
    system_variant which variant of the full pipeline to score ("full" or
                   an ablation label A1-A6 — this harness does not
                   interpret the label itself; it is recorded in the
                   manifest for downstream analysis and passed to any
                   baseline/pipeline hook that wants to branch on it)
    baselines      list of baseline IDs to run (B1-B5, see
                   rcaground.bench.baselines.BASELINE_IDS)
    model          optional model identifier, recorded in the manifest
                   (baselines that call an LLM read their own provider
                   config from the environment, same as the live pipeline)
    repeats        number of times to repeat the whole run (LLM-backed
                   baselines are non-deterministic; deterministic
                   baselines like B1/B2 produce identical repeats)
    output_dir     results/<run_id>/ is created under this directory

Every run writes:
    results/<run_id>/manifest.json   config + environment + per-repeat status
    results/<run_id>/metrics.csv     one row per (baseline, fault_type, repeat)
"""

from __future__ import annotations

import argparse
import inspect
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from rcaground.bench.baselines import (
    available_baseline_ids,
    get_baseline,
)
from rcaground.bench.metrics import (
    accuracy_at_k,
    average_at_k,
    lift_at_k,
    mean_reciprocal_rank,
)
from rcaground.perturb import anonymize, deanonymize_ranking
from rcaground.signals.types import FailureCase, GroundTruth

_ADAPTERS = {
    "rcaeval": "rcaground.signals.rcaeval.RCAEvalAdapter",
}


def _n_candidates(case: FailureCase) -> int:
    services = {key.split(":", 1)[0] for key in case.metrics}
    services.update(event.service for event in case.logs)
    services.update(span.service for span in case.traces)
    services.update(case.topology.nodes)
    return len(services)


def _load_adapter(adapter_config: dict[str, Any]):
    name = adapter_config["name"]
    if name != "rcaeval":
        raise ValueError(f"unknown adapter {name!r}; known adapters: {list(_ADAPTERS)}")

    from rcaground.signals.rcaeval import RCAEvalAdapter

    return RCAEvalAdapter(root=adapter_config["root"], dataset=adapter_config["dataset"])


def _load_baseline_rank_fn(baseline_id: str):
    return get_baseline(baseline_id)


def _accepts_inject_time(rank_fn) -> bool:
    try:
        sig = inspect.signature(rank_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "inject_time":
            return True
    return False


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        config = yaml.safe_load(fh)

    required = {"run_id", "adapter", "system_variant", "baselines", "repeats", "output_dir"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"config missing required keys: {sorted(missing)}")

    known = set(available_baseline_ids())
    unknown_baselines = set(config["baselines"]) - known
    if unknown_baselines:
        raise ValueError(f"config names unknown baselines: {sorted(unknown_baselines)}")

    if config["repeats"] < 1:
        raise ValueError("repeats must be >= 1")

    return config


def run_one_baseline(
    baseline_id: str,
    cases: list[tuple[FailureCase, GroundTruth]],
    *,
    name_blind: bool = False,
) -> dict[str, Any]:
    """Run one baseline over all cases, grouped by fault_type.

    Returns {fault_type: {"n_cases": int, "ac_at_1": float, "ac_at_3": float,
    "ac_at_5": float, "avg_at_5": float, "mrr": float, "lift_at_5": float,
    "errors": int}}.
    When ``name_blind=True``, each case is anonymized via
    ``rcaground.perturb.anonymize`` before being passed to the baseline, and
    the baseline's returned ranking is mapped back through the inverse mapping
    before scoring.
    A baseline raising (e.g. B2 without RCAEval installed, B4 without an
    LLM provider raising instead of degrading) is caught per-case so one
    bad case doesn't abort the whole run; the case is excluded from that
    fault_type's AC@k/Avg@5 and counted in "errors".
    """
    rank_fn = _load_baseline_rank_fn(baseline_id)
    pass_inject_time = _accepts_inject_time(rank_fn)

    per_fault: dict[str, list[tuple[list[str], str]]] = {}
    per_fault_n: dict[str, list[int]] = {}
    error_counts: dict[str, int] = {}

    for case, ground_truth in cases:
        fault_type = ground_truth.fault_type
        per_fault.setdefault(fault_type, [])
        per_fault_n.setdefault(fault_type, [])
        error_counts.setdefault(fault_type, 0)
        eval_case = case
        mapping: dict[str, str] | None = None
        if name_blind:
            eval_case, mapping = anonymize(case)
        try:
            if pass_inject_time:
                ranks = rank_fn(eval_case, inject_time=ground_truth.inject_time)
            else:
                ranks = rank_fn(eval_case)
        except Exception:
            error_counts[fault_type] += 1
            continue
        if mapping is not None:
            ranks = deanonymize_ranking(ranks, mapping)
        per_fault[fault_type].append((ranks, ground_truth.root_cause_service))
        per_fault_n[fault_type].append(_n_candidates(case))

    results: dict[str, Any] = {}
    for fault_type, ranked_answers in per_fault.items():
        results[fault_type] = {
            "n_cases": len(ranked_answers),
            "ac_at_1": accuracy_at_k(ranked_answers, k=1) if ranked_answers else None,
            "ac_at_3": accuracy_at_k(ranked_answers, k=3) if ranked_answers else None,
            "ac_at_5": accuracy_at_k(ranked_answers, k=5) if ranked_answers else None,
            "avg_at_5": average_at_k(ranked_answers, k=5) if ranked_answers else None,
            "mrr": mean_reciprocal_rank(ranked_answers) if ranked_answers else None,
            "lift_at_5": (
                lift_at_k(ranked_answers, 5, per_fault_n[fault_type]) if ranked_answers else None
            ),
            "errors": error_counts[fault_type],
        }
    return results


def run_benchmark(config: dict[str, Any], *, name_blind: bool = False) -> Path:
    """Execute *config*, writing results/<run_id>/manifest.json and
    metrics.csv. Returns the run's output directory.

    When ``name_blind=True``, runs each baseline on both the original cases and
    anonymized cases, writing original and name-blind AC@k, Avg@5, and MRR
    columns side by side in ``metrics.csv``.
    """
    run_id = config["run_id"]
    output_dir = Path(config["output_dir"]) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "config": config,
        "name_blind": name_blind,
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
        },
        "started_at": started_at,
        "repeats": [],
    }

    metrics_rows: list[dict[str, Any]] = []

    for repeat_index in range(config["repeats"]):
        adapter = _load_adapter(config["adapter"])
        cases = list(adapter)

        repeat_record: dict[str, Any] = {
            "repeat_index": repeat_index,
            "n_cases": len(cases),
            "baselines": {},
        }

        for baseline_id in config["baselines"]:
            try:
                per_fault_results = run_one_baseline(baseline_id, cases, name_blind=False)
                nb_results = (
                    run_one_baseline(baseline_id, cases, name_blind=True) if name_blind else None
                )
                repeat_record["baselines"][baseline_id] = {"status": "ok"}
            except Exception as exc:
                repeat_record["baselines"][baseline_id] = {
                    "status": "failed",
                    "error": str(exc),
                }
                continue

            for fault_type, stats in per_fault_results.items():
                row: dict[str, Any] = {
                    "run_id": run_id,
                    "repeat_index": repeat_index,
                    "system_variant": config["system_variant"],
                    "baseline": baseline_id,
                    "fault_type": fault_type,
                    "n_cases": stats["n_cases"],
                    "avg_at_5": stats["avg_at_5"],
                    "mrr": stats["mrr"],
                    "lift_at_5": stats["lift_at_5"],
                    "errors": stats["errors"],
                }
                if nb_results is not None:
                    nb_stats = nb_results.get(fault_type, {})
                    row.update(
                        {
                            "ac_at_1": stats["ac_at_1"],
                            "ac_at_3": stats["ac_at_3"],
                            "ac_at_5": stats["ac_at_5"],
                            "nb_ac_at_1": nb_stats.get("ac_at_1"),
                            "nb_ac_at_3": nb_stats.get("ac_at_3"),
                            "nb_ac_at_5": nb_stats.get("ac_at_5"),
                            "nb_avg_at_5": nb_stats.get("avg_at_5"),
                            "nb_mrr": nb_stats.get("mrr"),
                            "nb_lift_at_5": nb_stats.get("lift_at_5"),
                            "nb_errors": nb_stats.get("errors"),
                        }
                    )
                metrics_rows.append(row)

        manifest["repeats"].append(repeat_record)

    manifest["finished_at"] = time.time()
    manifest["duration_seconds"] = manifest["finished_at"] - started_at

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w") as fh:
        json.dump(manifest, fh, indent=2, default=str)

    metrics_path = output_dir / "metrics.csv"
    _write_metrics_csv(metrics_path, metrics_rows, name_blind=name_blind)

    return output_dir


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]], *, name_blind: bool = False) -> None:
    import csv

    if name_blind:
        fieldnames = [
            "run_id", "repeat_index", "system_variant", "baseline",
            "fault_type", "n_cases",
            "ac_at_1", "ac_at_3", "ac_at_5", "avg_at_5", "mrr", "lift_at_5", "errors",
            "nb_ac_at_1", "nb_ac_at_3", "nb_ac_at_5", "nb_avg_at_5", "nb_mrr", "nb_lift_at_5", "nb_errors",
        ]
    else:
        fieldnames = [
            "run_id", "repeat_index", "system_variant", "baseline",
            "fault_type", "n_cases", "avg_at_5", "mrr", "lift_at_5", "errors",
        ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="path to a YAML benchmark config")
    parser.add_argument(
        "--name-blind",
        action="store_true",
        help="also evaluate each baseline on anonymized (svc_NN) cases and report original vs name-blind metrics side by side",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    output_dir = run_benchmark(config, name_blind=args.name_blind)
    print(f"Wrote {output_dir / 'manifest.json'} and {output_dir / 'metrics.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
