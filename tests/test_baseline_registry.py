"""Tests for the rcaground.bench.baselines registry and custom baseline integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rcaground.bench.baselines import (
    available_baseline_ids,
    get_baseline,
    register_baseline,
    unregister_baseline,
)
from rcaground.bench.run_benchmark import load_config, run_benchmark, run_one_baseline
from rcaground.signals.rcaeval import RCAEvalAdapter

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "rcaeval"


def test_builtin_baselines_self_register():
    """Built-in per-case baselines B1, B2, and B4 are registered on import."""
    for bid in ("B1", "B2", "B4"):
        fn = get_baseline(bid)
        assert callable(fn)


def test_get_baseline_unknown_raises():
    with pytest.raises(ValueError, match="unknown baseline"):
        get_baseline("DOES_NOT_EXIST")


def test_get_baseline_b5_raises_clear_error():
    with pytest.raises(ValueError, match="B5"):
        get_baseline("B5")


def test_register_baseline_validation():
    with pytest.raises(ValueError, match="non-empty string"):
        register_baseline("", lambda case: [])
    with pytest.raises(TypeError, match="callable"):
        register_baseline("BAD", "not_callable")  # type: ignore[arg-type]


def test_register_and_run_external_baseline(tmp_path):
    """An external 1-arg baseline can be registered, validated by load_config,
    and executed end-to-end through run_benchmark."""

    def external_ranker(case):
        # Always rank services in sorted metric-key order
        return sorted({k.split(":", 1)[0] for k in case.metrics})

    register_baseline("EXT1", external_ranker)
    try:
        assert "EXT1" in available_baseline_ids()
        assert get_baseline("EXT1") is external_ranker

        cases = list(RCAEvalAdapter(FIXTURE_ROOT, "RE1-OB"))
        per_fault = run_one_baseline("EXT1", cases)
        assert per_fault["cpu"]["n_cases"] == 1
        assert per_fault["cpu"]["errors"] == 0

        config_path = tmp_path / "ext_config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "run_id": "ext_run",
                    "adapter": {"name": "rcaeval", "root": str(FIXTURE_ROOT), "dataset": "RE1-OB"},
                    "system_variant": "full",
                    "baselines": ["EXT1"],
                    "repeats": 1,
                    "output_dir": str(tmp_path),
                }
            )
        )
        config = load_config(config_path)
        out_dir = run_benchmark(config)

        manifest = json.loads((out_dir / "manifest.json").read_text())
        assert manifest["repeats"][0]["baselines"]["EXT1"]["status"] == "ok"
        metrics_csv = (out_dir / "metrics.csv").read_text()
        assert "EXT1" in metrics_csv
    finally:
        unregister_baseline("EXT1")
        assert "EXT1" not in available_baseline_ids()
