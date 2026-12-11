"""
rcaground/bench/baselines/__init__.py — Baseline registry for rcaground/bench/run_benchmark.py.

Every baseline implements the same interface: given a
rcaground.signals.types.FailureCase, return a ranked list of candidate root
cause services (best guess first), used to compute AC@k / Avg@5 / MRR / Lift@k
against the case's GroundTruth.root_cause_service.

    def rank(case: FailureCase, inject_time: int | None = None) -> list[str]: ...

Built-in baselines register themselves on import:
    B1  rcaground.bench.baselines.rules             — legacy threshold/rule-based ranking
    B2  rcaground.bench.baselines.rcaeval_baseline  — wraps RCAEval's own BARO baseline
    B3  (domain-specific; register via register_baseline("B3", rank_fn))
    B4  rcaground.bench.baselines.single_prompt_llm — one-shot LLM prompt over case summary
    B5  rcaground.bench.baselines.openrca_agent     — OpenRCA-style agent, Bank cases only
"""

from __future__ import annotations

from typing import Callable

RankFn = Callable[..., list[str]]

BASELINE_IDS = ("B1", "B2", "B4", "B5")

_REGISTRY: dict[str, RankFn] = {}


def register_baseline(baseline_id: str, rank_fn: RankFn) -> None:
    """Register a baseline ranker by ID (built-in or external)."""
    if not baseline_id or not isinstance(baseline_id, str):
        raise ValueError("baseline_id must be a non-empty string")
    if not callable(rank_fn):
        raise TypeError("rank_fn must be callable")
    _REGISTRY[baseline_id] = rank_fn


def unregister_baseline(baseline_id: str) -> None:
    """Remove a registered baseline by ID (no-op if absent)."""
    _REGISTRY.pop(baseline_id, None)


def get_baseline(baseline_id: str) -> RankFn:
    """Resolve a baseline ranker by ID, raising ValueError if unknown or non-ranking."""
    if baseline_id in _REGISTRY:
        return _REGISTRY[baseline_id]
    if baseline_id == "B5":
        raise ValueError(
            "B5 (rcaground.bench.baselines.openrca_agent) is not a per-FailureCase "
            "ranking baseline like B1-B4 -- it scores OpenRCA-format "
            "prediction CSVs directly via score_predictions(). Run it "
            "separately; it is not wired into this generic harness loop."
        )
    raise ValueError(f"unknown baseline {baseline_id!r}; known: {available_baseline_ids()}")


def available_baseline_ids() -> tuple[str, ...]:
    """Return all built-in and custom-registered baseline IDs."""
    extra = tuple(k for k in _REGISTRY if k not in BASELINE_IDS)
    return BASELINE_IDS + extra


# Import built-in baselines so they register themselves with register_baseline().
from rcaground.bench.baselines import rcaeval_baseline as _b2  # noqa: E402, F401
from rcaground.bench.baselines import rules as _b1  # noqa: E402, F401
from rcaground.bench.baselines import single_prompt_llm as _b4  # noqa: E402, F401
