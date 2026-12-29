"""
rcaground/perturb/__init__.py — Perturbations for diagnostic RCA evaluation.

Provides `anonymize(case, seed=0)` for name-blind evaluation: replaces every
service name in a `FailureCase` with a neutral `svc_NN` token across metric
keys, logs, traces, topology, and evidence packs, while preserving metric
suffixes (`cpu`, `latency`, `mem`, ...) and deterministic tie-breaking order.
"""

from __future__ import annotations

import random
import re
from collections.abc import Collection
from typing import Any

import networkx as nx

from rcaground.agents.evidence import EvidenceItem, EvidencePack
from rcaground.signals.types import FailureCase, LogEvent, MetricSeries, Span

# RE1-SS Prometheus metric keys fall back to "cluster:<svc>_container-..."
_RE1_SS_CONTAINER_RE = re.compile(r"^([A-Za-z][A-Za-z0-9-]*)_container-")

# Metric suffixes that must never be treated as service names.
_METRIC_SUFFIXES = frozenset(
    {
        "cpu",
        "mem",
        "memory",
        "latency",
        "latency-50",
        "latency-90",
        "load",
        "error",
        "disk",
        "diskio",
        "socket",
        "workload",
        "delay",
        "loss",
    }
)


def _collect_service_names(case: FailureCase) -> list[str]:
    """Collect all distinct service names in *case* in sorted order."""
    services: set[str] = set()

    for key in case.metrics:
        svc, sep, metric = key.partition(":")
        if svc and svc != "cluster" and svc.lower() not in _METRIC_SUFFIXES:
            services.add(svc)
        if sep:
            m = _RE1_SS_CONTAINER_RE.match(metric)
            if m:
                prefix = m.group(1)
                if prefix.lower() not in _METRIC_SUFFIXES:
                    services.add(prefix)
        else:
            m = _RE1_SS_CONTAINER_RE.match(key)
            if m:
                prefix = m.group(1)
                if prefix.lower() not in _METRIC_SUFFIXES:
                    services.add(prefix)

    for ev in case.logs:
        if ev.service and ev.service != "cluster" and ev.service.lower() not in _METRIC_SUFFIXES:
            services.add(ev.service)

    for sp in case.traces:
        if sp.service and sp.service != "cluster" and sp.service.lower() not in _METRIC_SUFFIXES:
            services.add(sp.service)

    if case.topology is not None:
        for node in case.topology.nodes:
            if isinstance(node, str) and node and node != "cluster" and node.lower() not in _METRIC_SUFFIXES:
                services.add(node)

    return sorted(services)


def _build_replacer(mapping: dict[str, str]):
    """Build a single-pass longest-first token-boundary replacer.

    Token boundaries are non-alphanumeric characters (or start/end of string),
    so `cartservice` matches inside `cartservice-7d9f`, `carts_container-cpu`,
    `kpi:cartservice:cpu`, and log/span text, while `cart` will never corrupt
    `cartservice`.
    """
    if not mapping:
        return lambda text: text

    ordered_by_len = sorted(mapping.keys(), key=lambda s: (-len(s), s))
    pattern = re.compile(
        r"(?<![A-Za-z0-9])(" + "|".join(re.escape(name) for name in ordered_by_len) + r")(?![A-Za-z0-9])"
    )

    def _replace(text: str) -> str:
        if not text:
            return text
        return pattern.sub(lambda m: mapping[m.group(1)], text)

    return _replace


def _anonymize_value(val: Any, replace) -> Any:
    """Recursively anonymize string values inside dicts/lists/tuples."""
    if isinstance(val, str):
        return replace(val)
    if isinstance(val, dict):
        return {
            (replace(k) if isinstance(k, str) else k): _anonymize_value(v, replace)
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [_anonymize_value(v, replace) for v in val]
    if isinstance(val, tuple):
        return tuple(_anonymize_value(v, replace) for v in val)
    return val


def anonymize(case: FailureCase, seed: int = 0) -> tuple[FailureCase, dict[str, str]]:
    """Anonymize all service names in *case* to neutral ``svc_NN`` tokens.

    Tokens are assigned in sorted order of the original service names
    (``svc_00``, ``svc_01``, ...) so lexicographical tie-breaking is unchanged.
    Longest names are replaced first on token boundaries so shorter names
    (e.g. ``cart``) never corrupt longer names (e.g. ``cartservice``), while
    pod/host forms (``cartservice-7d9f``) and RE1-SS keys
    (``carts_container-cpu``) are anonymized consistently. Metric suffixes
    (``cpu``, ``latency``, ``mem``, etc.) are preserved untouched.

    Args:
        case: Original ``FailureCase`` (not mutated).
        seed: Reserved seed parameter for deterministic perturbation API parity;
            tokens are always assigned in sorted order of original names to
            preserve tie-breaking.

    Returns:
        ``(anonymized_case, mapping)`` where ``mapping`` maps
        ``original_service -> anonymized_token`` (bijective and invertible).
    """
    _ = seed  # kept in signature; sorted assignment preserves tie-breaking
    ordered_services = _collect_service_names(case)
    width = max(2, len(str(len(ordered_services) - 1))) if ordered_services else 2
    mapping: dict[str, str] = {
        orig: f"svc_{i:0{width}d}" for i, orig in enumerate(ordered_services)
    }
    replace = _build_replacer(mapping)

    # 1. Metrics
    new_metrics: dict[str, MetricSeries] = {}
    for key, series in case.metrics.items():
        svc, sep, metric_name = key.partition(":")
        new_svc = mapping.get(svc, replace(svc))
        if sep:
            # Preserve standard metric suffixes; still replace service prefixes
            # such as RE1-SS's `carts_container-cpu`.
            if metric_name.lower() in _METRIC_SUFFIXES:
                new_metric = metric_name
            else:
                new_metric = replace(metric_name)
            new_key = f"{new_svc}:{new_metric}"
        else:
            new_key = new_svc

        new_metrics[new_key] = MetricSeries(
            key=new_key,
            times=series.times,
            values=series.values,
            is_forward_filled=series.is_forward_filled,
        )

    # 2. Logs
    new_logs: list[LogEvent] = []
    for ev in case.logs:
        new_logs.append(
            LogEvent(
                time=ev.time,
                service=mapping.get(ev.service, replace(ev.service)),
                message=replace(ev.message),
                template=replace(ev.template),
                template_hash=ev.template_hash,
                level=ev.level,
                raw=_anonymize_value(ev.raw, replace),
            )
        )

    # 3. Traces
    new_traces: list[Span] = []
    for sp in case.traces:
        new_traces.append(
            Span(
                span_id=replace(sp.span_id),
                trace_id=replace(sp.trace_id),
                service=mapping.get(sp.service, replace(sp.service)),
                operation=replace(sp.operation),
                start_time_ms=sp.start_time_ms,
                duration_us=sp.duration_us,
                status_code=sp.status_code,
                parent_span_id=replace(sp.parent_span_id) if sp.parent_span_id is not None else None,
            )
        )

    # 4. Topology
    new_topology = nx.DiGraph()
    if case.topology is not None:
        for node, attrs in case.topology.nodes(data=True):
            new_node = mapping.get(node, replace(node)) if isinstance(node, str) else node
            new_topology.add_node(new_node, **_anonymize_value(attrs, replace))
        for u, v, attrs in case.topology.edges(data=True):
            new_u = mapping.get(u, replace(u)) if isinstance(u, str) else u
            new_v = mapping.get(v, replace(v)) if isinstance(v, str) else v
            new_topology.add_edge(new_u, new_v, **_anonymize_value(attrs, replace))

    anon_case = FailureCase(
        case_id=replace(case.case_id),
        dataset=replace(case.dataset),
        system=replace(case.system),
        metrics=new_metrics,
        logs=new_logs,
        traces=new_traces,
        topology=new_topology,
    )
    return anon_case, mapping


def anonymize_evidence_pack(pack: EvidencePack, mapping: dict[str, str]) -> EvidencePack:
    """Apply an existing ``anonymize()`` mapping to an ``EvidencePack``."""
    replace = _build_replacer(mapping)
    new_items = [
        EvidenceItem(
            id=replace(it.id),
            type=it.type,
            score=it.score,
            description=replace(it.description),
            service=mapping.get(it.service, replace(it.service)) if it.service is not None else None,
            z_score=it.z_score,
            graph_distance=it.graph_distance,
        )
        for it in pack.items
    ]
    return EvidencePack(
        case_id=replace(pack.case_id),
        items=new_items,
        token_estimate=pack.token_estimate,
    )


def deanonymize_ranking(ranking: list[str], mapping: dict[str, str]) -> list[str]:
    """Map an anonymized service ranking (``svc_NN``) back to original service names."""
    inv = {anon: orig for orig, anon in mapping.items()}
    return [inv.get(svc, svc) for svc in ranking]


# ---------------------------------------------------------------------------
# Evidence-pack perturbation operators (shown items only, no backfill)
# ---------------------------------------------------------------------------


class ControlInfeasibleError(ValueError):
    """Raised when too few uncited shown items exist for a matched random control."""


def _estimate_tokens(items: list[EvidenceItem]) -> int:
    return sum(len(item.description.split()) for item in items) * 2


def _item_service(item: EvidenceItem) -> str | None:
    if item.service:
        return item.service
    parts = item.id.split(":")
    if len(parts) >= 3 and parts[0] == "kpi" and parts[1] != "cluster":
        return parts[1]
    return None


def drop_cited(
    pack: EvidencePack,
    cited_ids: Collection[str],
    *,
    top_k: int = 12,
) -> EvidencePack:
    """Drop all cited IDs from the shown slice ``pack.items[:top_k]`` without backfilling."""
    shown = pack.items[:top_k]
    cited_set = set(cited_ids)
    kept = [it for it in shown if it.id not in cited_set]
    return EvidencePack(
        case_id=pack.case_id,
        items=kept,
        token_estimate=_estimate_tokens(kept),
    )


def drop_random(
    pack: EvidencePack,
    cited_ids: Collection[str],
    count: int | None = None,
    *,
    seed: int = 0,
    top_k: int = 12,
) -> EvidencePack:
    """Drop ``count`` randomly chosen *uncited* shown items from ``pack.items[:top_k]``.

    Never backfills from below ``top_k``. When ``count`` is omitted, drops the
    exact number of shown items present in ``cited_ids`` so the random control
    shows the exact same number of items as ``drop_cited``.

    Raises:
        ControlInfeasibleError: if fewer than ``count`` uncited shown items exist.
    """
    shown = pack.items[:top_k]
    cited_set = set(cited_ids)
    n_drop = sum(1 for it in shown if it.id in cited_set) if count is None else count
    uncited = [it for it in shown if it.id not in cited_set]

    if n_drop < 0:
        raise ValueError(f"count must be >= 0, got {n_drop}")
    if len(uncited) < n_drop:
        raise ControlInfeasibleError(
            f"Need {n_drop} uncited shown items for matched control, "
            f"but only {len(uncited)} available in top_k={top_k} ({len(shown)} shown)"
        )

    rng = random.Random(seed)
    drop_indices = set(rng.sample(range(len(uncited)), n_drop))
    dropped_ids = {uncited[i].id for i in drop_indices}
    kept = [it for it in shown if it.id not in dropped_ids]
    return EvidencePack(
        case_id=pack.case_id,
        items=kept,
        token_estimate=_estimate_tokens(kept),
    )


def drop_service(
    pack: EvidencePack,
    service: str,
    *,
    top_k: int = 12,
) -> EvidencePack:
    """Drop all shown items attributed to ``service`` from ``pack.items[:top_k]`` without backfilling."""
    shown = pack.items[:top_k]
    target = service.strip().lower()
    kept = [it for it in shown if (_item_service(it) or "").strip().lower() != target]
    return EvidencePack(
        case_id=pack.case_id,
        items=kept,
        token_estimate=_estimate_tokens(kept),
    )


def drop_iterative(
    pack: EvidencePack,
    cumulative_cited_ids: Collection[str],
    *,
    top_k: int = 12,
) -> EvidencePack:
    """Drop cumulative cited IDs from ``pack.items[:top_k]`` for iterative round K without backfilling."""
    return drop_cited(pack, cumulative_cited_ids, top_k=top_k)
