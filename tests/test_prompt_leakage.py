"""Prompt-leakage audit tests across every benchmark adapter and LLM prompt builder.

Verifies that prompts built by:
  - rcaground.agents.rca.RCAAgent (default and request_edges=True)
  - rcaground.bench.baselines.single_prompt_llm._build_case_summary / SYSTEM_PROMPT
  - rcaground.bench.faithfulness.FaithfulnessChecker._judge_chat / _CHAT_JUDGE_SYSTEM

never leak:
  - case_id, dataset name, or dataset folder names (e.g. cartservice_cpu, RE1-OB)
  - raw_fault_type text (excluding legitimate single-word metric suffixes like cpu, mem, delay)
  - GroundTruth objects (verified via function signatures, type annotations, and AST)
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from rcaground.agents.evidence import EvidenceRanker
from rcaground.agents.rca import Claim, RCAAgent
from rcaground.bench.baselines import single_prompt_llm
from rcaground.bench.faithfulness import FaithfulnessChecker, JudgeBackend
from rcaground.llm.client import LLMResponse
from rcaground.signals.alert_synth import synthesize_alert
from rcaground.signals.openrca import OpenRCAAdapter
from rcaground.signals.rcaeval import RCAEvalAdapter
from rcaground.signals.types import FailureCase, GroundTruth

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"

# Legitimate metric suffixes that naturally appear in telemetry descriptions
# (e.g. "kpi:cartservice:cpu", "latency", "mem") — NOT leaks on their own.
LEGITIMATE_METRIC_WORDS = {
    "cpu",
    "mem",
    "memory",
    "delay",
    "loss",
    "disk",
    "diskio",
    "socket",
    "error",
    "latency",
    "load",
}


class _CapturingClient:
    """Fake LLMClient that captures every (system_prompt, prompt) pair."""

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[tuple[str, str]] = []

    def call(self, prompt: str, model_digest: str, system_prompt: str | None = None, **kwargs) -> LLMResponse:
        self.calls.append((system_prompt or "", prompt))
        return LLMResponse(
            text=self.reply_text,
            model_digest=model_digest,
            cached=False,
            tokens_used=10,
        )


def _all_adapter_cases() -> list[tuple[str, FailureCase, GroundTruth]]:
    """Load fixture cases from every supported adapter and OpenRCA system."""
    out: list[tuple[str, FailureCase, GroundTruth]] = []
    adapters = [
        ("rcaeval_re1_ob", RCAEvalAdapter(FIXTURES / "rcaeval", "RE1-OB")),
        ("rcaeval_re2_ob", RCAEvalAdapter(FIXTURES / "rcaeval", "RE2-OB")),
        ("openrca_bank", OpenRCAAdapter(FIXTURES / "openrca_bank", system="Bank")),
        ("openrca_telecom", OpenRCAAdapter(FIXTURES / "openrca_telecom_synthetic", system="Telecom")),
        (
            "openrca_market",
            OpenRCAAdapter(FIXTURES / "openrca_market_synthetic", system="Market.cloudbed-1"),
        ),
    ]
    for label, adapter in adapters:
        for case, gt in adapter:
            out.append((f"{label}:{case.case_id}", case, gt))
    assert out, "Expected at least one fixture case across adapters"
    return out


def _forbidden_substrings(case: FailureCase, gt: GroundTruth) -> list[str]:
    """Build the list of strings that must NOT appear in any model prompt."""
    forbidden: list[str] = [
        case.case_id,
        case.dataset,
        f"{gt.root_cause_service}_{gt.raw_fault_type}",
        f"{gt.root_cause_service}_{gt.fault_type}",
    ]
    # Dataset-identifying system names (e.g. openrca_bank, openrca_telecom, openrca_market.*)
    if case.system.lower().startswith("openrca"):
        forbidden.append(case.system)
    # Multi-word or non-metric-suffix raw_fault_type strings (e.g. "CPU fault", "network delay")
    raw_ft = (gt.raw_fault_type or "").strip()
    if raw_ft and raw_ft.lower() not in LEGITIMATE_METRIC_WORDS:
        forbidden.append(raw_ft)
    # Deduplicate while keeping non-empty strings
    return list(dict.fromkeys(s for s in forbidden if s))


@pytest.mark.parametrize(
    ("label", "case", "gt"),
    _all_adapter_cases(),
    ids=[row[0] for row in _all_adapter_cases()],
)
def test_no_prompt_leakage_across_adapters(label: str, case: FailureCase, gt: GroundTruth):
    """Every prompt builder must omit case_id, dataset/folder names, and raw_fault_type."""
    forbidden = _forbidden_substrings(case, gt)
    alert = synthesize_alert(case)
    pack = EvidenceRanker(case, alert).rank()

    prompts_to_check: list[tuple[str, str]] = []

    # 1. RCAAgent (default and request_edges=True)
    for request_edges in (False, True):
        client = _CapturingClient(
            '{"root_cause_service": "unknown", "probable_cause": "p", "claims": []}'
        )
        RCAAgent(pack, request_edges=request_edges).generate(alert.text, client)
        assert len(client.calls) == 1
        sys_p, usr_p = client.calls[0]
        tag = f"RCAAgent(request_edges={request_edges})"
        prompts_to_check.append((f"{tag} system", sys_p))
        prompts_to_check.append((f"{tag} user", usr_p))

    # 2. single_prompt_llm (B4)
    summary_prompt, _services = single_prompt_llm._build_case_summary(case, gt.inject_time)
    prompts_to_check.append(("single_prompt_llm system", single_prompt_llm.SYSTEM_PROMPT))
    prompts_to_check.append(("single_prompt_llm user", summary_prompt))

    # 3. FaithfulnessChecker (chat judge)
    if pack.items:
        top = pack.items[0]
        claim = Claim(
            text=f"{top.service or 'service'} showed anomalous telemetry.",
            evidence_ids=[top.id],
            confidence=0.9,
        )
        judge_client = _CapturingClient('{"entailment": 80, "reason": "ok"}')
        checker = FaithfulnessChecker(
            pack,
            judge_backend=JudgeBackend.CHAT_MODEL,
            llm_client=judge_client,
        )
        checker.check_claim(claim)
        for sys_p, usr_p in judge_client.calls:
            prompts_to_check.append(("FaithfulnessChecker system", sys_p))
            prompts_to_check.append(("FaithfulnessChecker user", usr_p))

    for source, text in prompts_to_check:
        text_lower = text.lower()
        for bad in forbidden:
            assert bad.lower() not in text_lower, (
                f"Prompt leak in {source} for {label}: found {bad!r} in:\n{text}"
            )


def test_prompt_builders_never_accept_ground_truth():
    """Verify via signatures and AST that prompt builders never receive GroundTruth."""
    callables = [
        RCAAgent.__init__,
        RCAAgent.generate,
        single_prompt_llm._build_case_summary,
        single_prompt_llm.rank,
        FaithfulnessChecker.__init__,
        FaithfulnessChecker._judge_chat,
        FaithfulnessChecker.check_claim,
    ]
    for fn in callables:
        sig = inspect.signature(fn)
        for name, param in sig.parameters.items():
            assert "ground_truth" not in name.lower(), f"{fn} has ground_truth param {name!r}"
            ann = str(param.annotation)
            assert "GroundTruth" not in ann, f"{fn} parameter {name!r} annotated with GroundTruth"

    # Also verify via AST that none of the three modules import or reference GroundTruth
    for rel_path in (
        "src/rcaground/agents/rca.py",
        "src/rcaground/bench/baselines/single_prompt_llm.py",
        "src/rcaground/bench/faithfulness.py",
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id != "GroundTruth", f"{rel_path} references GroundTruth"
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name != "GroundTruth", f"{rel_path} imports GroundTruth"
