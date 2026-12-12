# rcaground

[![PyPI version](https://img.shields.io/pypi/v/rcaground)](https://pypi.org/project/rcaground/)
[![CI](https://github.com/sankaranainar-p/rcaground/actions/workflows/ci.yml/badge.svg)](https://github.com/sankaranainar-p/rcaground/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24707468.svg)](https://doi.org/10.5281/zenodo.24707468)

**Reproducible evaluation of evidence grounding in LLM-generated root cause analysis.**

When a large language model explains why a microservice system failed, two
questions matter: did it name the right root cause, and is every claim in its
explanation actually supported by the telemetry it was shown? Public RCA
benchmarks score the first. `rcaground` measures the second, at the level of
individual claims, on the same public benchmarks.

## What it provides

- **Benchmark adapters** (`rcaground.signals`) that normalise
  [RCAEval](https://github.com/phamquiluan/RCAEval) RE1/RE2 and
  [OpenRCA](https://github.com/microsoft/OpenRCA) cases (metrics, logs,
  traces, ground truth) into one `FailureCase` schema, with documented,
  test-verified handling of dataset pitfalls (see `CONVERSION.md`).
- **Deterministic evidence ranking** (`rcaground.agents.evidence`): robust
  z-scores over KPIs, error spans and novel log templates, boosted along the
  service dependency graph, with stable evidence IDs.
- **Two-stage faithfulness checking** (`rcaground.bench.faithfulness`):
  stage 1 verifies that every cited evidence ID exists and is anomalous;
  stage 2 judges entailment with a chat-model judge from a different model
  family than the generator, with an NLI cross-encoder as a comparison point.
- **A benchmark harness** (`rcaground.bench.run_benchmark`) with YAML
  configs, baselines (rule-based, RCAEval BARO, single-prompt LLM,
  OpenRCA-style agent), AC@k, Avg@5, MRR, Lift@k, and Hallucinated Dependency
  Rate (HDR) metrics, and run manifests.
- **A human-rating harness** for Cohen's kappa between automated judges and
  human raters.

The evaluation protocol, including what each metric means and its known
limits, is in [`docs/protocol.md`](docs/protocol.md).

## Installation

```bash
pip install rcaground            # core package from PyPI
pip install "rcaground[nli]"     # also the NLI comparison judge (pulls torch)
```

For development from a local clone:

```bash
pip install -e ".[dev]"          # core + test tools
pip install -e ".[dev,nli]"      # also the NLI comparison judge (pulls torch)
```

Python 3.10 or newer.

## Quick start (offline, no API keys, no downloads)

The repository ships trimmed fixtures of real benchmark cases, so the full
test suite and a smoke benchmark run with nothing else installed:

```bash
pytest
python -m rcaground.bench.run_benchmark --config src/rcaground/bench/configs/re1_ob_smoke.yaml
```

## Use as a library

Load a normalised failure case, rank its telemetry into a capped `EvidencePack`,
and check whether an RCA claim is grounded in anomalous evidence:

```python
from rcaground.agents.evidence import EvidenceRanker
from rcaground.agents.rca import Claim
from rcaground.bench.faithfulness import FaithfulnessChecker
from rcaground.signals.alert_synth import synthesize_alert
from rcaground.signals.rcaeval import RCAEvalAdapter

case, ground_truth = next(iter(RCAEvalAdapter("tests/fixtures/rcaeval", "RE1-OB")))
pack = EvidenceRanker(case, synthesize_alert(case)).rank()

top = pack.items[0]
claim = Claim(
    text=f"{top.service} exhibited an anomaly",
    evidence_ids=[top.id],
    confidence=0.9,
)
checker = FaithfulnessChecker(pack)
stage1_ok, reason = checker.stage1_check(claim)  # offline existence + anomaly check
# Full two-stage check (stage 1 + entailment judge): score = checker.check_claim(claim)
```

## Live, record and replay modes

`rcaground.llm.client.LLMClient` supports three disk-cache modes, selected by
the `mode` argument or the `RCAGROUND_LLM_MODE` environment variable (the
explicit argument wins; default is `live`):

- **`live`** (default): check the disk cache first; on a miss, call the backend
  and store the response.
- **`record`**: always call the backend and overwrite any existing cache entry.
- **`replay`**: serve strictly from the disk cache without ever opening a
  network connection. A miss raises `rcaground.llm.client.CacheMiss` naming the
  full cache key, the model digest, and a short prompt hash.

```python
from rcaground.llm.client import CacheMiss, LLMClient

client = LLMClient(cache_dir=".llm_cache", mode="replay")
```

Or via the environment when replaying `run_faithfulness_study.py`:

```bash
RCAGROUND_LLM_MODE=replay python -m rcaground.bench.run_faithfulness_study --llm-cache .llm_cache
```

Cache keys are the SHA-256 of `(model_digest, system_prompt, prompt, max_tokens)`,
with `seed` appended only when `seed is not None` so existing `seed=None` cache
entries keep their original keys (temperature is fixed at `0.0`). Each cache
entry also records request audit metadata (`request_model_digest`, `seed`,
`max_tokens`, `system_prompt_hash`, `prompt_hash`, `mode`, `timestamp`); readers
ignore unknown fields so older cache files continue to load. The older
`live_calls_enabled=False` flag remains supported as a deprecated alias for
`mode="replay"` (emitting `DeprecationWarning`).

## Extending: custom baselines

Built-in per-case baselines (`B1`, `B2`, `B4`) register themselves in
`rcaground.bench.baselines`. You can plug in external or domain-specific
rankers (such as `B3`) with `register_baseline` and look them up with
`get_baseline`:

```python
from rcaground.bench.baselines import get_baseline, register_baseline
from rcaground.bench.run_benchmark import run_one_baseline

def my_ranker(case, inject_time=None):
    return sorted({k.split(":", 1)[0] for k in case.metrics})

register_baseline("MY_BASE", my_ranker)
fn = get_baseline("MY_BASE")
```

Once registered, `"MY_BASE"` can be listed in a benchmark YAML config's
`baselines` field or passed directly to `run_one_baseline`. Unknown baseline
IDs raise `ValueError` with the list of available IDs.

For reproducibility, `rcaground.audit.manifest.get_git_info()` records the
active git commit SHA and branch in run manifests via `git rev-parse`, falling
back to `("unknown", "unknown")` when run outside a git repository.

## Running on full datasets

```bash
python scripts/download_rcaeval.py --dataset RE1-OB    # into data/rcaeval/
python scripts/download_openrca.py --metadata-only     # into data/openrca/
```

LLM-backed components read an OpenAI-compatible provider from the environment:
`OLLAMA_BASE_URL` / `OLLAMA_MODEL` (default `llama3.1`) for a local model, or
`GROQ_API_KEY` together with an explicit `GROQ_MODEL` (required; no default is
hardcoded because cloud model tags rotate). With neither set, LLM baselines
degrade to an empty ranking rather than failing.

The default RCA generator (`ollama:llama3.1`) and default primary chat judge
(`ollama:qwen3.8:27b`) are intentionally chosen from different model families
to avoid sibling-model grading bias. The committed study artefacts under
`docs/faithfulness_task1.4/` were generated with `ollama:llama3.1` (RCA
generator), `ollama:qwen3.8:27b` (primary chat judge), and
`cross-encoder/nli-deberta-v3-base` (NLI comparison judge); study manifests
record the exact model digests used for each run.

## Repository layout

```
src/rcaground/
  signals/     benchmark adapters, shared types, alert synthesis
  graph/       dependency graph construction
  agents/      evidence ranking, reference RCA generator
  bench/       harness, baselines, faithfulness checker, metrics, configs
  audit/       run manifests, cost and timing ledger
  classifier/  fault taxonomy loader and normalisation helpers
  llm/         chat client and provider selection
  data/        fault taxonomy and alert rules
scripts/       dataset downloaders with checksum verification
docs/          evaluation protocol and committed study artefacts
tests/         unit, adapter-contract and fixture-based tests
```

## Provenance

This package was extracted from the author's AIOps research prototype in
[ai-payment-reliability-engine](https://github.com/sankaranainar-p/ai-payment-reliability-engine).
The application-specific code (triage classifier, remediation, API) lives
there; this repository holds only the domain-neutral evaluation core.

## Contributing and support

See [CONTRIBUTING.md](CONTRIBUTING.md). Questions and bug reports go to the
[issue tracker](https://github.com/sankaranainar-p/rcaground/issues).

## Citation

If you use `rcaground`, please cite it using the metadata in
[CITATION.cff](CITATION.cff).

## License

Apache License 2.0. See [LICENSE](LICENSE).
