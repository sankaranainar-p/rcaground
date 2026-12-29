# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- Removed `CASE: {case_id}` from `RCAAgent` prompts (`src/rcaground/agents/rca.py`)
  and `System: {case.system}` from the single-prompt LLM baseline
  (`src/rcaground/bench/baselines/single_prompt_llm.py`) so ground-truth service
  names, fault types, and dataset names cannot leak into model prompts. Added
  multi-adapter prompt-leakage tests (`tests/test_prompt_leakage.py`). (Closes #28)

### Added
- Counterfactual evidence-dependence evaluation (`rcaground.bench.dependence`
  and shown-only perturbation operators `drop_cited`, `drop_random`,
  `drop_service`, `drop_iterative` in `rcaground.perturb`): adds
  `RCAAgent(..., allow_abstain=True)` with `INSUFFICIENT_EVIDENCE` abstention
  and `all_cited_shown_ids` tracking (default prompt unchanged), computes
  `S_cited`, `S_random`, `S_service`, paired `D = S_random - S_cited`,
  abstention rates, iterative survival curve & area, grounding gap, seeded
  paired bootstrap CIs, exact two-sided McNemar test, and `D` split by
  `alert_names_predicted`, plus CLI `python -m rcaground.bench.dependence`
  writing `per_case.jsonl`, `metrics.json`, and `manifest.json`. Documented in
  `docs/protocol.md` and covered by offline mock-LLM tests in
  `tests/test_evidence_dependence.py`. (Closes #33)
- Name-blind evaluation mode (`rcaground.perturb.anonymize(case, seed=0)`,
  `anonymize_evidence_pack`, `deanonymize_ranking`, and `--name-blind` in
  `rcaground.bench.run_benchmark`): replaces all service names with sorted
  `svc_NN` tokens across metrics, logs, traces, topology, and evidence packs
  (longest-first on token boundaries, preserving metric suffixes and
  tie-breaking), maps rankings back before scoring, and reports original vs
  name-blind `AC@k`, `Avg@5`, `MRR`, and `Lift@5` side by side in `metrics.csv`.
  Documented in `docs/protocol.md` and covered by `tests/test_name_blind.py`.
  (Closes #29)
- `LLMClient` cache modes `live`, `record`, and `replay` (via `mode=` or
  `RCAGROUND_LLM_MODE`, argument wins), `CacheMiss` exception naming the full
  key, model digest and short prompt hash, optional `seed` in the cache key
  (only when `seed is not None`, preserving all existing `seed=None` keys),
  and per-entry request audit metadata (`request_model_digest`, `seed`,
  `max_tokens`, `system_prompt_hash`, `prompt_hash`, `mode`, `timestamp`).
  `live_calls_enabled` remains as a deprecated alias emitting
  `DeprecationWarning`. (Refs #4)

## [0.1.2] - 2026-12-10

### Added
- Baseline registry in `rcaground.bench.baselines` (`register_baseline(id, fn)`,
  `unregister_baseline(id)`, `get_baseline(id)`, and `available_baseline_ids()`).
  Built-in baselines (`B1`, `B2`, `B4`) register themselves on import, and
  `run_benchmark` resolves all baselines through the registry (raising a clear
  `ValueError` for unknown IDs).
- `rcaground.audit.manifest.get_git_info()` implemented via `git rev-parse HEAD`
  and `git rev-parse --abbrev-ref HEAD`, falling back to `("unknown", "unknown")`
  outside a git repository.
- Unit tests for manifest git info (`tests/test_audit_manifest.py`) and the
  baseline registry including external baseline registration
  (`tests/test_baseline_registry.py`), plus README documentation under
  "Extending: custom baselines".

## [0.1.1] - 2026-12-05

### Added
- JOSS paper draft (`paper/paper.md`, `paper/paper.bib`) and automated draft-PDF GitHub Actions workflow (`.github/workflows/paper.yml`).
- `Use as a library` Python API example in `README.md` with an automated test (`tests/test_readme_example.py`) that executes it against the committed fixtures.
- `src/rcaground/py.typed` (PEP 561 marker), PyPI project URLs in `pyproject.toml`, and coverage + non-editable wheel verification in CI.

### Changed
- `GROQ_MODEL` is now required when `GROQ_API_KEY` is configured instead of defaulting to the retired `llama3-8b-8192` model.
- Updated `README.md` with PyPI installation commands, Zenodo DOI badge, MRR/Lift@k/HDR metrics, judge-family separation notes, and updated provenance pointing to `ai-payment-reliability-engine`.
- Added Zenodo DOI (`10.5281/zenodo.24707468`) to `CITATION.cff` and unified `.mailmap` author entries.

## [0.1.0] - 2026-11-25

### Added
- `Claim.causal_edges` (optional, default empty), an opt-in
  `RCAAgent(..., request_edges=True)` prompt that asks for them (the default
  prompt is byte-identical, pinned by a hash test), and
  `rcaground.bench.dependency` with `classify_edge` and
  `hallucinated_dependency_rate` (HDR). The definition, the four edge classes
  and the limits of the check are in `docs/protocol.md`.
- `mean_reciprocal_rank` and `lift_at_k` in `rcaground.bench.metrics`; the
  benchmark harness records each case's candidate-service count and writes
  `mrr` and `lift_at_5` columns to `metrics.csv` beside `avg_at_5`. Both
  definitions, including the ratio-of-means choice and how N is defined, are
  in `docs/protocol.md`.
- `OpenRCAAdapter(root, system="Bank")` with a per-system `LAYOUTS` table
  (timezone and telemetry file layout). Only Bank is verified; other systems
  raise `NotImplementedError` until verified against real files. Bank case IDs
  are unchanged. `scripts/download_openrca.py` takes `--system`.
- Telecom layout for the OpenRCA adapter (container and app metrics only; no
  logs, spans or other metric files yet). `SystemLayout` now carries per-system
  metric column names and time unit; Bank's output is unchanged and pinned by a
  test. `CPU fault`, `network delay` and `network loss` map to the `cpu`,
  `delay` and `loss` fault classes. The downloader skips layout paths a system
  does not have.
- Market layouts for the OpenRCA adapter: `Market.cloudbed-1` and
  `Market.cloudbed-2` (`Market/cloudbed-1` is accepted and normalised), loading
  container and service metrics only. IDs contain no slash (case ID
  `OpenRCA-Market.cloudbed-1_3_node-1`, system `openrca_market.cloudbed-1`).
  Market's CPU, memory, disk, latency and packet-loss `reason` values map to
  the `cpu`, `memory`, `disk`, `delay` and `loss` fault classes. The
  downloader accepts both spellings. Logs, traces and the other metric files
  are tracked in #21.
- Synthetic Telecom test fixture (`tests/fixtures/openrca_telecom_synthetic/`)
  and an opt-in real-data test selected by `RCAGROUND_OPENRCA_ROOT`.
- Initial extraction from `ai-agentic-works/ai-payment-reliability-engine`
  with git history preserved: RCAEval and OpenRCA adapters, evidence ranking,
  dependency graph builder, reference RCA generator, two-stage faithfulness
  checker, benchmark harness with baselines B1, B2, B4 and B5, human-rating
  harness, run manifests and cost ledger.
- `docs/protocol.md`, ported from the upstream evaluation protocol, and the
  committed faithfulness study artefacts it cites.
- Packaging (`pyproject.toml`, src layout), CI on Python 3.10 to 3.13,
  contribution guidelines, citation metadata and AI usage disclosure.

### Changed
- `OpenRCABankAdapter` is now a deprecated alias for
  `OpenRCAAdapter(root, system="Bank")` and emits `DeprecationWarning`.
- Domain-specific service level indicator names replaced with generic ones.
- `pytz` replaced with the standard library `zoneinfo`.

### Removed
- B3 (ML triage) baseline and the scripts that depended on the upstream
  triage classifier.
