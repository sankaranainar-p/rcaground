---
title: "rcaground: Reproducible evaluation of evidence grounding in LLM-generated root cause analysis"
tags:
  - Python
  - root cause analysis
  - AIOps
  - large language models
  - faithfulness
  - microservices
authors:
  - name: Sankaranainar Paramasivan
    orcid: 0009-0006-1738-3863
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 1 December 2026
bibliography: paper.bib
---

# Summary

When a large language model (LLM) diagnoses a failure in a microservice system, two distinct questions determine whether its output is trustworthy: whether it identifies the correct root-cause service, and whether each claim in its explanation is actually supported by the operational telemetry it was shown. Existing root cause analysis (RCA) benchmarks evaluate the first question, while general-purpose retrieval-augmented generation (RAG) evaluation frameworks address the second only over unstructured text passages.

`rcaground` is an open-source Python library for reproducible evaluation of evidence grounding in LLM-generated root cause analysis. It normalises public multi-modal microservice failure benchmarks into a unified `FailureCase` schema, builds deterministic evidence packs with stable evidence identifiers across metrics, distributed traces, and logs, and scores individual RCA claims using a two-stage faithfulness checker alongside ranking and causal-graph metrics. All tests and smoke benchmarks run offline on trimmed fixtures without API keys or full dataset downloads.

# Statement of need

Modern site reliability engineering (SRE) and AIOps workflows increasingly rely on LLMs to summarise incidents and propose root causes from heterogeneous telemetry. However, an LLM can name the right service by guessing from prior knowledge or service naming conventions while fabricating metric spikes, error traces, or causal edges between services that do not communicate. Conversely, an LLM can produce a faithful, well-grounded explanation of a downstream symptom when an upstream alert-synthesis step points it at the wrong service.

Researchers and practitioners evaluating LLM-based RCA systems need a reusable, domain-neutral harness that separates localization accuracy from claim-level evidence grounding, records exact model digests and run manifests for reproducibility, and handles the real-world quirks of public telemetry benchmarks without ad-hoc glue scripts. `rcaground` fills this gap by providing tested adapters, deterministic evidence ranking, two-stage claim verification, and structured audit artefacts in a single installable package.

# State of the field

Work relevant to `rcaground` falls into two largely separate ecosystems:

1. **Microservice RCA benchmarks.** RCAEval [@pham2025rcaeval] provides multi-modal fault-injection cases across Online Boutique, Sock Shop, and Train Ticket, together with statistical baselines such as BARO [@pham2024baro]. OpenRCA [@xu2025openrca] evaluates LLM agents on enterprise-scale telemetry across Bank, Telecom, and Market environments. Both benchmarks focus primarily on localization accuracy (such as AC@k and Avg@5) and final answer correctness, rather than verifying whether intermediate claims and causal explanations are grounded in the telemetry shown to the model.
2. **General LLM and RAG faithfulness frameworks.** Tools such as RAGAS [@es2024ragas], TruLens [@trulens], and DeepEval [@deepeval] evaluate faithfulness by checking whether generated statements are entailed by retrieved text chunks. While effective for document question answering, they do not parse time-series KPIs, compute robust baseline anomalies, construct service dependency graphs from distributed traces, or verify that claimed causal edges exist in the observed topology.

`rcaground` bridges these two areas. It consumes RCAEval and OpenRCA datasets directly, converts multi-modal telemetry into bounded evidence packs with stable identifiers (`kpi:<service>:<metric>`, `span:<trace_id>`, `logtpl:<hash>`), and evaluates both localization quality (AC@k, Avg@5, MRR, Lift@k) and explanation grounding (two-stage claim faithfulness and Hallucinated Dependency Rate).

# Software design

`rcaground` is structured as a modular, domain-neutral Python package (`src/rcaground/`):

- **Benchmark adapters (`rcaground.signals`)**: Normalises RCAEval (RE1/RE2) and OpenRCA (Bank, Telecom, Market.cloudbed-1, Market.cloudbed-2) datasets into `(FailureCase, GroundTruth)` pairs verified by a shared adapter contract test suite. Dataset quirks, such as timezone handling, millisecond versus second timestamps, missing modalities, and non-standard column names, are documented in `CONVERSION.md`. An isolated alert-synthesis module (`alert_synth.py`) constructs alerts from telemetry without ever accessing ground truth.
- **Dependency graph builder (`rcaground.graph`)**: Builds directed service dependency graphs from trace spans or static topology using NetworkX [@hagberg2008networkx], supporting critical-path traversal and causal-edge verification.
- **Deterministic evidence ranking (`rcaground.agents.evidence`)**: Scores KPI anomalies with median/MAD robust z-scores, error spans, and novel log templates, boosts evidence within two hops of the alerting service on the dependency graph, and returns a deterministically ordered `EvidencePack` capped at 40 items with token estimates.
- **Two-stage faithfulness checking (`rcaground.bench.faithfulness`)**: Stage 1 deterministically checks that every evidence ID cited by a claim exists in the evidence pack and exceeds a minimum anomaly threshold. Stage 2 evaluates entailment between the rendered evidence descriptions and the claim text using a chat-model judge from a **different model family** than the RCA generator (defaulting to `ollama:qwen3.8:27b` when the generator is `ollama:llama3.1`) to avoid sibling-model grading bias, with an NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`, based on DeBERTaV3 [@he2023debertav3]) available as a comparison point.
- **Benchmark harness and metrics (`rcaground.bench`)**: Runs YAML-configured evaluations across rule-based, BARO, single-prompt LLM, and OpenRCA-style agent baselines, computing AC@k, Avg@5, MRR, Lift@k, and Hallucinated Dependency Rate (HDR) over claimed causal edges (`rcaground.bench.dependency`). A human-rating harness supports inter-rater calibration via Cohen's $\kappa$ [@cohen1960kappa].
- **Reproducibility and audit (`rcaground.audit`, `rcaground.llm`)**: Pins model digests (`backend:model[@digest]`), caches LLM responses to disk for deterministic replay, and writes run manifests alongside a per-step cost and wall-clock ledger.

# Research impact and evaluation protocol

The repository ships a written evaluation protocol (`docs/protocol.md`) alongside committed faithfulness study artefacts (`docs/faithfulness_task1.4/`). Two empirical findings documented in the protocol illustrate why explicit grounding checks matter in RCA research. First, probing the NLI cross-encoder on real and adversarial RCA claims shows that it behaves as a shallow lexical restatement detector rather than a general RCA entailment judge: it assigns near-zero entailment to valid abstractive claims (such as interpreting a z-score spike as saturation), motivating the cross-family chat judge as the primary stage-2 evaluator. Second, auditing the earliest-breach alert synthesis step against ground truth reveals service mis-attribution in 8 of 10 RE1-OB study cases (and 93.0%, 200/215 cases, across the full RE1-OB and RE2-TT evaluation pool), demonstrating that faithful-to-evidence RCA claims can still reason over a downstream symptom's evidence pack unless alert attribution is tracked separately.

`rcaground` is verified by an automated offline test suite (over 280 tests across Python 3.10–3.13 in continuous integration), including hand-computed metric tests, property-based tests, adapter contract tests, and a smoke benchmark over committed fixtures.

# AI usage disclosure

Generative AI tools were used to assist with parts of this repository, as recorded in `AI_USAGE.md`. Anthropic Claude models (`claude-opus-5-5` and `claude-sonnet-5-5`) assisted with extracting the domain-neutral package from its upstream prototype, refactoring the OpenRCA adapter and downloader to support multiple systems, implementing the MRR and Lift@k metrics, and writing accompanying tests and documentation. AI tool usage during earlier upstream development prior to extraction was not recorded. The author framed the research problem, made all core architectural and methodological decisions (evidence pack design, two-stage faithfulness checking, judge family separation, and evaluation protocol), and reviewed, edited, and validated all AI-assisted contributions against the automated test suite and committed study artefacts.

# References
