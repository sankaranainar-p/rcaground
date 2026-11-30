# Security policy

## Supported versions

rcaground is pre release. Only the latest commit on `main` and the latest tag are supported.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it through GitHub private vulnerability reporting: open the repository's Security tab and choose "Report a vulnerability".

Include what you found, the steps to reproduce it, and the version or commit. You should get a first reply within 7 days. This is a one person project, so fix times vary with severity.

## Scope

In scope: the `rcaground` Python package (`src/rcaground/` — signal adapters, causal graph builder, evidence ranker, faithfulness checker, benchmark harness, audit ledger, and LLM client), dataset download scripts (`scripts/`), and the CI configuration.

Out of scope: vulnerabilities in third party dependencies with no rcaground specific impact (report those upstream), and results of running rcaground on telemetry datasets or LLM providers you do not control.

## Handling of telemetry and trace data

rcaground reads metrics, logs, and distributed traces and sends evidence summaries to configured LLM providers (`OLLAMA_BASE_URL`, `GROQ_API_KEY`). Production telemetry and LLM prompts can contain credentials, customer identifiers, or internal host details. Treat them as sensitive, and do not attach real production telemetry to public issues.
