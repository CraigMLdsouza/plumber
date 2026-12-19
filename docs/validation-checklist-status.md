# Validation checklist status

This document records what the current Plumber productization branch implements. Automated regression test names include the originating checklist ID where one exists. A passing structural check does not establish model accuracy.

## Implemented or materially advanced in this branch

| Checklist ID | Change | Verification |
|---|---|---|
| CON-01 | CSV header preflight rejects missing required columns before model inference | test_CON_01_* |
| CON-09 | Duplicate CSV headers rejected; aliases accepted | CSV header preflight tests |
| PRV-02 | Mock Ollama captures the actual prompt payload and proves allow-listed values only | test_PRV_02_* |
| PRV-04 | Failure logs store output digest/length, not raw model output | test_PRV_04_* |
| PRV-05 | Non-loopback Ollama endpoints require explicit remote opt-in | test_PRV_05_* |
| MDL-05 | Ollama done_reason=length is a failed generation even if partial content parses | test_MDL_05_* |
| POL-01–03 | Array/boolean consistency, required evidence citations and prompt-scope citations enforced | Existing output governance tests |
| POL-06 | Declarative conditional evidence references can require or forbid citations based on input values | test_POL_06_* |
| SAF-01 | Configurable prohibited terms are rejected in output strings | test_SAF_01_* |
| BHV-04 | Effective options follow CLI > environment > behavior YAML > default and report their source | test_BHV_04_* |
| RES-01 | A torn JSONL tail is separated from the next append; malformed tail remains ignorable | test_RES_01_* |
| RES-05 | Resume and aggregates use the latest record per row; older row-number-less fixtures remain readable | test_RES_05_* |
| TRC-01/04 | Traces include contract hash, timestamp, trace schema version, attempts, schema/policy booleans and named checks; legacy validated remains | Output trace tests |
| SEC-01 | Output/report path checks reject parent traversal and symlink components | test_SEC_01_* |

The reusable vaiibu.plumber.testing.MockOllamaServer helper provides local request capture and scripted HTTP/JSON/NDJSON responses for deterministic provider tests.

## Still open release gates

These are not claimed as complete by this branch:

- Full canary sweep over every excluded field across requests, stdout/stderr, exceptions, temporary files, and crash artifacts.
- Complete transport fault suite: timeouts, resets, malformed response envelopes, Ollama restarts, model pulls and provider recovery.
- Stable row identifiers that survive CSV insertion/reordering, plus cross-process output locking and a full kill-at-every-write-stage test.
- Input coercion fidelity, all CSV encoding/format edge cases, cross-field rules, million-row memory and performance benchmarks.
- Value fidelity, maximum flag caps, priority/flag consistency, and a domain-reviewed 200+ row golden set with precision/recall and rules-only baseline.
- Hybrid mode, evaluation CLI, OpenAI-compatible/llama.cpp providers, observability/OpenTelemetry, policy approval workflows and signed behavior bundles.
- macOS CI, 24-hour soak/chaos testing, SBOM/signing/license audit and clean-machine quickstart verification. A Windows Python matrix is included in this branch but remains unverified until its checks pass.
- Documentation error catalog and full model-quality report for each shipped example behavior.

## Release guidance

Do not label Plumber 1.0-ready until all P0 checks are automated and pass, at least 95% of P1 checks pass with owners for exceptions, cross-platform CI is green, soak/fault recovery is demonstrated, and each shipped behavior has an independent model-quality report. Plumber validation demonstrates contract and policy compliance for configured checks, not that an LLM's interpretation is factually correct.
