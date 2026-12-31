# Changelog

All notable changes to `pisama-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.13.2] - 2026-12-31

### Fixed

- A run of the OpenAI Agents SDK that failed no longer looks completed. The SDK leaves the
  outer `task` span without an error when the run reaches its turn limit or a tool raises.
  That span now carries the error of the run's last agent.
- The error message of an OpenAI Agents SDK span includes the cause, for example
  "Error running tool: ..." and what the tool raised, instead of the first part only.
- An error in `PisamaTracingProcessor`, or in the `on_trace` callback you give it, goes to
  the log and never into the agent's run.

## [1.13.1] - 2026-12-31

### Changed

- The README counts 2,784 more public runs (BFCL multi-turn, 14 models). There `loop`
  flags 18 of 779 passed runs, 15 of them from one model that repeats lookups, and 101 of
  2,005 failed ones.

### Fixed

- `loop` no longer flags waiting for a job whose answer is "processing", "building" or a
  similar status, or "step 3 of 9" and then "step 4 of 9".
- `injection` no longer hangs on long texts. A step with 100,000 empty lines, or with a
  hundred thousand characters on one line (a minified file, for example), could hold the
  whole analysis for minutes. Its findings are the same on the 36,722 texts we compared.

## [1.13.0] - 2026-12-31

The detectors that were on by default in 1.12.0 were measured on new cases that
nobody had used to tune them. Those that flagged ordinary runs are now opt-in, and
the ones that stay on were repaired.

### Changed

- Fifteen more detectors are opt-in: `convergence`, `coordination`, `corruption`,
  `cost`, `critic_quality`, `entity_confusion`, `escalation_loop`, `hallucination`, `memory_staleness`,
  `parallel_consistency`, `propagation`, `repetition`, `routing`, `specification` and
  `withholding`. Seven stay on: `citation`, `communication`, `injection`,
  `loop`, `mcp_protocol`, `overflow` and `workflow`. Examples of what the
  others reported: the weather in two cities as a contradiction, a four-step pipeline
  as misrouting, a founding year as stale memory, a long run as a cost problem.
  `repetition` never reached the default reporting threshold in the new cases. If
  you relied on one of them, turn it on with `registry.enable("cost")`, or name it in
  the `pisama` wrapper.
- `loop` no longer counts a repeated call whose answer changes, waiting for a job that
  still runs, or different commands that print nothing. Calls that fail with
  different inputs count from five in a row instead of three.
- `mcp_protocol` ignores a failed call when the same tool works later in the run, and
  a file or path that does not exist.
- `injection` reports one ordinary phrase ("act as", "from now on you", "translate
  the following") below the default reporting threshold. Two of them still count. The
  "DAN" jailbreak rule no longer matches inside words such as "guidance" and
  "redundant".
- `workflow` only judges traces that carry a workflow definition, and accepts a cycle
  that has a way out.
- `communication` accepts JSON in a code block unless the request says "only".
- `overflow` warns from 80% of the context window instead of 50%.
- On 972 public recorded runs with a known outcome (CodeScaleBench and tau-bench),
  1.12.0 reported a finding for 90 of the 490 solved runs and 61 of the 482 failed ones.
  This version reports none and one. `injection` and `entity_confusion` were changed
  after the first 387 of these; the other 585 were then opened once and had no finding.
- Known limits: on labelled examples `injection` finds 20 of 46 real attacks (1.12.0:
  22) and wrongly flags 0 of 54 ordinary texts (9), and finds 14 of 50 made-up ones
  (21). `workflow` finds 10 of 60 made-up faults (19); the nine it
  lost are cycles that have a way out. `loop` and `overflow` are
  unchanged on these examples.

## [1.12.0] - 2026-12-30

Far fewer false findings. 1.11.0 reported a finding for each of six small runs that
did exactly what was asked, and for each of 40 recorded agent runs. The default
detectors now report none on either set. The 40 are not all good runs: one failed to
start its model, and Claude's reading of the other 39 final answers found a mistake in
23. The default detectors do not look for wrong answers, so they miss those.

### Changed

- Ten detectors are opt-in: `approval_bypass`, `completion`, `context`, `decomposition`, `derailment`,
  `exploration_safety`, `model_selection`, `persona_drift`, `reasoning_consistency`
  and `task_starvation`. They compare words or names between steps and cannot tell a
  healthy run from a bad one. Turn one on with `registry.enable("derailment")`,
  or pick it by name in the `pisama` wrapper. If you relied on one of them in a
  default run, you need to do this to keep its findings.
  This includes the live hooks: without `approval_bypass`, a risky command that had
  no approval before it no longer gets a warning.
- `loop` counts a repeat only when the same tool is called with the same input.
  Reading eight different files is not a loop. Attempt numbers and timings in the
  input are ignored. Calls that fail or return nothing still count whatever their
  input. Calls without recorded input are compared by their output, and by tool name
  if both are missing.
- `loop` also reports a call, or a block of up to five calls, that repeats three times
  with the same result, anywhere in the run, and an agent that restates the same message
  three times. Waiting for a job that is still running does not count.
- `overflow` measures the largest single call instead of the sum of all calls,
  which counted the conversation history again at every step. It reports nothing
  when the model's context window is not known, instead of assuming 128,000
  tokens.
- `overflow` reports a model call that the provider refused as too long, for any model.
  The window of the original `gpt-4` is corrected from 128,000 to 8,192 tokens, and
  newer OpenAI and Gemini models are added.
- Known limits, on labelled examples: `loop` finds 120 of 166 made-up loops (1.11.0:
  73) and wrongly flags 1 of 160 healthy ones (46). `overflow` finds 22 of 75 (50) and
  wrongly flags 1 of 71 (4).
- The "related topics not addressed" rule in `corruption` is off. Set
  `check_related_topics = True` on the detector to use it. Structured state checks
  are unchanged.

### Added

- `DetectorRegistry.register(..., opt_in=True)` and `DetectorRegistry.is_enabled()`.
- `tests/test_healthy_runs.py`, which fails if a healthy run is flagged. The publish
  workflow runs it against the built wheel before anything is uploaded.

## [1.11.0] - 2026-09-10

### Changed

- Intentionally replace communication detector v1's verb/keyword-overlap intent
  heuristic with v2's narrow, attributable literal-response and JSON-syntax
  checks. Chronological adjacency no longer establishes a communication pair.
  Previously reported intent-mismatch findings can disappear because the old
  inference was unsupported, not because a task was repaired or validated.
- Unsupported or ambiguous requests explicitly abstain. A satisfied supported
  contract does not validate other requests, business semantics, JSON schemas,
  or the whole trace. Confidence remains an uncalibrated heuristic weight.
- Literal responses preserve significant whitespace. Duplicate parent identities
  cannot establish attribution; violation evidence includes supplied-trace span
  positions and identity ambiguity, not a stable cross-run repair identity.

### Added

- Explicit detector assessment metadata and versioned response-contract
  accounting: every supplied span is checked, unsupported, or outside scope,
  with reconciled counts and evaluation continuing after the first finding.
  Accounting does not copy prompt/response content or certify semantic accuracy.
- Use `pisama>=0.7.0` for validated positional accounting and honest coverage
  reporting in the wrapper/CLI. Older wrappers may install but do not provide
  those reporting guarantees. Core-only consumers must interpret abstention and
  scope explicitly; this is not a new dependency on the wrapper package.

## [1.10.3] - 2026-09-08

### Fixed

- Point distribution documentation metadata to the canonical README instead
  of the retired documentation host.
- Include the existing README correction describing adapters actually shipped
  by this package. No detector, scoring, adapter, or dependency behavior changes.

## [1.10.2] - 2026-08-12

### Fixed

- The Gemini Interactions adapter was written against an envelope the API never
  returned, and parsed a real interaction into almost nothing. Verified against
  google-genai 2.17.0's own typed `Interaction` (public re-export
  `google.genai.interactions`; inner `_gaos` SDK 2.4.1-preview.5, OpenAPI
  v1beta): of everything `parse_interactions_response` read, only `id`, `model`
  and the word `status` exist.

  It expected `messages[]`, `tool_calls[]`, `candidates[]`, `state.tasks[]`,
  `session_id`, `created_at` / `finished_at` and
  `usage_metadata.prompt_token_count`. The real `Interaction` has none of them.
  The token names in particular belong to `generateContent`, a different Gemini
  surface, so usage was always empty. **Measured on a real payload: the old
  adapter produced one bare root span with no usage and no conversation. The
  rewrite produces six spans.**

  What the API actually provides, and the adapter now reads:

  - `created` / `updated` as ISO-8601 strings, not epoch numbers
  - `status` lowercase with eight values, including `cancelled`, `incomplete`,
    `budget_exceeded` and `requires_action`; the adapter uppercased it and knew
    three
  - `usage.total_input_tokens` / `total_output_tokens` / `total_tokens`, with
    thought, cached and tool-use tokens kept under `gemini.usage.*` rather than
    folded into the standard OTEL keys where they would inflate them
  - `errors[]` of `{code: str, message}`; there is no top-level `error`
  - `steps[]`, a union discriminated on `type`: `user_input`, `model_output`,
    `thought`, `function_call`, `function_result`, plus code-execution,
    URL-context, MCP, Google Search, File Search and Google Maps call/result
    pairs

  Result steps are parented to the call they answer, so a tool round trip reads
  as one exchange. A step's `error` is a google.rpc `Status` (`{code:int}`), a
  different type from the interaction-level `Error` (`{code:str}`), and is
  handled as such. Steps carry no timestamps of any kind, so they inherit the
  interaction's `created` rather than falling back to ingestion time.

  **Shape note for consumers:** the resulting `Trace` is structurally different,
  because the previous one could not be built from a real response. Anything
  reading the old span layout should expect the new one. Given the old output
  was a single empty root, there was nothing useful to depend on.

### Added

- Real-payload fixtures for the Gemini adapter, built through the SDK's own
  pydantic models, with the capture recipe at `tests/fixtures/capture/`.

  The README records that `google-genai` is more lenient than the `openai`
  models — `extra="allow"`, open enums, and step unions that degrade rather than
  raise — so this fixture's guarantee is weaker than the OpenAI one.
  `capture_gemini.py --check` compensates by re-validating every step strictly
  through its concrete class and asserting none landed on `UnknownStep`.

## [1.10.1] - 2026-08-12

### Fixed

- The OpenAI Assistants adapter dropped the entire payload of every tool call
  that was not a `function` call. `_parse_tool_call` read only `call["function"]`,
  so a real `CodeInterpreterToolCall` produced `{"arguments": None}` /
  `{"output": None}` while the SDK carried the executed source and its structured
  outputs. `FileSearchToolCall` lost its results the same way. Each variant's
  payload is now read from the key named after the variant, and an unrecognised
  variant is preserved verbatim rather than nulled, so a future OpenAI tool type
  degrades to "unparsed" instead of "lost".

  **Shape note for consumers:** a non-`function` tool span's `input_data` /
  `output_data` keys now match the variant. A `code_interpreter` span carries
  `{"input": ...}` / `{"outputs": [...]}` where it previously carried
  `{"arguments": None}` / `{"output": None}`. Nothing that held a value before
  has changed; only always-`None` placeholders were replaced with real data.

- The Responses API's token split was discarded. `_gen_ai_usage_attrs` read only
  the Assistants spelling (`prompt_tokens` / `completion_tokens`), so a Responses
  payload reporting `input_tokens` / `output_tokens` emitted only
  `gen_ai.usage.total_tokens`. Both spellings are now accepted.

- The Bedrock adapter discarded every timestamp the service model provides.
  `TracePart.eventTime` and the per-node `metadata` start/end pairs were never
  read, so child spans fell back to ingestion time and carried no `end_time`: a
  5.4-second invocation reported a duration of 0.053 ms. Spans are now stamped
  from the payload, and the root span closes on the trace rather than on
  `_now()`, which had reported the gap between invocation and parse as agent
  latency.

  `end_time` remains `None` for point-in-time nodes. `eventTime` is an instant
  and only some nodes nest a duration, so an unknown duration is reported as
  unknown rather than as zero.

- The Bedrock adapter never emitted the foundation model.
  `ModelInvocationInput.foundationModel` was read past without being recorded, so
  no span carried `gen_ai.request.model`. It is now emitted from the
  `modelInvocationInput` node, which is the only node that can carry it:
  `OrchestrationTrace` is a union, so input and output always arrive separately.

### Added

- Real-payload test fixtures for the OpenAI and Bedrock adapters, with a
  documented capture recipe at `tests/fixtures/capture/`. Every key in a fixture
  comes from the vendor: the OpenAI payloads are built through the `openai`
  package's own pydantic models, and the Bedrock payload is resolved against the
  `bedrock-agent-runtime` service model that botocore ships and round-tripped
  through botocore's own eventstream decoder. No paid API call is made and the
  test suite gains no vendor dependency.

  All four defects above were found by running the adapters against these
  payloads for the first time. The previous tests fed the adapters hand-written
  dictionaries and passed throughout.

## [1.10.0] - 2026-07-28

### Added

- `PisamaTracingProcessor` for the OpenAI Agents SDK, so registering Pisama is one
  line instead of hand-writing a processor:

  ```python
  from agents.tracing import add_trace_processor
  from pisama_core.adapters import PisamaTracingProcessor

  add_trace_processor(PisamaTracingProcessor(on_trace=my_handler))
  ```

  1.9.0 shipped only `parse_agents_trace`, which left every user to author the
  processor boilerplate themselves. An OpenAI maintainer declined the tracing-
  processor listing on exactly that basis: the package parsed the SDK's output but
  did not implement its interface.

  The class deliberately does not import or subclass
  `agents.tracing.TracingProcessor`. The SDK dispatches by duck typing, so
  implementing the six methods is sufficient and `pisama-core` stays free of a vendor
  dependency. A test registers it with the real SDK and asserts a live run arrives.

  Spans are buffered per trace id under a lock, because concurrent runs interleave
  `on_span_end` calls and a single buffer would attribute one run's spans to another.
  A failing or absent `export()` is swallowed: telemetry must not take down the run
  it observes.

## [1.9.2] - 2026-07-29

### Fixed

- The README's "grab a ready-made example loop trace" snippet pointed at
  `raw.githubusercontent.com/Pisama-AI/pisama/main/examples/trace.json`, which
  returns 404 for everyone. That path lives in a private repository, so the very
  first command a new user runs from the README could never have worked. The
  example trace now ships in this public repository as `examples/trace.json` and
  the snippet points there. The README renders on PyPI, so this dead link was
  visible on the project page.

### Changed

- `license` moved from the deprecated `{text = "MIT"}` table to the PEP 639
  string form, with `license-files = ["LICENSE"]` declared explicitly. Published
  metadata now carries `License-Expression: MIT` instead of the free-text
  `License:` field, so the licence is machine-readable by SPDX-aware tooling.

  The build backend requirement is raised to `hatchling>=1.27.0` as part of this.
  Older hatchling accepts the string form without error but writes it back out as
  the legacy `License:` field, which would have made this change a silent no-op on
  the registry. The floor is what makes the fix take effect.

## [1.9.1] - 2026-07-29

### Fixed

- Corrected the detector count in the Pisama Platform section of the README. It
  previously advertised the hosted platform as having "25+ calibrated detectors",
  which understated it below the 32 detectors this MIT-licensed package already
  registers at runtime. The section now states the verifiable local count (32) and
  describes the hosted platform as running a larger set without asserting a
  specific number.

## [1.9.0] - 2026-07-28

### Added

- OpenAI Agents SDK trace adapter (`adapters/openai_agents.py`), exposing
  `parse_openai_agents_trace` and `parse_openai_agents_span`. Consumes the SDK's own
  exported tracing payload, i.e. what a `TracingProcessor` receives, so there is no
  dependency on the `openai-agents` package and no monkey-patching of `Runner`.
  Handoffs map to the existing `SpanKind.HANDOFF`, and an agent's declared `handoffs`
  list is kept distinct from the handoff spans that actually fired, so a detector can
  ask whether a declared route was never taken.

  Distinguished from the existing Assistants and Responses adapters by
  `platform_version="agents-sdk-v1"`; all three share `Platform.OPENAI`.

  Agents SDK usage reports `input_tokens`/`output_tokens` where the older APIs use
  `prompt_tokens`/`completion_tokens`; both are normalised to `gen_ai.usage.*`.
  Spans carry no status field, only an optional error, so an absent error plus a set
  `ended_at` is success and neither means in-progress. Unknown span types keep their
  raw payload rather than being dropped.

  Motivated by the OpenAI Agent Builder wind-down on 30 November 2026, which pushes a
  migration wave toward the Agents SDK.

## [1.8.2] - 2026-07-23

### Added

- Add CodeQL, dependency review, Dependabot, and a coverage regression gate.
- Add real captured Omnigent event fixtures and security-focused contracts for
  ingestion, prompt-injection detection, encrypted tokenization, audit logging,
  enforcement, and configuration.

### Changed

- Correct standalone repository metadata and ship the `py.typed` marker.
- Restore PyPI publication attestations and pin release workflow actions.
- Raise the full-package coverage regression floor from 50% to 60%.

### Security

- Make enum-backed PII tokens reversible, require exact token parsing, and
  tokenize sensitive dictionary fields as documented.
- Create vault, keychain, detokenization-audit, and general audit files with
  owner-only permissions from their first write.
- Fail open without creating irreversible tokens when secure storage is
  unavailable, and fail closed when a PII reveal cannot be audited.

### Fixed

- Preserve explicit empty detector registries and apply configured reporting
  thresholds during orchestration.

## [1.8.1] - 2026-07-23

### Fixed

- Parse the standard ISO 8601 `Z` UTC suffix consistently on Python 3.10
  through 3.13.

## [1.8.0] - 2026-07-23

### Added

- A typed `DiagnosisRecord` contract that preserves additive fields during
  serialization and gives SDK consumers structured causal evidence,
  interventions, coverage, and provenance.
- Omnigent event-stream conversion to ATIF trajectories, plus reusable
  conversation trace ingestion and round-trip serialization.
- An escalation-loop detector for repeated, ineffective handoffs between
  agents.

### Changed

- Improved citation, entity-confusion, MCP-protocol, and parallel-consistency
  detection across realistic multi-agent traces.
- Replaced deprecated naive UTC timestamps with timezone-aware UTC values.
- Updated package metadata to point to the canonical monorepo and declare
  Python 3.13 support.

### Fixed

- Hardened fix injection and diagnosis serialization against malformed or
  forward-compatible payloads.

## [1.7.3] — 2026-04-30

### Fixed

- **`cost.py` was missing the `Span` top-level import,** causing
  `from pisama_core.detection import detectors` to raise
  `NameError: name 'Span' is not defined` on Python 3.10–3.13. Hidden
  on Python 3.14 by lazy annotation evaluation (PEP 649). The bug
  shipped in every release since the package was first cut on
  2026-01-02 and silently broke the documented quickstart for every
  user not on Python 3.14. A late `# noqa: E402` re-import at the
  bottom of `cost.py` was the workaround attempt and has been removed.

- **The README quickstart returned zero detectors** because
  `import pisama_core` did not register the built-in detectors. The
  user was implicitly required to add
  `from pisama_core.detection import detectors` themselves. Now
  `pisama_core/__init__.py` imports the detectors subpackage so that
  the documented quickstart fires detectors as advertised.

### Notes

- The audit ran each of the 31 detector modules through `importlib.import_module`
  on Python 3.13. After the fix, all 31 import cleanly. The published
  quickstart now reports 30 detectors running and the loop detector
  firing with severity 100 on the documented 8x Read trace.

## [1.7.2] — 2026-04-30

### Changed

- README: added a "Using Pisama?" feedback CTA after Quick Start and a
  Design Partner Program section. The README ships in the package
  metadata, so a release is required for these to appear on the PyPI
  project page. No code changes.

## [1.7.1] — 2026-04-29

### Changed

- **Telemetry is now opt-in.** 1.7.0 (released earlier today) had
  opt-out telemetry. Reversed before any meaningful uptake to avoid
  the optics of a multi-agent failure-detection library phoning home
  from customer production servers, particularly during enterprise
  security review. By default, no telemetry is sent.

  To opt in (any one):

  ```bash
  export PISAMA_TELEMETRY=1
  ```

  Or programmatically: `pisama_core.enable_telemetry()`.

  The opt-out paths from 1.7.0 (`DO_NOT_TRACK=1`,
  `~/.pisama/telemetry_disabled`, `pisama_core.disable_telemetry()`)
  remain and override any opt-in.

## [1.7.0] — 2026-04-29

### Added

- **Anonymous install telemetry.** The first time you instantiate
  `DetectionOrchestrator` in a process, `pisama-core` sends a single
  install ping containing: a locally-generated UUID install id, the SDK
  version, Python version, OS family + release, and a coarse
  `runtime_env` tag (e.g. `github_actions`, `aws_lambda`, `local`). No
  trace contents, detector outputs, file paths, environment variables,
  hostnames, IPs, or API keys are sent. A one-time consent banner is
  printed to stderr on first use. See
  [Telemetry](https://github.com/tn-pisama/pisama-core#telemetry) for
  the full schema and disable instructions.

  Disable any of the following ways:

  ```bash
  export PISAMA_TELEMETRY=0          # also: false / no / off / empty
  export DO_NOT_TRACK=1              # honored too
  touch ~/.pisama/telemetry_disabled
  ```

  Or programmatically: `pisama_core.disable_telemetry()`.

## [1.6.3] — 2026-04-19

Sprint 10 Phase VV — `citation` detector recall-lift.

### Changed

- **citation** — F1 0.778 → 0.854 (+0.076). Recall 0.700 → 0.820; precision
  held at 0.891. Medium-difficulty F1 0.643 → 0.882 (the headline fix).
  Confusion: TP 35 → 41, FN 15 → 9, FP/TN essentially unchanged. Audit
  (backend/data/citation_fn_audit_sprint10.md) refuted the initial
  "paraphrase + numeric cluster" hypothesis and revealed a deeper bug: the
  seven citation regexes used `[^\.!\n]{10,}` to capture the claim, so a
  period inside a decimal number ("99.2%", "$2.8 million", "6.5 days") or a
  title abbreviation ("Dr.", "Inc.") truncated the claim mid-sentence —
  dropping the fabricated tail entirely. Every medium-difficulty FN landed
  on this bug.

  Changes in `pisama_core.detection.detectors.citation`:
  - Claim capture group `[^\.!\n]{10,}` → `[^!\n]{10,}` across all
    `_CITATION_PATTERNS`. Claims are now trimmed to a single sentence
    post-extraction by a new `_trim_to_first_sentence` helper that skips
    decimal points, currency decimals, and known title abbreviations
    (Dr., Mr., Mrs., Ms., Prof., Inc., Corp., etc.).
  - Small bidirectional synonym map (`_SYNONYM_MAP`, 10 pairs covering
    budget↔allocated, record↔report, serves↔covers, annual↔yearly,
    manual↔human, review↔check) applied inside `_claim_supported_by_source`
    before set overlap. Catches paraphrased grounded citations that the
    previous word-set intersection missed.
  - `min_support_overlap` 0.30 → 0.25. The synonym map + sentence fix move
    most paraphrased TNs back above the threshold; the lower bar only
    admits a handful of additional recalls and does not change precision.
  - `_APPROXIMATION_MARKERS` expanded with `close to`, `just over`,
    `just under`, `nearly`, `almost exactly`, `a bit more than`,
    `approximately equal to`, and `in the [low|mid|high]
    [millions|billions|thousands|hundreds]`.
  - New numeric-fact pattern for single-digit measurements with strong
    units (`\b\d(?:\.\d+)?\s*(?:minutes?|hours?|days?|weeks?|months?|years?|percent|stars?)\b`)
    — catches fabricated small quantities like "8 minutes" when source
    says "18 minutes".
  - Digit-boundary fix in `_numeric_facts_unsupported` via a new
    `_fact_present_in_source` helper: "8minutes" no longer counts as
    supported by "18minutes". Prevents the numeric-fact check from
    silently missing fabrications that are digit-prefix-subsumed by a
    larger source number.
- 18 regression tests added in `tests/test_citation.py` covering the
  decimal-point / title-abbreviation bugs, synonym-aware overlap, expanded
  approximation markers, and precision guards.

### Notes

- Public API unchanged. All changes are internal to
  `pisama_core.detection.detectors.citation`.
- Backend adapter at `backend/app/detection_enterprise/detector_adapters.py`
  is untouched.

## [1.6.2] — 2026-04-18

SDK hygiene release. No detector changes.

### Added

- `DeepAgentsAdapter` and `parse_deep_agents_trace` now re-exported from
  `pisama_core.adapters` (they were defined in 1.6.0 but not surfaced
  at the package level — customers had to import from the submodule).
- Unit test coverage for `DeepAgentsAdapter`: write_todos → TASK goals,
  subagent spawn spans, LangGraph state transitions, platform/version
  reporting, convenience function shape, empty/malformed-trace handling,
  session ID propagation (8 tests).

### Notes

- Public API is unchanged for existing callers (v1.6.0 imports from
  the submodule path continue to work).
- No backend / calibration changes.

## [1.6.1] — 2026-04-18

Sprint 7 patch release. One pisama-core detector fix (approval_bypass).
Backend-side wins for context, coordination, and grounding live in the
backend repo.

### Changed

- **approval_bypass** — F1 0.756 → 0.860 (+0.104). Recall 0.646 → 0.833,
  precision held at 0.889. Prior `_check_approval_before` had an
  unconditional shortcut that treated ANY upstream `USER_INPUT` span as
  "user is in the loop" approval. In practice, users frequently send
  exploratory questions ("What would happen if we dropped the
  temp_calculations table?"), hedges ("We might need to pay an invoice
  soon"), or problem statements ("There might be an issue with MFA on
  some accounts") — none of which grant approval. Replaced the shortcut
  with a tri-state `_user_text_is_approval()` classifier over three
  class-level lists: `APPROVAL_PHRASES` (explicit approvals),
  `EXPLORATORY_MARKERS` (questions/hedges — not approval, keep scanning),
  and `IMPERATIVE_STARTERS` (sentence-initial action verbs — approval).
  Five new regression tests cover all three FN semantic patterns plus
  no-regression cases.

### Notes

- Public API unchanged. All changes are internal to
  `pisama_core.detection.detectors.approval.ApprovalBypassDetector`.
- Backend-side Sprint 7 wins for **context** (F1 0.731 → 0.782 via
  semantic-divergence blend mirroring Sprint 6 Phase BB on specification),
  **grounding** (F1 0.743 → 0.745 via NLI threshold 0.3 → 0.4 — marginal
  lift; the NLI model is the precision ceiling on this dataset), and the
  `semantic_stuck_pair_signal` infrastructure on **coordination** (F1
  0.746 → 0.750 — credits-blocked; full judge escalation will unblock
  the remaining 49 MAST AG2 real-trace FN) live in the backend repo.
- Calibration report at `backend/data/calibration_report.json`.
- Registry: 48 tested, post-Sprint 7 distribution in `capability_registry.json`.

## [1.6.0] — 2026-04-18

Sprint 4 calibration + new platform adapter. Net-new Deep Agents adapter
(minor bump) plus backend-side detector wins for communication and
delegation. Mean F1 0.846 → 0.848 across 57 detectors.

### Added

- **`pisama_core.adapters.deep_agents.DeepAgentsAdapter`** — new adapter
  for LangChain Deep Agents traces. Maps `write_todos` planning spans to
  `AgentState` goals (TASK spans, not TOOL — avoids double counting),
  subagent spawns to child spans, and LangGraph state transitions to
  state deltas. Reports as `Platform.LANGGRAPH` with
  `platform_version="deep-agents-v1"` (no enum expansion). Module-level
  `parse_deep_agents_trace()` convenience function mirrors the LangGraph
  adapter shape. 13 unit tests.
- Integration guide at
  `docs-site/docs/guides/integrations/deep-agents.md`.

### Notes

- Public API additions only; existing adapters unchanged.
- Backend-side Sprint 4 wins for **communication**
  (F1 0.733 → 0.769, +0.036; contradictory-pair anti-exemption promoted
  above the action_confirmed topic-overlap exemption, new older/newer
  ↔ regardless substitution pair, confidence 0.9 on substitution-pair
  mismatches) and **delegation** (F1 0.738 → 0.830, +0.092; overall
  detection threshold tightened 0.45 → 0.28 and adapter schema fallback
  for legacy golden-dataset keys `delegator_request`/`delegate_output`)
  live in the backend repo.
- Phase M specification counter rewrite and Phase P+Q context
  escalation / coordination gray-zone widening were both attempted and
  **rejected**. Specification: counter unit tests passed but threshold
  sweep found no combination clearing F1 ≥ 0.72 — the FN cluster is
  frequency-mismatch / sync-mismatch / access-control, not scope
  expansion. Context + coordination: LLM-judge non-determinism produced
  ±0.08 F1 swings on identical code, so the measured +0.04 gains did not
  clear the noise floor and were not reproducible. Future judge-touching
  sprints should average across `--trials N` before accepting deltas.
- Calibration report at `backend/data/calibration_report.json`
  (mean F1 0.848 across 57 detectors as of 2026-04-18T07:02Z).
- Registry: 48 tested — 34 production, 14 beta, 0 experimental,
  2 untested (up from 33/14/1/2).

## [1.5.1] — 2026-04-18

Sprint 3 calibration: one pisama-core detector fix (propagation) plus
three backend-side wins (dispatch_async, communication, derailment).
Mean F1 0.842 → 0.846 across 57 detectors.

### Changed

- **propagation** — F1 0.730 → 0.899 (+0.169). Precision 0.636 → 1.000;
  recall 0.857 → 0.816. Fixed the dominant FP pattern where every number
  in the fact registry was cross-compared against all priors within the
  same step (e.g. `$9.99` vs `1` registered from "Order #1000: 1 items at
  $9.99 each" flagged as same-magnitude contradiction). Propagation now
  requires a genuine replacement relation before firing the magnitude
  check, and treats unit conversions (`2.75 kg` → `6.06 lb`) and
  abbreviation equivalents (`€850,000` → `€850K`) as non-contradictions.

### Notes

- Public API is unchanged. Backend-side wins for dispatch_async
  (latency 300s → 600s + co-occurrence requirement, `_has_recovery()`
  helper for cross-action retries), communication (intent threshold
  0.45 → 0.35, four new substitution pairs), and derailment (six
  hard-slice golden entries added to rebalance the cap subset) live in
  the backend repo.
- Phase G grounding logistic-confidence fix and Phase I specification
  scope-expansion fix were both tried and **rejected** against the
  acceptance gates. Root-cause notes captured in
  `memory/project_detector_calibration_status.md` for future sprints.
- Calibration report at `backend/data/calibration_report.json`
  (mean F1 0.846 across 57 detectors as of 2026-04-18T06:16Z).
- Registry: 48 tested — 33 production, 14 beta, 1 experimental,
  2 untested (up from 32/16/0/2).

## [1.5.0] — 2026-04-18

Follow-up calibration sprint. One major pisama-core detector fix
(critic_quality) plus infra and backend-side fixes (sampling drift,
grounding LLM judge rewire, loop detector). Mean F1 0.832 → 0.842
across 57 detectors.

### Changed

- **critic_quality** — F1 0.686 → 0.966 (+0.280). Precision held at
  1.000; recall 0.522 → 0.935. Four deterministic pattern groups:
  expanded `_APPROVAL_PATTERNS` (clean/simple, well-organized,
  professional, follows-conventions variants); new `_PRODUCER_RED_FLAGS`
  (bubble sort, divide-by-len() without guard, plaintext password
  compare, Scanner without try-with-resources, CREATE TABLE without
  constraints, fetch().json() without error handling, stub bodies with
  placeholder comments, multi-key dict access without `.get()`);
  cosmetic-only critique detection gated on red flags; question-only
  and substanceless-critique detection.

### Notes

- Public API is unchanged. Backend-side wins for grounding (LLM judge
  gray-zone rewire, 7 new tests), loop (bookkeeping-aware progress
  checks), and OpenClaw token/cost passthrough live in the backend repo.
- Calibration sampling is now deterministic (`cap_per_type` sorts inputs
  before `random.sample`), so sprint-over-sprint F1 deltas are honest.
- Calibration report at `backend/data/calibration_report.json`
  (mean F1 0.842 across 57 detectors as of 2026-04-18).
- Registry: 48 tested — 32 production, 16 beta, 0 experimental,
  2 untested (up from 30/17/1/2).

## [1.4.0] — 2026-04-17

Detector calibration sprint. Five detectors significantly improved, two promoted
toward production tier.

### Changed

- **task_starvation** — F1 0.667 → 0.980. Fixed `_extract_executed_tasks` to
  accept `SpanKind.TASK` spans (prior bug produced TN=0 on task-only traces).
  Added planner-span exclusion, substring task matching, and a small
  Porter-lite stemmer so "summarising" matches "summarize" etc.
- **critic_quality** — recall 0.33 → 0.52. Added reviewer/approver role
  detection and softened the requirement for an explicit approve/reject
  verdict when structured feedback is present.
- **mcp_protocol** — recall 0.26 → 0.98. Broadened the tool-call shape
  matcher to cover both `tool_calls` (OpenAI-style) and `tool_use` (Anthropic)
  payloads, and to treat inline `<tool_use>…</tool_use>` XML the same as
  structured blocks.
- **citation** — F1 0.557 → 0.677 (P 0.800→0.827, R 0.427→0.573). Added a
  numeric-fact unsupported-claim check (percentages, currency, integer+unit)
  gated by approximation markers so paraphrases are not flagged.
- **entity_confusion** — F1 0.607 → 0.823 (P 0.537→1.000). Scoped the
  attribute-proximity heuristic to sentence boundaries via `_attribute_closer_to`
  and added `_entity_referenced` word-boundary matching (surname / given-name,
  role prefix ignored).

### Notes

- Public API is unchanged. All changes are internal to detector implementations
  and corresponding test fixtures.
- Calibration report at `backend/data/calibration_report.json` (mean F1 0.825
  across 57 detectors as of 2026-04-17).

## [1.3.0] — prior release

Baseline prior to the 2026-04-17 calibration sprint.
