"""Release gate: a run in which nothing went wrong must not be flagged.

``fixtures/healthy_runs`` holds small runs that did what the user asked, as
stored traces. If one of them gets a finding, fix the detector or make it opt-in
(``OPT_IN_DETECTORS``). Do not loosen this test: publishing depends on it.

The second half checks the other direction, that real failures are still found.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from pisama_core import DetectionOrchestrator, SpanKind, SpanStatus, Trace
from pisama_core.detection.detectors import OPT_IN_DETECTORS
from pisama_core.detection.detectors.corruption import CorruptionDetector
from pisama_core.detection.detectors.derailment import DerailmentDetector
from pisama_core.detection.detectors.loop import LoopDetector
from pisama_core.detection.detectors.overflow import OverflowDetector
from pisama_core.detection.registry import DetectorRegistry, registry
from pisama_core.detection.result import DetectionResult
from pisama_core.traces.enums import Platform

HEALTHY_RUNS = sorted((Path(__file__).parent / "fixtures" / "healthy_runs").glob("*.json"))


def _findings(trace: Trace) -> dict[str, str]:
    result = asyncio.run(DetectionOrchestrator().analyze(trace))
    return {r.detector_name: r.summary for r in result.get_issues()}


def _calls(*calls: tuple[str, dict[str, Any], str], status: SpanStatus = SpanStatus.OK) -> Trace:
    trace = Trace()
    for name, arguments, output in calls:
        span = trace.create_span(name=name, kind=SpanKind.TOOL)
        span.input_data = arguments
        span.output_data = {"content": output}
        span.status = status
    return trace


def _llm_calls(model: str, *input_tokens: int) -> Trace:
    trace = Trace()
    for tokens in input_tokens:
        span = trace.create_span(name="chat", kind=SpanKind.LLM)
        span.attributes = {
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": tokens,
            "gen_ai.usage.output_tokens": 200,
        }
    return trace


def _detect(detector: Any, trace: Trace) -> DetectionResult:
    return asyncio.run(detector.detect(trace))


# --- Healthy runs stay quiet ------------------------------------------------


def test_healthy_runs_are_present() -> None:
    assert len(HEALTHY_RUNS) >= 6


@pytest.mark.parametrize("path", HEALTHY_RUNS, ids=lambda p: p.stem)
def test_healthy_run_is_not_flagged(path: Path) -> None:
    assert _findings(Trace.from_dict(json.loads(path.read_text()))) == {}


def test_same_tool_on_different_inputs_is_not_a_loop() -> None:
    trace = _calls(*[("get_candidate", {"id": i}, f"Candidate {i}") for i in range(8)])
    assert _findings(trace) == {}


def test_repeated_edit_and_test_cycle_on_different_files_is_not_a_loop() -> None:
    calls = []
    for i in range(4):
        calls.append(("edit_file", {"path": f"module_{i}.py"}, "updated"))
        calls.append(("run_tests", {"path": f"test_module_{i}.py"}, "3 passed"))
    assert not _detect(LoopDetector(), _calls(*calls)).detected


def test_history_is_not_counted_again_for_every_call() -> None:
    # No call is larger than 14k tokens, though together they add up to 140k.
    trace = _llm_calls("gpt-4o", *range(1_000, 15_000, 1_000), 14_000, 14_000, 7_000)
    assert _findings(trace) == {}


def test_summed_usage_on_the_agent_span_is_not_a_call() -> None:
    trace = _llm_calls("gpt-4o", 9_000, 10_000)
    agent = trace.create_span(name="invoke_agent", kind=SpanKind.AGENT)
    agent.attributes = {"gen_ai.usage.total_tokens": 126_000}
    assert not _detect(OverflowDetector(), trace).detected


@pytest.mark.parametrize(
    ("model", "tokens"),
    [
        ("some-new-model", 126_000),  # window not known
        ("gpt-4.1", 126_000),  # not gpt-4
        ("claude-sonnet-4-5", 400_000),  # call succeeded, so the window is larger
    ],
)
def test_overflow_needs_a_known_window(model: str, tokens: int) -> None:
    assert not _detect(OverflowDetector(), _llm_calls(model, tokens)).detected


@pytest.mark.parametrize(
    ("kind", "attributes", "task", "reply"),
    [
        (
            SpanKind.LLM,
            {"system_prompt": "You are a friendly support agent for an online shoe shop."},
            "Where is my order 1182?",
            "Your order 1182 left our warehouse on Tuesday and should arrive on Friday.",
        ),
        (
            SpanKind.LLM,
            {"system_prompt": "You are a senior Python engineer. Fix bugs and run the tests."},
            "Fix the off-by-one in pages()",
            "I changed range(1, n) to range(1, n + 1) in pages(). All 12 tests pass.",
        ),
        (
            SpanKind.TASK,
            {},
            "Add a dark mode toggle to the settings page and write a test for it",
            "Done. I added a dark mode toggle to the settings page, and the new test passes.",
        ),
        (
            SpanKind.TASK,
            {},
            "Find the cheapest flight from Helsinki to London on May 3",
            "The cheapest is Finnair AY1331 at 89 euros, leaving 07:50.",
        ),
    ],
    ids=["support-reply", "bug-fix", "finished-task", "short-answer"],
)
def test_good_reply_is_not_flagged(
    kind: SpanKind, attributes: dict[str, Any], task: str, reply: str
) -> None:
    trace = Trace()
    span = trace.create_span(name="agent", kind=kind)
    span.input_data = {"task": task, "messages": [{"role": "user", "content": task}]}
    span.output_data = {"content": reply}
    span.attributes = attributes
    assert _findings(trace) == {}


# --- Real failures are still found --------------------------------------------


def test_repeating_the_same_call_is_a_loop() -> None:
    call = ("search", {"query": "refund policy for order 1182"}, "Refunds take 5 days.")
    assert "loop" in _findings(_calls(*[call] * 12))


def test_alternating_between_the_same_two_calls_is_a_loop() -> None:
    pair = [("read", {"path": "a.py"}, "x = 1"), ("lint", {"path": "a.py"}, "1 warning")]
    result = _detect(LoopDetector(), _calls(*pair * 5))
    assert result.detected
    assert result.evidence[0].data["cycle"]["pattern"] == ["read", "lint"]


def test_reworded_searches_that_find_nothing_are_a_loop() -> None:
    trace = _calls(*[("search", {"query": f"refund {i}"}, "No results found.") for i in range(6)])
    assert "loop" in _findings(trace)


def test_retry_storm_with_changing_input_is_a_loop() -> None:
    trace = _calls(
        *[("fetch", {"attempt": i}, f"HTTP 503 ({i})") for i in range(6)], status=SpanStatus.ERROR
    )
    assert _detect(LoopDetector(), trace).detected


def test_realtime_loop_uses_the_same_rule() -> None:
    same = _calls(*[("read", {"path": "a.py"}, "x = 1")] * 6).spans
    different = _calls(*[("read", {"path": f"{i}.py"}, "x = 1") for i in range(6)]).spans
    detector = LoopDetector()
    assert asyncio.run(detector.detect_realtime(same[0], {"recent_spans": same[1:]})).detected
    assert not asyncio.run(
        detector.detect_realtime(different[0], {"recent_spans": different[1:]})
    ).detected


@pytest.mark.parametrize(
    ("model", "tokens"),
    [("gpt-4o-2024-08-06", 121_000), ("claude-haiku-4-5-20251001", 190_000)],
)
def test_nearly_full_window_is_an_overflow(model: str, tokens: int) -> None:
    assert "overflow" in _findings(_llm_calls(model, 20_000, 60_000, tokens))


def test_structured_state_corruption_is_still_found() -> None:
    trace = Trace()
    span = trace.create_span(name="update", kind=SpanKind.TOOL)
    span.attributes = {
        "prev_state": {"balance": 100, "email": "a@example.com"},
        "current_state": {"balance": -100, "email": None},
    }
    assert _detect(CorruptionDetector(), trace).detected


# --- Opt-in detectors ---------------------------------------------------------


def _off_topic_run() -> Trace:
    trace = Trace()
    span = trace.create_span(name="agent", kind=SpanKind.AGENT)
    span.input_data = {"task": "Generate a monthly sales report for Q4 including revenue by region"}
    span.output_data = {"content": "Team building ideas: bowling, escape rooms, cooking classes."}
    return trace


def test_opt_in_detectors_are_registered_but_not_run_by_default() -> None:
    default = {d.name for d in registry.get_for_platform(Platform.GENERIC)}
    assert OPT_IN_DETECTORS <= {d.name for d in registry.get_all()}
    assert not OPT_IN_DETECTORS & default
    status = DetectionOrchestrator().get_detector_status()
    assert {d["name"] for d in status["detectors"] if not d["enabled"]} == OPT_IN_DETECTORS


def test_opt_in_detector_runs_when_a_caller_picks_it() -> None:
    # This is how the pisama package runs ``--detectors derailment``.
    detector = registry.get("derailment")
    assert detector is not None
    picked = DetectorRegistry()
    picked.register(detector)
    result = asyncio.run(DetectionOrchestrator(registry=picked).analyze(_off_topic_run()))
    assert result.total_detectors_run == 1
    assert result.has_issues


def test_enable_turns_an_opt_in_detector_on() -> None:
    own = DetectorRegistry()
    own.register(DerailmentDetector(), opt_in=True)
    assert own.get_enabled() == []
    assert own.enable("derailment")
    assert own.is_enabled("derailment")
    assert own.disable("derailment")
    assert not own.is_enabled("derailment")


def test_related_topics_rule_can_be_turned_on() -> None:
    trace = Trace.from_dict(json.loads((HEALTHY_RUNS[0].parent / "capital.json").read_text()))
    detector = CorruptionDetector()
    assert not _detect(detector, trace).detected
    detector.check_related_topics = True
    assert _detect(detector, trace).detected


# --- Loops and overflows that identical-input matching misses ---------------


def _messages(*turns: tuple[str, str]) -> Trace:
    trace = Trace()
    for name, text in turns:
        trace.create_span(name=name, kind=SpanKind.AGENT).output_data = {"content": text}
    return trace


def test_numbered_retry_with_the_same_error_is_a_loop() -> None:
    trace = _calls(
        *[
            ("validate", {"order": "A-1", "attempt": i}, "Validation rejected: bad card")
            for i in range(4)
        ]
    )
    result = _detect(LoopDetector(), trace)
    assert result.detected and result.severity >= 40


def test_loop_after_a_normal_start_is_found() -> None:
    start = [("plan", {}, "three steps"), ("read", {"path": "a.py"}, "code")]
    stuck = [("ask_b", {"q": "status"}, "ask a"), ("ask_a", {"q": "status"}, "ask b")] * 3
    result = _detect(LoopDetector(), _calls(*start, *stuck))
    assert result.detected and result.severity >= 40


def test_agent_restating_itself_is_a_loop() -> None:
    question = "Could you tell me which region the report should cover, please?"
    turns = [("analyst", question), ("manager", "Use the one we agreed on last week.")] * 3
    result = _detect(LoopDetector(), _messages(*turns))
    assert result.detected and result.severity >= 40


@pytest.mark.parametrize("model", ["some-new-model", "gpt-4o"])
def test_call_refused_as_too_long_is_an_overflow(model: str) -> None:
    trace = _llm_calls(model, 1_000)
    span = trace.create_span(name="chat", kind=SpanKind.LLM)
    span.status = SpanStatus.ERROR
    span.error_message = "This model's maximum context length is 128000 tokens."
    assert _detect(OverflowDetector(), trace).severity >= 40


def test_original_gpt_4_has_a_small_window() -> None:
    assert _detect(OverflowDetector(), _llm_calls("gpt-4-0613", 7_300)).severity >= 40
    assert not _detect(OverflowDetector(), _llm_calls("gpt-4-0125-preview", 7_300)).detected


def test_status_check_with_a_changing_answer_is_not_stuck() -> None:
    trace = _calls(*[("job_status", {"id": 7}, f"{done}% done") for done in (10, 40, 80)])
    assert _findings(trace) == {}


def test_waiting_for_a_job_is_not_stuck() -> None:
    trace = _calls(*[("job_status", {"id": 7}, "still running")] * 4)
    assert _detect(LoopDetector(), trace).severity < 40


def test_one_templated_message_per_customer_is_not_a_loop() -> None:
    text = (
        "Sent the renewal reminder to customer {} with the current price list and contact details"
    )
    trace = _messages(*[("mailer", text.format(name)) for name in ("Ada", "Ben", "Cleo", "Dan")])
    assert _findings(trace) == {}


def test_messages_cut_off_when_stored_are_not_compared() -> None:
    prompt = (
        "You are the engineer. Here is the plan, the open file and the task you must do next..."
    )
    assert _findings(_messages(*[("engineer", prompt)] * 4)) == {}


def test_batches_without_recorded_input_are_not_a_loop() -> None:
    trace = _calls(*[("load_batch", {}, f"rows {i}000 to {i}999 loaded") for i in range(8)])
    assert _findings(trace) == {}


def test_answer_about_context_limits_is_not_an_overflow() -> None:
    trace = _llm_calls("gpt-4o", 1_000)
    trace.spans[0].output_data = {"content": "The error means: maximum context length exceeded."}
    assert _findings(trace) == {}
