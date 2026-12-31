"""Loop detector for identifying infinite loops and stuck patterns."""

import json
import re
from collections import Counter
from typing import Any

from pisama_core.detection.base import BaseDetector
from pisama_core.detection.result import DetectionResult, FixType
from pisama_core.traces.enums import Platform, SpanKind
from pisama_core.traces.models import Span, Trace

# A tool result that carries nothing new: an error, or an empty result. Not a blank
# one, since commands like "mv" print nothing when they work.
_EMPTY_RESULT = re.compile(
    r"^\s*(?:\[\s*\]|\{\s*\}|null|none|error\b|failed\b|not found\b"
    r"|no (?:\w+ ){0,2}(?:results?|matches|match|data|records?|entries)\b)",
    re.IGNORECASE,
)


# Asking again while a job is still running is waiting, not a loop.
_STILL_WAITING = re.compile(
    r"\b(?:running|pending|queued|waiting|in[ _]progress|not ready|starting)\b", re.IGNORECASE
)
# These words are also used for other things ("the building has 5 floors"), so they
# count only as the first word of the answer, after "still" or as the value of a status field.
_WAITING_STATUS = re.compile(
    r"(?:^\s*|\bstill\s+|\b(?:status|state|phase)[\"']?\s*[:=]\s*[\"']?)"
    r"(?:processing|building|deploying|loading|scheduled|initiali[sz]ing|provisioning|preparing"
    r"|uploading|downloading|exporting|importing|indexing|training|syncing|creating|updating)\b",
    re.IGNORECASE,
)
# "step 3 of 9" in an answer tells how far a job is. "attempt 3 of 9" does not.
_STAGE = re.compile(r"\b(?:step|stage|phase|part)\s*\d+\s*(?:/|of)\s*\d+", re.IGNORECASE)

# Fields that only number or time a step. "attempt 3" of a call is still that call.
_COUNTER_FIELD = re.compile(
    r"(?:^|_)(?:attempts?|retry|retries|iterations?|turn|superstep|poll|seq|sequence|timestamp"
    r"|duration|latency|elapsed|(?:retry|attempt|iteration|turn|step|poll|loop)_(?:count|index|number)"
    r"|(?:time|duration|latency|elapsed)_(?:ms|s|seconds))$",
    re.IGNORECASE,
)
_COUNTER_TEXT = re.compile(
    r"\b(attempt|retry|iteration|turn|step|try|poll|round|loop|pass)(\s*(?:#|no\.?|:)?\s*)\d+"
    r"(?:\s*(?:/|of)\s*\d+)?",
    re.IGNORECASE,
)


def _without_counters(value: Any) -> Any:
    """Drop step numbers and times, so a numbered retry equals the first try."""
    if isinstance(value, dict):
        return {k: _without_counters(v) for k, v in value.items() if not _COUNTER_FIELD.search(k)}
    if isinstance(value, list):
        return [_without_counters(v) for v in value]
    if isinstance(value, str):
        return " ".join(_COUNTER_TEXT.sub(r"\1", value).split()).lower()
    return value


def _is_blank(value: Any) -> bool:
    """True if there is nothing to compare in a recorded input or output."""
    if isinstance(value, dict):
        return all(_is_blank(v) for v in value.values())
    return value is None or value == "" or value == []


def _tool_input(span: Span) -> Any:
    call_input = span.attributes.get("gen_ai.tool.call.arguments") or span.input_data
    return None if _is_blank(call_input) else call_input


def _output_text(span: Span) -> str:
    output = span.output_data or {}
    text = next((output[k] for k in ("content", "output", "result") if k in output), None)
    return text if isinstance(text, str) else ""


def _answer_key(span: Span) -> str:
    """The answer of a call without counters, but with how far a job got."""
    answer = json.dumps(_without_counters(span.output_data), sort_keys=True, default=str)
    return " ".join([answer, *_STAGE.findall(_output_text(span))])


def _waits(span: Span) -> bool:
    """True if the answer says that something is still under way."""
    answer = json.dumps(span.output_data, default=str)
    if len(answer) >= 200:
        return False
    return bool(_STILL_WAITING.search(answer) or _WAITING_STATUS.search(_output_text(span)))


def _failed(span: Span) -> bool:
    output = span.output_data or {}
    text = next((output[k] for k in ("content", "output", "result") if k in output), None)
    return span.status.is_failure or (isinstance(text, str) and bool(_EMPTY_RESULT.match(text)))


def _call_key(span: Span) -> tuple[str, str]:
    """Identify a tool call by its name and input.

    Reading eight different files is work; reading the same file eight times is
    a loop. Calls that fail or return nothing share one key per tool whatever
    their input, so a retry storm with reworded queries still counts. Spans that
    recorded no input are compared by their output, and by name if both are missing.
    """
    if _failed(span):
        return span.name, "<nothing returned>"
    call_input = _tool_input(span)
    if call_input is None:
        call_input = None if _is_blank(span.output_data) else span.output_data
    if call_input is None:
        return span.name, ""
    return span.name, json.dumps(_without_counters(call_input), sort_keys=True, default=str)


def _progress_key(span: Span) -> tuple[str, str]:
    """Like ``_call_key``, but the same call with a new answer is a new step.

    Asking for a price or a build status again and getting news is not a loop, and
    neither is waiting for a job that still runs.
    """
    name, key = _call_key(span)
    if _failed(span) or _is_blank(span.output_data):
        return name, key
    if _waits(span):
        return name, f"waiting {span.span_id}"
    return name, f"{key} {_answer_key(span)}"


def _step_key(span: Span) -> tuple[str, str] | None:
    """Identify a step by what went in and what came out. None if nothing was recorded.

    The same call with the same answer made no progress. A status check whose
    answer changes did, so it gets a new key.
    """
    if span.kind == SpanKind.TOOL:
        call_input = _tool_input(span)
        if call_input is None or _is_blank(span.output_data):
            return None
        if _waits(span):
            return None
        parts = [_without_counters(call_input), _answer_key(span)]
    else:
        text = _output_text(span)
        if len(text) < 20:
            return None
        parts = [_without_counters(text)]
    return span.name, json.dumps(parts, sort_keys=True, default=str)


def _words(span: Span) -> frozenset[str]:
    """Words of a message. Empty if it was cut off, since the difference may be in the rest."""
    text = _output_text(span).rstrip()
    if text.endswith(("...", "\u2026")):
        return frozenset()
    return frozenset(re.findall(r"\w+", text.lower()))


def _says_the_same(a: frozenset[str], b: frozenset[str]) -> bool:
    """True if two messages use the same words, give or take a few that only one of them has.

    One message per customer or file follows a template, so it differs from the
    last one by a word or number on both sides. That is work, not a repeat.
    """
    if len(a) < 5 or len(b) < 5 or len(a & b) < 0.9 * len(a | b):
        return False
    return not (a - b) or not (b - a)


def _restated(messages: list[Span]) -> list[Span]:
    """Longest chain of messages in which one agent keeps saying the same thing.

    At most one other message may come between two of them, as in an exchange
    between two agents.
    """
    words = [_words(m) for m in messages]
    chains: list[list[int]] = []
    for i, message in enumerate(messages):
        chain = [i]
        for j in range(max(0, i - 2), i):
            same_agent = messages[j].name == message.name
            if same_agent and len(chains[j]) >= len(chain) and _says_the_same(words[j], words[i]):
                chain = [*chains[j], i]
        chains.append(chain)
    longest = max(chains, key=len, default=[])
    return [messages[i] for i in longest]


def _repeats(sequence: list[Any], max_length: int) -> tuple[int, int, int]:
    """Longest back-to-back repeat of a block: (times, block length, start)."""
    best = (1, 1, 0)
    for length in range(1, max_length + 1):
        run = 0
        for i in range(length, len(sequence)):
            same = sequence[i] is not None and sequence[i] == sequence[i - length]
            run = run + 1 if same else 0
            # The last round may be cut off by the end of the run.
            times = 1 + (run + (length > 1)) // length
            if times > best[0]:
                best = (times, length, i - run - length + 1)
    return best


class LoopDetector(BaseDetector):
    """Detects infinite loops, retry storms, and stuck patterns.

    This detector identifies:
    - Consecutive repetition of the same call (same tool, same input)
    - Cyclic patterns (A -> B -> A -> B)
    - Search spirals (expanding repeated searches)
    - Retry storms (repeated failures)
    """

    name = "loop"
    description = "Detects infinite loops, retry storms, and stuck patterns"
    version = "1.2.0"
    platforms = []  # All platforms
    severity_range = (20, 100)
    realtime_capable = True

    # Configuration (defaults for interactive sessions)
    min_consecutive_for_warning = 3
    min_consecutive_for_critical = 5
    min_cycle_repetitions = 3
    max_cycle_length = 5

    # OpenClaw-specific thresholds (24/7 autonomous agents)
    PLATFORM_OVERRIDES = {
        Platform.OPENCLAW: {
            "min_consecutive_for_warning": 8,
            "min_consecutive_for_critical": 15,
            "max_cycle_length": 8,
        },
        Platform.DIFY: {
            "min_consecutive_for_warning": 6,
            "min_consecutive_for_critical": 10,
            "max_cycle_length": 6,
        },
    }

    def _get_threshold(self, trace: Trace, key: str) -> int:
        """Get platform-aware threshold value."""
        if hasattr(trace, "platform") and trace.platform in self.PLATFORM_OVERRIDES:
            overrides = self.PLATFORM_OVERRIDES[trace.platform]
            if key in overrides:
                return overrides[key]
        return getattr(self, key)

    async def detect(self, trace: Trace) -> DetectionResult:
        """Detect loop patterns in a trace."""
        tool_spans = trace.get_spans_by_kind(SpanKind.TOOL)

        warn_threshold = self._get_threshold(trace, "min_consecutive_for_warning")
        crit_threshold = self._get_threshold(trace, "min_consecutive_for_critical")

        stuck = self._check_no_progress(trace, tool_spans, warn_threshold)

        if len(tool_spans) < warn_threshold:
            return stuck or DetectionResult.no_issue(self.name)

        # Sort by time
        sorted_spans = sorted(tool_spans, key=lambda s: s.start_time)
        tool_sequence = [_progress_key(s) for s in sorted_spans]

        issues: list[str] = []
        severity = 0
        evidence_data: dict[str, Any] = {}

        # Check consecutive repetitions
        consecutive = self._check_consecutive(tool_sequence)
        # Looking in three places that turn out empty is a search, so calls that
        # differ need the higher count.
        run = sorted_spans[consecutive["start"] : consecutive["start"] + consecutive["count"]]
        same_call = (
            len(
                {
                    json.dumps(_without_counters(_tool_input(s)), sort_keys=True, default=str)
                    for s in run
                }
            )
            == 1
        )
        if consecutive["count"] >= (warn_threshold if same_call else crit_threshold):
            if consecutive["count"] >= crit_threshold:
                severity += 50
            else:
                severity += 25
            issues.append(
                f"Tool '{consecutive['tool']}' repeated {consecutive['count']}x consecutively"
            )
            evidence_data["consecutive"] = consecutive

        # Check for cyclic patterns
        cycle = self._detect_cycle(tool_sequence)
        if cycle:
            severity += 30
            issues.append(f"Loop pattern: {' -> '.join(cycle['pattern'])} ({cycle['count']}x)")
            evidence_data["cycle"] = cycle

        # Check tool diversity
        diversity = self._check_diversity(tool_sequence)
        if diversity["ratio"] < 0.2 and len(tool_sequence) >= 5:
            severity += 20
            issues.append(f"Low tool diversity ({diversity['ratio']:.0%})")
            evidence_data["diversity"] = diversity

        if not issues:
            return stuck or DetectionResult.no_issue(self.name)

        # Cap severity
        severity = min(100, max(severity, stuck.severity if stuck else 0))

        result = DetectionResult.issue_found(
            detector_name=self.name,
            severity=severity,
            summary=issues[0],
            fix_type=FixType.BREAK_LOOP,
            fix_instruction="Stop the current loop. Try a different approach or ask the user for guidance.",
        )

        # Add evidence
        for issue in issues:
            result.add_evidence(
                description=issue,
                span_ids=[s.span_id for s in sorted_spans[-10:]],
                data=evidence_data,
            )

        return result

    def _check_no_progress(
        self, trace: Trace, tool_spans: list[Span], threshold: int
    ) -> DetectionResult | None:
        """Find steps that repeat with the same input and the same outcome.

        Tool calls may repeat as a block of up to ``max_cycle_length`` calls.
        Messages count when one agent keeps restating itself.
        """
        ordered = sorted(tool_spans, key=lambda s: s.start_time)
        times, length, start = _repeats([_step_key(s) for s in ordered], self.max_cycle_length)
        found = ordered[start : start + times * length]
        what = "Call"
        if times < threshold:
            message_kinds = (SpanKind.LLM, SpanKind.AGENT, SpanKind.AGENT_TURN, SpanKind.MESSAGE)
            messages = [s for s in trace.spans if s.kind in message_kinds]
            found = _restated(sorted(messages, key=lambda s: s.start_time))
            times, length, what = len(found), 1, "Message"
        if times < threshold:
            return None

        names = " and ".join(dict.fromkeys(f"'{s.name}'" for s in found[:length]))
        after = "with the same result" if what == "Call" else "with almost the same words"
        summary = f"{what} {names} repeated {times}x {after}"
        result = DetectionResult.issue_found(
            detector_name=self.name,
            severity=min(80, 45 + 5 * (times - threshold)),
            summary=summary,
            fix_type=FixType.BREAK_LOOP,
            fix_instruction="Stop the current loop. Try a different approach or ask the user for guidance.",
        )
        result.add_evidence(
            description=summary,
            span_ids=[s.span_id for s in found],
            data={"repeats": times, "steps_per_round": length},
        )
        return result

    async def detect_realtime(self, span: Span, context: dict) -> DetectionResult:
        """Real-time loop detection for hooks."""
        recent_spans = context.get("recent_spans", [])
        recent_tools = [_call_key(s) for s in recent_spans if s.kind == SpanKind.TOOL]

        # Add current span
        if span.kind == SpanKind.TOOL:
            recent_tools.insert(0, _call_key(span))

        if len(recent_tools) < self.min_consecutive_for_warning:
            return DetectionResult.no_issue(self.name)

        # Quick consecutive check
        consecutive = self._check_consecutive(recent_tools)

        if consecutive["count"] >= self.min_consecutive_for_critical:
            return DetectionResult.issue_found(
                detector_name=self.name,
                severity=60 + (consecutive["count"] - self.min_consecutive_for_critical) * 5,
                summary=f"Tool '{consecutive['tool']}' repeated {consecutive['count']}x consecutively",
                fix_type=FixType.BREAK_LOOP,
                fix_instruction="Stop repeating this tool. Try a different approach.",
            )
        elif consecutive["count"] >= self.min_consecutive_for_warning:
            return DetectionResult.issue_found(
                detector_name=self.name,
                severity=30,
                summary=f"Tool '{consecutive['tool']}' repeated {consecutive['count']}x",
                fix_type=FixType.SWITCH_STRATEGY,
                fix_instruction="Consider trying a different approach.",
            )

        return DetectionResult.no_issue(self.name)

    def _check_consecutive(self, sequence: list[tuple[str, str]]) -> dict[str, Any]:
        """Check for consecutive repetitions."""
        if not sequence:
            return {"count": 0, "tool": None, "start": 0}

        max_count = 1
        max_tool = sequence[0]
        current_count = 1
        start = 0

        for i in range(1, len(sequence)):
            if sequence[i] == sequence[i - 1]:
                current_count += 1
                if current_count > max_count:
                    max_count = current_count
                    max_tool = sequence[i]
                    start = i - current_count + 1
            else:
                current_count = 1

        return {"count": max_count, "tool": max_tool[0], "start": start}

    def _detect_cycle(self, sequence: list[tuple[str, str]]) -> dict[str, Any] | None:
        """Detect cyclic patterns (A -> B -> A -> B)."""
        if len(sequence) < 4:
            return None

        for length in range(2, min(self.max_cycle_length + 1, len(sequence) // 2 + 1)):
            pattern = tuple(sequence[:length])
            matches = 0
            i = 0

            while i + length <= len(sequence):
                if tuple(sequence[i : i + length]) == pattern:
                    matches += 1
                    i += length
                else:
                    break

            if matches >= self.min_cycle_repetitions:
                return {
                    "pattern": [name for name, _ in pattern],
                    "count": matches,
                    "length": length,
                }

        return None

    def _check_diversity(self, sequence: list[tuple[str, str]]) -> dict[str, Any]:
        """Check how many of the tool calls are distinct."""
        if not sequence:
            return {"ratio": 1.0, "unique": 0, "total": 0}

        counts = Counter(sequence)
        unique = len(counts)
        total = len(sequence)

        return {
            "ratio": unique / total if total > 0 else 1.0,
            "unique": unique,
            "total": total,
            "most_common": [(name, n) for (name, _), n in counts.most_common(3)],
        }
