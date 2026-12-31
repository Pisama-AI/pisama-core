"""No recorder may break the program that it records, whatever fails in Pisama.

Every function of Pisama that a recorder calls fails here once. A new recorder needs an
entry in ``RECORDERS``.
"""

import importlib
import inspect
import pkgutil
import sys
from pathlib import Path

import pytest

import pisama_core
from pisama_core.adapters import PisamaTracingProcessor

from .test_openai_agents_processor import _FakeExportable, _span, _trace

HERE = str(Path(pisama_core.__file__).parent)


def _openai_agents(on_trace=lambda _trace: None) -> None:
    """Calls the processor as the OpenAI Agents SDK does, also with what can't be read."""
    processor = PisamaTracingProcessor(on_trace=on_trace)
    odd = {"type": 7, "input": object(), "output": [None], "usage": "none"}
    model = {"type": "generation", "model": "m", "input": [{"role": "user", "content": "go"}]}
    spans = [
        _span("a", "t"),
        _span("b", "t", {"type": "function", "name": "look", "input": "{", "output": "x"}),
        _span("c", "t", {**model, "output": [], "usage": {"input_tokens": 1}}),
        _span("d", "t", odd),
        _FakeExportable({"trace_id": "t", "span_data": None, "started_at": "never", "error": 3}),
        _FakeExportable(["not", "a", "dict"]),
        _FakeExportable({}, raises=True),
        None,
    ]
    processor.on_trace_start(_trace("t"))
    for span in spans:
        processor.on_span_start(span)
        processor.on_span_end(span)
    for trace in (_trace("t"), _FakeExportable({"id": ["t"]}), _FakeExportable(7), None):
        processor.on_trace_end(trace)
    processor.force_flush()
    processor.shutdown()


RECORDERS = {"pisama_core.adapters.openai_agents.PisamaTracingProcessor": _openai_agents}


def test_every_recorder_is_tested():
    found = set()
    for module in pkgutil.walk_packages(pisama_core.__path__, "pisama_core."):
        if module.name.endswith("__main__"):
            continue
        for name, thing in vars(importlib.import_module(module.name)).items():
            if inspect.isclass(thing) and thing.__module__ == module.name:
                if any(method.startswith("on_") for method in dir(thing)):
                    found.add(f"{module.name}.{name}")
    assert found == set(RECORDERS), "Add a new recorder to RECORDERS, with calls that use it"


def _functions_in(program) -> set:
    """The functions of Pisama that others of Pisama call while ``program`` runs."""
    seen = set()

    def trace(frame, _event, _arg):
        caller = frame.f_back
        if _ours(frame) and caller and _ours(caller):
            seen.add(frame.f_code)

    _traced(trace, program)
    return seen


def _ours(frame) -> bool:
    return frame.f_code.co_filename.startswith(HERE)


def _traced(trace, program) -> None:
    before = sys.gettrace()
    sys.settrace(trace)
    try:
        program()
    finally:
        sys.settrace(before)


@pytest.mark.parametrize("program", RECORDERS.values())
def test_a_fault_anywhere_in_pisama_changes_nothing(program):
    functions = _functions_in(program)
    assert len(functions) > 5
    for broken in functions:
        hits = []

        def trace(frame, _event, _arg, broken=broken, hits=hits):
            if frame.f_code is broken and _ours(frame.f_back):
                hits.append(1)
                raise RuntimeError("Pisama broke")

        _traced(trace, program)
        assert hits, broken


def test_a_callback_that_fails_changes_nothing(caplog):
    def upload(_trace):
        raise ConnectionError("no server")

    _openai_agents(upload)
    assert "Pisama could not record a run. The run goes on." in caplog.text
    assert "no server" in caplog.text
