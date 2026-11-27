import pytest

from analyser.agent.trace import AgentEvent, RunTrace, read_trace
from analyser.llm.fake import FakeLLM


def test_trace_written_and_read_back(tmp_path):
    trace = RunTrace(tmp_path / "q1")
    trace.event("plan", "1) aggregate", plan=[{"step": 1, "tool": "aggregate"}])
    llm = FakeLLM([FakeLLM.text("hello")])
    trace.chat(llm, "triage", [{"role": "user", "content": "hi"}], temperature=0)
    trace.event("final", "done")
    records = read_trace(tmp_path / "q1" / "trace.jsonl")
    assert [r.get("kind") or r["type"] for r in records] == ["plan", "llm", "final"]
    assert records[1]["purpose"] == "triage" and records[1]["x_routed_via"] == "fake/fake-model"
    assert records[1]["request"]["messages"][0]["content"] == "hi"
    assert trace.models == ["fake/fake-model"] and len(trace.llm_calls) == 1


def test_trace_without_directory_and_bad_kind():
    trace = RunTrace(None)
    trace.event("error", "x")
    assert trace.path is None and len(trace.events) == 1
    with pytest.raises(ValueError):
        AgentEvent("nonsense")


def test_failed_llm_call_is_logged(tmp_path):
    trace = RunTrace(tmp_path)
    with pytest.raises(Exception):
        trace.chat(FakeLLM([FakeLLM.unavailable()]), "triage", [{"role": "user", "content": "hi"}])
    assert "error" in read_trace(tmp_path / "trace.jsonl")[0]
