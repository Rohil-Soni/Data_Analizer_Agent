"""LLMClient against a mocked freellmapi (httpx.MockTransport) — no network."""

import json

import httpx
import pytest

from analyser.config import Settings
from analyser.llm.client import LLMClient, LLMError, LLMUnavailable, extract_json

SETTINGS = Settings(llm_base_url="http://test.local/v1", llm_api_key="k", llm_model="m", llm_max_retries=2)


def completion(content=None, tool_calls=None, model="groq/llama"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": a}}
            for i, (n, a) in enumerate(tool_calls)
        ]
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def make_client(handler):
    requests = []

    def wrapped(request: httpx.Request):
        requests.append(json.loads(request.content) if request.content else {})
        return handler(request, len(requests))

    client = LLMClient(SETTINGS, http_client=httpx.Client(transport=httpx.MockTransport(wrapped)), sleep=lambda s: None)
    return client, requests


def test_parses_tool_calls_and_routed_header():
    client, reqs = make_client(lambda r, n: httpx.Response(
        200, json=completion(tool_calls=[("aggregate", '{"metrics":[{"column":"revenue","function":"sum"}]}')]),
        headers={"X-Routed-Via": "groq/llama-3.3-70b"}))
    resp = client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "aggregate"}}])
    assert resp.tool_calls[0].name == "aggregate"
    assert resp.tool_calls[0].arguments == {"metrics": [{"column": "revenue", "function": "sum"}]}
    assert resp.routed_via == "groq/llama-3.3-70b" and resp.usage["total_tokens"] == 15
    assert reqs[0]["seed"] == 7 and reqs[0]["tool_choice"] == "auto" and reqs[0]["temperature"] == 0


def test_retries_on_500_then_succeeds():
    client, reqs = make_client(lambda r, n: httpx.Response(500, json={"error": {"message": "boom"}}) if n == 1
                               else httpx.Response(200, json=completion("ok")))
    assert client.chat([{"role": "user", "content": "hi"}]).content == "ok"
    assert len(reqs) == 2


def test_gives_up_after_retries():
    client, reqs = make_client(lambda r, n: httpx.Response(503, json={"error": {"message": "down"}}))
    with pytest.raises(LLMError, match="503"):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(reqs) == 3  # 1 + LLM_MAX_RETRIES


def test_429_waits_and_retries_once():
    client, reqs = make_client(lambda r, n: httpx.Response(429, json={"error": {"message": "slow down"}}) if n == 1
                               else httpx.Response(200, json=completion("ok")))
    assert client.chat([{"role": "user", "content": "hi"}]).content == "ok"


def test_connection_error_raises_unavailable():
    def refuse(request, n):
        raise httpx.ConnectError("refused", request=request)

    client, reqs = make_client(refuse)
    with pytest.raises(LLMUnavailable, match="isn't reachable"):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(reqs) == 3


def test_malformed_arguments_set_parse_error():
    client, _ = make_client(lambda r, n: httpx.Response(200, json=completion(tool_calls=[("aggregate", "{metrics: oops")])))
    call = client.chat([{"role": "user", "content": "hi"}]).tool_calls[0]
    assert call.parse_error and call.arguments == {} and call.raw_arguments == "{metrics: oops"


def test_json_mode_fallback_when_rejected():
    def handler(request, n):
        body = json.loads(request.content)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format not supported"}})
        return httpx.Response(200, json=completion('Sure! ```json\n{"in_scope": true}\n```'))

    client, reqs = make_client(handler)
    resp = client.chat([{"role": "user", "content": "hi"}], json_mode=True)
    assert resp.json() == {"in_scope": True}
    assert "response_format" in reqs[0] and "response_format" not in reqs[1]
    client.chat([{"role": "user", "content": "again"}], json_mode=True)
    assert "response_format" not in reqs[2]  # remembered per model


def test_extract_json():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('text before {"a": {"b": 2}} after') == {"a": {"b": 2}}
    assert extract_json("no json here") is None
    assert extract_json("[1, 2]") is None
