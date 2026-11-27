"""Live checks against a running freellmapi. Run with:  pytest -m live  (skipped when unreachable)."""

import pytest

from analyser.config import get_settings
from analyser.llm.client import LLMClient, LLMError

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def client():
    c = LLMClient(get_settings().with_overrides(llm_max_retries=0, llm_timeout_s=10))
    try:
        c.list_models()
    except LLMError as exc:
        pytest.skip(f"freellmapi not reachable: {exc}")
    return c


def test_plain_chat(client):
    resp = client.chat([{"role": "user", "content": "Reply with the single word: pong"}], max_tokens=10)
    assert resp.content


def test_tool_call_probe(client):
    from analyser.llm.protocol import tools_for_openai
    from analyser.tools import tool_declarations

    resp = client.chat(
        [
            {"role": "system", "content": "Call exactly one tool. The dataset has a text column 'region'."},
            {"role": "user", "content": "Which regions exist?"},
        ],
        tools=tools_for_openai(tool_declarations()),
        max_tokens=300,
    )
    assert resp.tool_calls and resp.tool_calls[0].name == "column_values"


def test_agent_end_to_end(client, sample_df, tmp_path):
    from analyser.agent import Agent
    from analyser.session import Session

    session = Session(sample_df, "sales_data.xlsx", workspace=tmp_path)
    events = list(Agent(get_settings(), llm=client).run("Why did revenue drop in Q3 2025 compared with Q2?", session))
    answer = events[-1].data["answer"]
    assert events[-1].kind == "final"
    assert answer.validation is None or answer.validation.numbers_ok == answer.validation.numbers_checked
