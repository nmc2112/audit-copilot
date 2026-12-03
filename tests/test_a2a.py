"""A2A: the agent card is published and a message/send task returns the audit report."""

import json

import pytest

pytest.importorskip("a2a")

import httpx  # noqa: E402

from audit_copilot.a2a_server import create_app  # noqa: E402
from audit_copilot.llm import FakeLLM, LLMResponse, ToolCall  # noqa: E402

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _send(text: str) -> dict:
    return {"jsonrpc": "2.0", "id": "1", "method": "message/send",
            "params": {"message": {"role": "user", "messageId": "m1", "kind": "message",
                                   "parts": [{"kind": "text", "text": text}]}}}


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_agent_card_is_published():
    async with _client(create_app(llm=FakeLLM([]))) as c:
        card = (await c.get("/.well-known/agent-card.json")).json()
    assert card["name"] == "Audit Copilot"
    assert card["skills"][0]["id"] == "fec_journal_entry_testing"


async def test_message_send_returns_completed_task_with_report():
    tool_call = LLMResponse(tool_calls=[ToolCall(id="c1", name="period_end_entries", arguments={"days": 3},
                                                 raw_arguments=json.dumps({"days": 3}))])
    report = LLMResponse(content=json.dumps({
        "answer": "6 manual entries in the last 3 days.",
        "findings": [{"title": "Cut-off risk", "risk": "high", "tool": "period_end_entries",
                      "entries": [], "explanation": "Manual entries just before year end."}],
        "tools_used": ["period_end_entries"], "limitations": ""}))
    llm = FakeLLM([tool_call, LLMResponse(content="Done."), report])
    async with _client(create_app(llm=llm)) as c:
        body = (await c.post("/", json=_send("Entries in the last 3 days before year end?"))).json()
    task = body["result"]
    assert task["status"]["state"] == "completed"
    data = task["artifacts"][0]["parts"][0]["data"]
    assert data["findings"][0]["tool"] == "period_end_entries"
    assert len(data["findings"][0]["entries"]) == 6  # attached from the tool result, not the model


async def test_llm_outage_marks_task_failed():
    async with _client(create_app(llm=FakeLLM([]))) as c:
        body = (await c.post("/", json=_send("Weekend entries?"))).json()
    assert body["result"]["status"]["state"] == "failed"
