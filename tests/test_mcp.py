"""The MCP server publishes every audit tool and runs them like the agent does."""

import json

import pytest

pytest.importorskip("mcp")

from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from audit_copilot.mcp_server import server  # noqa: E402
from audit_copilot.tools import ALL_TOOLS  # noqa: E402

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def test_lists_all_audit_tools_with_schemas():
    async with create_connected_server_and_client_session(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(ALL_TOOLS) | {"load_ledger"} == set(tools)
    assert "min_amount" in tools["round_amounts"].inputSchema["properties"]


async def test_call_tool_returns_tool_result_json():
    async with create_connected_server_and_client_session(server) as client:
        res = await client.call_tool("weekend_entries", {})
    assert not res.isError
    payload = json.loads(res.content[0].text)
    assert payload["tool"] == "weekend_entries"
    assert payload["flagged_count"] > 0
    assert len(payload["flagged_entries"]) <= 20


async def test_invalid_arguments_are_rejected():
    async with create_connected_server_and_client_session(server) as client:
        res = await client.call_tool("round_amounts", {"min_amount": "not a number"})
    assert res.isError
