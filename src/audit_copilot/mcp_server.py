"""MCP server: exposes the deterministic audit tools to any MCP client.

The same tools the LangGraph agent calls (tools.ALL_TOOLS) are published over
the Model Context Protocol, so Claude Desktop, Claude Code or Cursor can audit
a FEC ledger directly: the client's own LLM becomes the agent, and this server
only runs the deterministic tests. Nothing is reimplemented here.

Run:  audit-copilot-mcp            (stdio transport)
Env:  AUDIT_COPILOT_LEDGER=/path/to/fec.txt   ledger loaded at start (default: sample)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
import pandas as pd
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import BaseModel

from .config import ROOT
from .fec import load_fec
from .tools import ALL_TOOLS

MAX_ITEMS = 20
SAMPLE_LEDGER = ROOT / "data" / "sample_fec.txt"

server: Server = Server("audit-copilot")


class LedgerStore:
    """Holds the ledger currently under audit (one per server process)."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.df: pd.DataFrame | None = None

    def load(self, path: str | Path) -> pd.DataFrame:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"No FEC file at {p}")
        self.df = load_fec(p)
        self.path = p
        return self.df

    def get(self) -> pd.DataFrame:
        if self.df is None:
            self.load(os.environ.get("AUDIT_COPILOT_LEDGER") or SAMPLE_LEDGER)
        assert self.df is not None
        return self.df


store = LedgerStore()

LOAD_LEDGER = types.Tool(
    name="load_ledger",
    description="Load a FEC ledger file (tab or pipe separated) to audit. "
    "Until called, the bundled sample ledger is used.",
    inputSchema={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Absolute path to the FEC file"}},
        "required": ["path"],
    },
)


def _input_schema(args_model: type[BaseModel]) -> dict[str, Any]:
    """MCP wants a JSON Schema object: reuse the Pydantic model the agent already validates with."""
    schema = args_model.model_json_schema()
    schema.pop("title", None)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    tools = [LOAD_LEDGER]
    for t in ALL_TOOLS.values():
        tools.append(types.Tool(name=t.name, description=t.description, inputSchema=_input_schema(t.args_model)))
    return tools


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any] | None) -> list[types.TextContent]:
    arguments = arguments or {}
    if name == "load_ledger":
        df = store.load(arguments["path"])
        text = json.dumps({"loaded": str(store.path), "rows": len(df),
                           "entries": int(df["EcritureNum"].nunique())})
        return [types.TextContent(type="text", text=text)]
    if name not in ALL_TOOLS:
        raise ValueError(f"Unknown tool: {name}")
    # Pydantic validation happens inside Tool.run: bad arguments raise and MCP returns an error result.
    result = ALL_TOOLS[name].run(store.get(), arguments, MAX_ITEMS)
    return [types.TextContent(type="text", text=result.model_dump_json())]


async def _serve() -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    anyio.run(_serve)


if __name__ == "__main__":
    main()
