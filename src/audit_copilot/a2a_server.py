"""A2A server: Audit Copilot as an agent that other agents can delegate to.

MCP and A2A solve different problems:
  - MCP (mcp_server.py): a client's LLM calls our *tools*; the client is the agent.
  - A2A (this file): another *agent* sends us a task in natural language; our own
    LangGraph agent plans, calls its tools and returns a report as an artifact.

Protocol pieces used here:
  - Agent Card at /.well-known/agent-card.json (who we are, skills, endpoint)
  - JSON-RPC `message/send` creates a Task: submitted -> working -> completed | failed
  - The AuditReport is returned as an artifact (DataPart) plus the answer as text.

Run:  audit-copilot-a2a            (http://localhost:9999)
Env:  A2A_PUBLIC_URL  base URL advertised in the card (default http://localhost:9999/)
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentSkill, DataPart, Part, TextPart
from a2a.utils import new_agent_text_message, new_task
from starlette.applications import Starlette

from .agent import AuditAgent
from .config import ROOT, Settings, load_settings
from .fec import load_fec
from .llm import LLMClient, LLMError, build_client

SAMPLE_FEC = ROOT / "data" / "sample_fec.txt"


def agent_card(url: str) -> AgentCard:
    skill = AgentSkill(
        id="fec_journal_entry_testing",
        name="Journal-entry testing on a FEC ledger",
        description="Answers an auditor's question on a French FEC ledger by running deterministic "
        "journal-entry tests (weekend postings, round amounts, duplicates, cut-off, numbering gaps, "
        "suspense accounts, Benford...) and returns a report whose cited entries come from the tools.",
        tags=["audit", "accounting", "FEC", "fraud", "journal entries"],
        examples=["Which entries were booked in the last 3 days before year end?",
                  "Y a-t-il des écritures passées le week-end ou en doublon ?"],
        input_modes=["text/plain"],
        output_modes=["application/json", "text/plain"],
    )
    return AgentCard(
        name="Audit Copilot",
        description="LLM agent that audits French FEC ledgers with deterministic, cited journal-entry tests.",
        url=url,
        version="0.1.0",
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["application/json", "text/plain"],
        skills=[skill],
    )


class AuditAgentExecutor(AgentExecutor):
    """Bridges an A2A task to the existing LangGraph agent (no logic duplicated)."""

    def __init__(self, settings: Settings, llm: LLMClient, ledger_path: str | Path = SAMPLE_FEC):
        self.settings = settings
        self.llm = llm
        self.ledger_path = ledger_path

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            assert context.message is not None
            task = new_task(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        question = context.get_user_input().strip()
        if len(question) < 3:
            await updater.reject(new_agent_text_message("Send an audit question in plain text.",
                                                        task.context_id, task.id))
            return
        await updater.start_work(new_agent_text_message("Running journal-entry tests...",
                                                        task.context_id, task.id))
        try:
            ledger = load_fec(self.ledger_path)
            # The agent is synchronous (LLM HTTP calls): keep the event loop free.
            result = await asyncio.to_thread(AuditAgent(ledger, self.settings, self.llm).run, question)
        except LLMError:
            await updater.failed(new_agent_text_message("LLM temporarily unavailable, retry in a minute.",
                                                        task.context_id, task.id))
            return
        await updater.add_artifact(
            [Part(root=DataPart(data=result.report.model_dump())), Part(root=TextPart(text=result.report.answer))],
            name="audit_report",
            metadata={"run_id": result.run_id, "report_source": result.report_source,
                      "tokens": result.prompt_tokens + result.completion_tokens,
                      "latency_s": result.latency_s},
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Audit runs are short and not cancellable.")


def create_app(llm: LLMClient | None = None, url: str | None = None) -> Starlette:
    settings = load_settings()
    executor = AuditAgentExecutor(settings, llm or build_client(settings.llm))
    handler = DefaultRequestHandler(agent_executor=executor, task_store=InMemoryTaskStore())
    card = agent_card(url or os.environ.get("A2A_PUBLIC_URL", "http://localhost:9999/"))
    return A2AStarletteApplication(agent_card=card, http_handler=handler).build()


def main() -> None:
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("A2A_PORT", "9999")))


if __name__ == "__main__":
    main()
