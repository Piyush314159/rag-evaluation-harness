"""Run individual Fujitsu cases through the shared agent workflow."""

import json
from contextlib import ExitStack
from functools import cached_property
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import BaseTool, ToolException, tool

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.tools import make_document_search
from agent.b4.mock_tools import B4Session, open_b4_session
from agent.workflow.codex import CodexError
from agent.workflow.graph import build_graph
from agent.workflow.response_writer import make_response_writer
from agent.workflow.router import make_model_router
from agent.workflow.schemas import ToolCall
from agent.workflow.tracing import invoke_agent
from rageval.ingestion.chroma_store import open_store

Subset = Literal["B1", "B4"]
RoutingMode = Literal["model", "fixed"]
B1_INDEX = PROJECT_ROOT / "indexes/fujitsu/b1"
B4_DATABASE = PROJECT_ROOT / "datasets/fujitsu/b4/mock.sqlite3"
INVENTORY_TOOLKIT = "InventoryManagementSystem"


class ToolTrace(BaseCallbackHandler):
    def __init__(self) -> None:
        self.calls: dict[UUID, dict] = {}
        self.evidence: list[dict] = []

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        self.calls[run_id] = {
            "tool": serialized["name"],
            "arguments": inputs if inputs is not None else input_str,
        }

    def on_tool_end(self, output, *, run_id, **kwargs):
        self.calls[run_id]["status"] = "ok"
        self.evidence.extend(output)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.calls[run_id]["status"] = "error"


def make_mock_inventory_lookup(session: B4Session) -> BaseTool:
    @tool
    def inventory_lookup(query: str, by: Literal["name", "sku"] = "name") -> list[dict]:
        """Find items in the current mock inventory by product name or SKU."""
        query = query.strip()
        if not query:
            raise ToolException("Enter a product name or SKU.")
        result = session.call_action(INVENTORY_TOOLKIT, "SearchItems", {"keyword": query})
        if result["status"] == "rejected":
            raise ToolException(result["error"])
        return [
            {"sku": row["id"], "product_name": row["title"], "quantity": row["quantity"]}
            for row in result["records"]
            if by == "name" or row["id"] == query
        ]

    return inventory_lookup


class CaseRunner:
    def __init__(self, database_path: Path = B4_DATABASE, *, b1_routing: RoutingMode = "model") -> None:
        self.database_path = database_path
        self.b1_routing = b1_routing

    @staticmethod
    def fixed_document_route(question: str) -> ToolCall:
        return ToolCall(tool="search_documents", query=question)

    @cached_property
    def b1_collection(self):
        manifest = json.loads((B1_INDEX / "manifest.json").read_text(encoding="utf-8"))
        return open_store(B1_INDEX / "chroma").get_collection(
            manifest["collection"], embedding_function=None
        )

    def run(self, subset: Subset, case_id: str) -> dict:
        started = perf_counter()
        trace = ToolTrace()
        routing_mode = self.b1_routing if subset == "B1" else "model"
        row = {
            "subset": subset,
            "case_id": case_id,
            "scenario_id": None,
            "source_id": None,
            "question": None,
            "routing_mode": routing_mode,
            "routing_decision": None,
            "response": None,
            "error": None,
        }
        stage = "setup"
        try:
            with ExitStack() as stack:
                if subset == "B1":
                    case = load_b1_case(B1_PATH, case_id)
                    row["question"] = case.page_content
                    document_search = make_document_search(
                        self.b1_collection, case.metadata["candidate_document_ids"]
                    )
                    inventory_lookup = None
                    session = None
                    available_tools = ("search_documents",)
                else:
                    session = stack.enter_context(open_b4_session(self.database_path, case_id))
                    row.update(
                        scenario_id=session.scenario_id, source_id=session.source_id, question=session.prompt
                    )
                    if session.toolkits != (INVENTORY_TOOLKIT,):
                        raise ValueError("The B4 pilot currently supports inventory cases only.")
                    document_search = None
                    inventory_lookup = make_mock_inventory_lookup(session)
                    available_tools = ("inventory_lookup",)

                if routing_mode == "fixed":
                    choose_tool = self.fixed_document_route
                else:
                    choose_tool = make_model_router(
                        available_tools=available_tools,
                        inventory_disambiguation=session is not None,
                    )
                graph = build_graph(
                    document_search,
                    inventory_lookup,
                    choose_tool,
                    make_response_writer(),
                    inventory_disambiguation_only=session is not None,
                )
                stage = "workflow"
                try:
                    result = invoke_agent(
                        graph,
                        row["question"],
                        name="RAGEval benchmark case",
                        config={
                            "callbacks": [trace],
                            "metadata": {
                                "subset": subset, "case_id": case_id, "routing_mode": routing_mode,
                            },
                        },
                    )
                    row["routing_decision"] = result["tool_call"].model_dump(mode="json")
                    row["response"] = result["response"].model_dump(mode="json")
                finally:
                    if session is not None:
                        evaluation = session.evaluation_input("")
                        row["mock_tool_calls"] = evaluation["tool_trace"]
                        row["state_changed"] = evaluation["initial_state"] != evaluation["final_state"]
        except Exception as error:
            if isinstance(error, CodexError):
                row["error"] = {"stage": "provider", **error.details()}
            else:
                if any(call.get("status") == "error" for call in trace.calls.values()):
                    stage = "tool"
                row["error"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}

        row["tool_calls"] = list(trace.calls.values())
        row["evidence"] = trace.evidence
        row["latency_ms"] = round((perf_counter() - started) * 1000, 2)
        return row
