"""Trace the graph through LangSmith when credentials and a destination are set."""

from functools import lru_cache
from os import getenv
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langsmith import Client, agent_address, trace, tracing_context

from .graph import AgentState
from .schemas import ChatExchange


load_dotenv(Path(__file__).resolve().parents[3] / ".env")


def redact_error(payload: dict) -> dict:
    if "error" in payload:
        return {**payload, "error": "Agent step failed"}
    return payload


@lru_cache(maxsize=1)
def trace_client() -> Client:
    return Client(
        hide_inputs=True,
        hide_outputs=True,
        anonymizer=redact_error,
    )


def flush_agent_traces() -> None:
    if trace_client.cache_info().currsize:
        trace_client().flush(timeout=10)


def invoke_agent(
    graph,
    question: str,
    *,
    name: str,
    config: RunnableConfig | None = None,
    history: list[ChatExchange] | None = None,
) -> AgentState:
    inputs: AgentState = {"question": question}
    if history:
        inputs["history"] = history
    agent_id = getenv("LANGSMITH_AGENT_ID", "").strip()
    environment = getenv("LANGSMITH_AGENT_ENVIRONMENT", "").strip()
    enabled = (
        getenv("LANGSMITH_TRACING", "true").lower() == "true"
        and bool(getenv("LANGSMITH_API_KEY", "").strip())
        and bool(agent_id and environment)
    )
    if not enabled:
        with tracing_context(enabled=False):
            return graph.invoke(inputs, config=config)

    client = trace_client()
    address = agent_address(agent_id, environment)
    metadata = (config or {}).get("metadata")
    with tracing_context(enabled=True, client=client, address=address):
        with trace(name, metadata=metadata) as request_run:
            state = graph.invoke(inputs, config=config)
            response = state["response"]
            request_run.add_metadata({
                "tool": state["tool_call"].tool,
                "outcome": response.outcome,
                "citations": response.citations,
                "evidence_ids": [
                    item["passage_id"] if "passage_id" in item else item["sku"]
                    for item in state.get("evidence", [])
                ],
            })
            return state
