import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from chromadb.errors import ChromaError
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.tools import make_document_search
from agent.b4.inventory import make_inventory_lookup
from agent.b4.mock_tools import make_case_lookup
from agent.evaluation.grounding import EvidenceReviewer
from agent.workflow.graph import build_graph
from agent.workflow.response_writer import CASE_PROMPT, make_response_writer
from agent.workflow.router import make_case_router, make_model_router
from agent.workflow.schemas import AgentResponse, CaseResponse, ChatExchange
from agent.workflow.tracing import flush_agent_traces, invoke_agent
from rageval.ingestion.chroma_store import open_store


class AskRequest(BaseModel):
    context_id: Literal["auto", "standalone", "combined"] = "auto"
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    history: Annotated[list[ChatExchange], Field(max_length=4)] = Field(default_factory=list)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = PROJECT_ROOT / "configs/fujitsu"
    indexes = PROJECT_ROOT / "indexes/fujitsu"
    database = PROJECT_ROOT / "datasets/fujitsu/b4/mock.sqlite3"

    case = load_b1_case(B1_PATH, "B1-RAGuard-8ecf42a39f54")
    pilot = next(
        row for row in read_json(config / "b4/pilot_manifest.json")
        if row["case_id"] == "b4-macbook-inventory-read-only"
    )
    demo = read_json(config / "phase3_demos.json")["combined"]

    b1_name = read_json(indexes / "b1/manifest.json")["collection"]
    b1_collection = open_store(indexes / "b1/chroma").get_collection(
        b1_name, embedding_function=None
    )
    demo_collection = open_store(indexes / "phase3_demo/chroma").get_collection(
        demo["collection"], embedding_function=None
    )

    choose_tool = make_model_router(inventory_listing=True)
    write_response = make_response_writer()
    catalog, lookup = make_case_lookup(database)
    app.state.graphs = {
        "auto": build_graph(
            make_document_search(b1_collection), None, make_case_router(catalog),
            make_response_writer(prompt=CASE_PROMPT), record_lookup=lookup,
        ),
        "standalone": build_graph(
            make_document_search(b1_collection, case.metadata["candidate_document_ids"]),
            make_inventory_lookup(database, pilot["scenario_id"]),
            choose_tool,
            write_response,
        ),
        "combined": build_graph(
            make_document_search(demo_collection, [demo["document"]["document_id"]]),
            make_inventory_lookup(database, demo["scenario_id"]),
            choose_tool,
            write_response,
        ),
    }
    try:
        yield
    finally:
        flush_agent_traces()


app = FastAPI(title="RAGEval Agent", lifespan=lifespan)


@app.get("/", response_class=FileResponse, include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("chat.html"), media_type="text/html")


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> CaseResponse | AgentResponse:
    graph = request.app.state.graphs[body.context_id]
    try:
        result = invoke_agent(
            graph,
            body.question,
            name="RAGEval /ask",
            config={"metadata": {"context_id": body.context_id}},
            history=body.history,
        )
        response = result["response"]
        if body.context_id == "auto":
            sources = [row for row in result.get("evidence", []) if row["passage_id"] in response.citations]
            if response.outcome == "answer" and not result.get("exact_quantity"):
                review = EvidenceReviewer().review({
                    "question": result["question"], "response": response.model_dump(), "evidence": sources,
                }, "citation_support")
                if review["label"] != "fully_supported":
                    return CaseResponse(outcome="insufficient_evidence",
                                        message="The cited sources do not support the complete answer.",
                                        sources=[])
            return CaseResponse(**response.model_dump(), sources=sources)
    except (ChromaError, sqlite3.Error, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="An agent service is temporarily unavailable.",
        ) from error
    return result["response"]
