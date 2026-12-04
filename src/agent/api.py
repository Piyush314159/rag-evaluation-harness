import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from chromadb.errors import ChromaError
from fastapi import FastAPI, HTTPException, Request
from groq import APIError
from pydantic import BaseModel, StringConstraints

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.tools import make_document_search
from agent.b4.inventory import make_inventory_lookup
from agent.workflow.graph import build_graph
from agent.workflow.response_writer import make_response_writer
from agent.workflow.router import make_model_router
from agent.workflow.schemas import AgentResponse
from rageval.ingestion.chroma_store import open_store


class AskRequest(BaseModel):
    context_id: Literal["standalone", "combined"]
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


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

    choose_tool = make_model_router()
    write_response = make_response_writer()
    app.state.graphs = {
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
    yield


app = FastAPI(title="RAGEval Agent", lifespan=lifespan)


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> AgentResponse:
    graph = request.app.state.graphs[body.context_id]
    try:
        result = graph.invoke({"question": body.question})
    except (APIError, ChromaError, sqlite3.Error, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="An agent service is temporarily unavailable.",
        ) from error
    return result["response"]
