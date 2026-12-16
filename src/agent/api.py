import json
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from chromadb.errors import ChromaError
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.tools import make_document_search, make_title_resolver
from agent.b4.inventory import make_inventory_lookup
from agent.b4.mock_tools import make_case_lookup
from agent.cache import AnswerCache
from agent.evaluation.grounding import RUBRICS, EvidenceReviewer
from agent.workflow.graph import build_graph
from agent.workflow.response_writer import CASE_PROMPT, make_response_writer
from agent.workflow.router import make_case_router, make_model_router
from agent.workflow.schemas import CHAT_LIMIT, AgentResponse, CaseResponse, ChatExchange
from agent.workflow.tracing import flush_agent_traces, invoke_agent
from rageval.ingestion.chroma_store import open_store


class AskRequest(BaseModel):
    context_id: Literal["auto", "standalone", "combined"] = "auto"
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    history: Annotated[list[ChatExchange], Field(max_length=CHAT_LIMIT)] = Field(default_factory=list)


def conversational_reply(question: str) -> str | None:
    """Only match complete social messages. Leave mixed requests intact."""
    text = " ".join(question.casefold().split()).rstrip(" .,!?:…")
    if text in {"hello", "hi", "hey", "hi there", "hey there", "hello there",
                "good morning", "good afternoon", "good evening"}:
        return "Hi! What case would you like to explore?"
    text = re.sub(r"^(?:hello|hi|hey)[ ,!?.]+", "", text)
    if text in {"how are you", "how are you doing", "how's it going", "how’s it going"}:
        return "I’m ready to help, thanks for asking! What would you like to know?"
    if text == "who are you":
        return "I’m RAGEval. I answer questions about documents and simulated case records, with sources."
    if text in {"help", "what can you do", "what can you help with", "how can you help",
                "how can you help me", "can you help", "can you help me"}:
        return ("I can find facts in documents and case records and show my sources. "
                "Try asking “What is the temperature of the bedroom thermostat?”")
    if text in {"thanks", "thank you", "thanks a lot", "thank you so much"}:
        return "You’re welcome!"
    if text in {"bye", "goodbye", "see you", "see you later"}:
        return "Goodbye! Come back whenever you’re ready."
    return None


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

    manifest = read_json(indexes / "b1/manifest.json")
    app.state.answer_cache = None
    if os.getenv("RAGEVAL_CACHE", "1") != "0":
        revision = json.dumps([manifest, CASE_PROMPT, RUBRICS["citation_support"]], sort_keys=True)
        app.state.answer_cache = AnswerCache(indexes / "answers.sqlite3", revision)
    b1_collection = open_store(indexes / "b1/chroma").get_collection(
        manifest["collection"], embedding_function=None
    )
    demo_collection = open_store(indexes / "phase3_demo/chroma").get_collection(
        demo["collection"], embedding_function=None
    )

    choose_tool = make_model_router(inventory_listing=True)
    write_response = make_response_writer()
    catalog, lookup = make_case_lookup(database)
    record_titles = [name for entries in catalog.values() for _, name, _ in entries]
    app.state.graphs = {
        "auto": build_graph(
            make_document_search(b1_collection), None, make_case_router(catalog),
            make_response_writer(prompt=CASE_PROMPT), record_lookup=lookup,
            resolve_title=make_title_resolver(b1_collection, record_titles),
            answer_cache=app.state.answer_cache,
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
def ask(body: AskRequest, request: Request, http_response: Response) -> CaseResponse | AgentResponse:
    reply = conversational_reply(body.question)
    if reply:
        http_response.headers["X-RAGEval-Cache"] = "bypass"
        http_response.headers["X-RAGEval-Reply"] = "small-talk"
        if body.context_id == "auto":
            return CaseResponse(outcome="answer", message=reply, sources=[])
        return AgentResponse(outcome="answer", message=reply)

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
        cache = getattr(request.app.state, "answer_cache", None)
        hit = result.get("cache_hit", False)
        key = result.get("cache_key")
        http_response.headers["X-RAGEval-Cache"] = (
            "disabled" if not cache else "hit" if hit else "miss" if key else "bypass"
        )
        if body.context_id == "auto":
            sources = [row for row in result.get("evidence", []) if row["passage_id"] in response.citations]
            if response.outcome == "answer" and not result.get("exact_quantity") and not hit:
                review = EvidenceReviewer().review({
                    "question": result["question"], "response": response.model_dump(), "evidence": sources,
                }, "citation_support")
                if review["label"] != "fully_supported":
                    return CaseResponse(outcome="insufficient_evidence",
                                        message="The cited sources do not support the complete answer.",
                                        sources=[])
                if cache and key:
                    cache.store(key, response, result["evidence"])
            return CaseResponse(**response.model_dump(), sources=sources)
    except (ChromaError, sqlite3.Error, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="An agent service is temporarily unavailable.",
        ) from error
    return result["response"]
