"""Serve cited answers over the local TechQA corpus."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Annotated

from chromadb.errors import ChromaError
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StringConstraints

from ..generation.pipeline import load_generation_pipeline
from ..retrieval.pipeline import TechQASearch


ROOT = Path(__file__).resolve().parents[3]
LOGGER = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Source(BaseModel):
    filename: str
    excerpt: str


class Answer(BaseModel):
    answer: str
    model: str
    citations: list[str]
    sources: list[Source]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.generator = load_generation_pipeline(ROOT)
    app.state.retriever = TechQASearch(ROOT, os.environ.get("RAGEVAL_RETRIEVER", "").strip() or "qwen")
    try:
        yield
    finally:
        del app.state.retriever


app = FastAPI(title="RAGEval TechQA", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "retriever": request.app.state.retriever.model_name,
            "retrieval_mode": request.app.state.retriever.mode, "generator": request.app.state.generator.model,
            "generation_provider": request.app.state.generator.provider}


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> Answer:
    try:
        sources = request.app.state.retriever.search(body.question)
    except (ChromaError, OSError, RuntimeError, ValueError):
        LOGGER.exception("TechQA retrieval failed")
        raise HTTPException(status_code=503, detail="Document retrieval failed.") from None

    generator = request.app.state.generator
    try:
        generation = generator.answer(body.question, sources)
    except (RuntimeError, ValueError):
        LOGGER.exception("%s generation failed", generator.provider)
        if generator.provider == "gemini":
            detail = "Gemini generation failed. Check the API key and model availability."
        else:
            detail = "Ollama generation failed. Check the server and configured model."
        raise HTTPException(status_code=502, detail=detail) from None

    return Answer(
        answer=generation["answer"],
        model=generation["model"],
        citations=generation["citations"],
        sources=[Source(filename=filename, excerpt=text) for filename, text in generation["sources"]],
    )
