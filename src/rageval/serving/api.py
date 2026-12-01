"""Serve cited answers over the local TechQA corpus."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Annotated

from chromadb.errors import ChromaError
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StringConstraints

from ..generation import ollama
from ..generation.prompt import CITATION, render_prompt
from ..retrieval.pipeline import TechQASearch


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b-q4_K_M"
GENERATION_OPTIONS = {"num_ctx": 4096, "num_predict": 160}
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
    app.state.retriever = TechQASearch(ROOT, os.environ.get("RAGEVAL_RETRIEVER", "").strip() or "qwen")
    app.state.generator_model = os.environ.get("RAGEVAL_OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
    try:
        yield
    finally:
        del app.state.retriever


app = FastAPI(title="RAGEval TechQA", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "retriever": request.app.state.retriever.model_name,
            "retrieval_mode": request.app.state.retriever.mode, "generator": request.app.state.generator_model}


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> Answer:
    try:
        sources = request.app.state.retriever.search(body.question)
    except (ChromaError, OSError, RuntimeError, ValueError):
        LOGGER.exception("TechQA retrieval failed")
        raise HTTPException(status_code=503, detail="Document retrieval failed.") from None

    prompt = "Keep the answer brief.\n\n" + render_prompt(body.question, sources)
    try:
        generation = ollama.generate(
            prompt, model=request.app.state.generator_model, think=False, options=GENERATION_OPTIONS,
        )
    except (RuntimeError, ValueError):
        LOGGER.exception("Ollama generation failed")
        raise HTTPException(status_code=502, detail="Ollama generation failed. Check the server and configured model.") from None

    answer = generation["answer"]
    cited = set(CITATION.findall(answer))
    return Answer(
        answer=answer,
        model=generation["model"],
        citations=[filename for filename, _ in sources if filename in cited],
        sources=[Source(filename=filename, excerpt=text) for filename, text in sources],
    )
