"""Serve cited answers over the local TechQA corpus."""

from contextlib import asynccontextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
import numpy as np
from pydantic import BaseModel, StringConstraints
import torch

from ..generation import ollama
from ..generation.prompt import CITATION, render_prompt
from ..ingestion.corpus import document_paths, read_documents
from ..ingestion.indexing import QWEN_INDEX_NAME, QWEN_MODEL, load_qwen, validate_qwen_query_encoder
from ..retrieval.dense import rank_document_rows
from ..tokenization import TOKEN


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b-q4_K_M"
TOP_K = 5
MAX_EXCERPT_CHARS = 1600
EXCERPT_OVERLAP = 320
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


def select_excerpt(text: str, query_terms: set[str]) -> str:
    if len(text) <= MAX_EXCERPT_CHARS:
        return text.strip()
    last_start = len(text) - MAX_EXCERPT_CHARS
    starts = [*range(0, last_start, MAX_EXCERPT_CHARS - EXCERPT_OVERLAP), last_start]
    excerpts = (text[start:start + MAX_EXCERPT_CHARS] for start in starts)
    return max(excerpts, key=lambda excerpt: len(query_terms.intersection(TOKEN.findall(excerpt.casefold())))).strip()


class QwenSearch:
    def __init__(self, root: Path):
        index_path = root / "indexes" / QWEN_INDEX_NAME
        build_command = "python -m rageval.ingestion.build_qwen_index"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing Qwen index at {index_path}. Run {build_command} first.")

        self.paths = document_paths(root / "datasets" / "techqa" / "corpus")
        digest = hashlib.sha256()
        filenames = [name for name, _ in read_documents(self.paths, digest=digest)]
        with np.load(index_path) as index:
            configuration = json.loads(index["configuration"].item())
            self.vectors = index["vectors"]
            if (
                not filenames
                or not np.array_equal(filenames, index["filenames"])
                or configuration["corpus_sha256"] != digest.hexdigest()
                or self.vectors.shape != (len(filenames), configuration["dimensions"])
            ):
                raise ValueError(f"The Qwen index does not match the TechQA corpus. Run {build_command}.")

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, revision = load_qwen(root / "models", device)
        validate_qwen_query_encoder(self.model, revision, configuration)
        self.encode_lock = Lock()

    def search(self, question: str) -> list[tuple[str, str]]:
        with self.encode_lock:
            query_vector = self.model.encode(
                [question], prompt_name="query", normalize_embeddings=True, show_progress_bar=False,
            ).astype(np.float32, copy=False)
        rows = next(rank_document_rows(query_vector, self.vectors))[:TOP_K]
        query_terms = set(TOKEN.findall(question.casefold()))
        return [
            (filename, select_excerpt(text, query_terms))
            for filename, text in read_documents(self.paths[row] for row in rows)
        ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.retriever = QwenSearch(ROOT)
    app.state.generator_model = os.environ.get("RAGEVAL_OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
    try:
        yield
    finally:
        del app.state.retriever


app = FastAPI(title="RAGEval TechQA", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "retriever": QWEN_MODEL, "generator": request.app.state.generator_model}


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> Answer:
    try:
        sources = request.app.state.retriever.search(body.question)
    except (OSError, RuntimeError, ValueError):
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
