"""Serve cited answers over the local TechQA corpus."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Annotated

from chromadb.errors import ChromaError
from fastapi import FastAPI, HTTPException, Request
import numpy as np
from pydantic import BaseModel, StringConstraints
import torch

from ..generation import ollama
from ..generation.prompt import CITATION, render_prompt
from ..ingestion.chroma_store import CHROMA_DIRECTORY, CHROMA_MANIFEST, PASSAGE_MANIFESTS, collection_identity
from ..ingestion.corpus import document_paths, fingerprint_corpus
from ..ingestion.indexing import (
    BGE_MODEL, BGE_QUERY_PREFIX, bge_revision, build_passage_bm25, load_bge, load_qwen, validate_qwen_query_encoder,
)
from ..retrieval.chroma import ChromaIndex
from ..retrieval.fusion import reciprocal_rank_fusion
from ..tokenization import TOKEN


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b-q4_K_M"
TOP_K = 5
CANDIDATE_DEPTH = 20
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


class TechQASearch:
    def __init__(self, root: Path, mode: str):
        if mode not in {"qwen", "bge", "bm25", "hybrid"}:
            raise ValueError("RAGEVAL_RETRIEVER must be qwen, bge, bm25, or hybrid.")
        self.mode = mode
        model_key = "bge" if mode == "bge" else "qwen"
        store = root / "indexes" / CHROMA_DIRECTORY
        manifest = store / PASSAGE_MANIFESTS[model_key]
        if mode == "qwen" and not manifest.is_file():
            manifest = store / CHROMA_MANIFEST
        if mode == "bm25" and not manifest.is_file():
            manifest = store / PASSAGE_MANIFESTS["bge"]
        if not manifest.is_file():
            builder = "build_dense_index" if mode == "bge" else "build_qwen_index"
            raise FileNotFoundError(f"Missing {manifest}. Run python -m rageval.ingestion.{builder}.")

        self.index = ChromaIndex(manifest)
        configuration = self.index.configuration
        corpus = root / "datasets" / "techqa" / "corpus"
        paths = document_paths(corpus)
        fingerprint, _ = fingerprint_corpus(paths)
        if not paths or configuration["corpus_sha256"] != fingerprint:
            raise ValueError("The Chroma index does not match the TechQA corpus. Rebuild it before serving.")
        self.paths = {path.relative_to(corpus).as_posix(): path for path in paths}
        if configuration["unit"] == "whole document":
            index_digest = self.index.manifest["index_sha256"]
            identity = collection_identity(index_digest, list(self.paths))
            if (self.index.collection.metadata or {}).get("collection_sha256") != identity:
                raise ValueError("The source paths changed. Import the whole-document Chroma index again.")

        self.model = None
        self.lexical = None
        self.lexical_groups = {}
        if mode in {"bm25", "hybrid"}:
            self.lexical, self.lexical_groups = build_passage_bm25(self.index.passages())

        if mode != "bm25":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            models_dir = root / "models"
            if mode == "bge":
                self.model = load_bge(models_dir, device)
                expected = (BGE_MODEL, bge_revision(models_dir), BGE_QUERY_PREFIX,
                            self.model.max_seq_length, self.model.get_embedding_dimension())
                indexed = tuple(configuration[key] for key in (
                    "model", "model_revision", "query_prompt", "max_tokens", "dimensions",
                ))
                if expected != indexed:
                    raise ValueError("The local BGE query encoder differs from the published index.")
            else:
                self.model, revision = load_qwen(models_dir, device)
                validate_qwen_query_encoder(self.model, revision, configuration)
        self.model_name = configuration["model"] if self.model is not None else "BM25"
        self.encode_lock = Lock()

    def search(self, question: str) -> list[tuple[str, str]]:
        limit = CANDIDATE_DEPTH if self.mode == "hybrid" else TOP_K
        dense = []
        if self.model is not None:
            text = BGE_QUERY_PREFIX + question if self.mode == "bge" else question
            options = {} if self.mode == "bge" else {"prompt_name": "query"}
            with self.encode_lock:
                vector = self.model.encode(
                    [text], normalize_embeddings=True, show_progress_bar=False, **options,
                )[0].astype(np.float32, copy=False)
            if not np.isfinite(vector).all():
                raise ValueError("The query encoder returned a non-finite embedding.")
            dense = self.index.search(vector, k=limit)

        hits = dense
        if self.lexical is not None:
            passages = self.lexical.search_grouped_passages(question, self.lexical_groups, k=limit)
            lexical = self.index.get([passage.filename for passage in passages])
            if self.mode == "hybrid":
                by_source = {hit.source: hit for hit in [*lexical, *dense]}
                ranked = reciprocal_rank_fusion([hit.source for hit in dense], [hit.source for hit in lexical])
                hits = [by_source[source] for source in ranked[:TOP_K]]
            else:
                hits = lexical

        query_terms = set(TOKEN.findall(question.casefold()))
        return [
            (hit.filename, select_excerpt(
                hit.text if hit.text is not None else self.paths[hit.source].read_text(encoding="utf-8", errors="replace"),
                query_terms,
            ))
            for hit in hits
        ]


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
