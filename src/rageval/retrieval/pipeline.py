"""Turn a TechQA question into ranked sources for answer generation."""

from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
import torch

from ..ingestion.chroma_store import CHROMA_DIRECTORY, CHROMA_MANIFEST, PASSAGE_MANIFESTS, collection_identity
from ..ingestion.corpus import document_paths, fingerprint_corpus
from ..ingestion.indexing import (
    BGE_MODEL, BGE_QUERY_PREFIX, bge_revision, build_passage_bm25, load_bge, load_qwen, validate_qwen_query_encoder,
)
from ..tokenization import TOKEN
from .chroma import ChromaIndex
from .fusion import reciprocal_rank_fusion


TOP_K = 5
CANDIDATE_DEPTH = 20
MAX_EXCERPT_CHARS = 1600
EXCERPT_OVERLAP = 320


def encode_queries(
    model, questions: list[str], *, model_key: Literal["qwen", "bge"], batch_size: int = 8,
) -> np.ndarray:
    """Apply the model's query instruction and return normalized embeddings."""
    if model_key == "bge":
        texts = [BGE_QUERY_PREFIX + question for question in questions]
        options = {}
    else:
        texts = questions
        options = {"prompt_name": "query"}

    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False, **options,
    ).astype(np.float32, copy=False)
    if not np.isfinite(vectors).all():
        raise ValueError("The query encoder returned a non-finite embedding.")
    return vectors


def select_excerpt(text: str, query_terms: set[str]) -> str:
    if len(text) <= MAX_EXCERPT_CHARS:
        return text.strip()
    last_start = len(text) - MAX_EXCERPT_CHARS
    starts = [*range(0, last_start, MAX_EXCERPT_CHARS - EXCERPT_OVERLAP), last_start]
    excerpts = (text[start:start + MAX_EXCERPT_CHARS] for start in starts)
    return max(excerpts, key=lambda excerpt: len(query_terms.intersection(TOKEN.findall(excerpt.casefold())))).strip()


class TechQASearch:
    """Load the selected retriever and assemble its sources for generation."""

    def __init__(self, root: Path, mode: str):
        if mode not in {"qwen", "bge", "bm25", "hybrid"}:
            raise ValueError("RAGEVAL_RETRIEVER must be qwen, bge, bm25, or hybrid.")
        self.mode = mode
        self.model_key = "bge" if mode == "bge" else "qwen"
        store = root / "indexes" / CHROMA_DIRECTORY
        manifest = store / PASSAGE_MANIFESTS[self.model_key]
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
        """Return ranked filename and excerpt pairs from distinct source files."""
        limit = CANDIDATE_DEPTH if self.mode == "hybrid" else TOP_K
        dense = []
        if self.model is not None:
            with self.encode_lock:
                vector = encode_queries(self.model, [question], model_key=self.model_key)[0]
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
