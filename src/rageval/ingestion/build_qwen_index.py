"""Offline ingestion entry point for the Qwen index used by the TechQA API.

Load the corpus, embed each document with Qwen3 Embedding, and save or reuse
indexes/techqa_qwen3_embedding_06b.npz. The API selects excerpts after retrieval.
"""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

import torch

from rageval.ingestion.corpus import document_paths, read_documents
from rageval.ingestion.indexing import (
    MAX_BATCH_TOKENS,
    QWEN_INDEX_NAME,
    QWEN_MODEL,
    build_qwen_index,
    load_qwen,
)


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"),
                        default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch cannot access the Mac GPU from this process.")

    corpus_dir = ROOT / "datasets" / "techqa" / "corpus"
    paths = document_paths(corpus_dir)
    if not paths:
        parser.error(f"No corpus documents found in {corpus_dir}")
    digest = hashlib.sha256()
    filenames, texts = zip(*read_documents(paths, digest=digest))

    model, revision = load_qwen(ROOT / "models", args.device)
    configuration = {
        "model": QWEN_MODEL, "model_revision": revision, "unit": "whole document",
        "max_tokens": model.max_seq_length, "dimensions": model.get_embedding_dimension(),
        "query_prompt": model.prompts["query"], "document_prompt": model.prompts["document"],
        "device": args.device, "dtype": str(next(model.parameters()).dtype),
        "batch_size": args.batch_size, "max_padded_batch_tokens": MAX_BATCH_TOKENS,
        "corpus_sha256": digest.hexdigest(),
        "versions": {name: version(name) for name in ("sentence-transformers", "transformers", "torch")},
    }
    output = ROOT / "indexes" / QWEN_INDEX_NAME
    vectors, _ = build_qwen_index(model, filenames, texts, configuration, args.batch_size, output)
    print(f"Index: {output}")
    print(f"Vector matrix: {vectors.shape}")


if __name__ == "__main__":
    main()
