"""Build Qwen passages in ChromaDB or regenerate the NumPy benchmark."""

import argparse
from importlib.metadata import version
from pathlib import Path

import torch

from rageval.ingestion.corpus import document_paths
from rageval.ingestion.indexing import (
    QWEN_INDEX_NAME,
    QWEN_MODEL,
    build_chroma_passages,
    build_qwen_index,
    load_qwen,
)


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"),
                        default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    output_format = parser.add_mutually_exclusive_group()
    output_format.add_argument("--chroma", action="store_true", default=True,
                               help="Write passage embeddings to local ChromaDB (default).")
    output_format.add_argument("--numpy", dest="chroma", action="store_false",
                               help="Build the historical whole-document NumPy index.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch cannot access the Mac GPU from this process.")
    if args.chroma:
        try:
            from .chroma_store import CHROMA_DIRECTORY
        except ModuleNotFoundError as error:
            if error.name != "chromadb":
                raise
            parser.error("Install local ChromaDB with python -m pip install -e '.[chroma]'.")

    corpus_dir = ROOT / "datasets" / "techqa" / "corpus"
    paths = document_paths(corpus_dir)
    if not paths:
        parser.error(f"No corpus documents found in {corpus_dir}")
    model, revision = load_qwen(ROOT / "models", args.device)
    configuration = {
        "model": QWEN_MODEL, "model_revision": revision, "unit": "whole document",
        "max_tokens": model.max_seq_length, "dimensions": model.get_embedding_dimension(),
        "query_prompt": model.prompts["query"], "document_prompt": model.prompts["document"],
        "device": args.device, "dtype": str(next(model.parameters()).dtype),
        "versions": {name: version(name) for name in ("sentence-transformers", "transformers", "torch")},
    }
    if args.chroma:
        manifest = build_chroma_passages(
            model, "qwen", configuration, corpus_dir, ROOT / "indexes" / CHROMA_DIRECTORY, args.batch_size,
        )
        print(f"Chroma passage manifest: {manifest}")
        return

    output = ROOT / "indexes" / QWEN_INDEX_NAME
    vectors, _ = build_qwen_index(model, paths, configuration, args.batch_size, output)
    print(f"Index: {output}")
    print(f"Vector matrix: {vectors.shape}")


if __name__ == "__main__":
    main()
