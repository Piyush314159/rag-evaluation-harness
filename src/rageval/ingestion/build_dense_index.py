"""Build BGE passages in ChromaDB or regenerate the NumPy benchmark."""

import argparse
from importlib.metadata import version
from pathlib import Path

from rageval.ingestion.corpus import document_paths
from rageval.ingestion.indexing import (
    BGE_MODEL, BGE_QUERY_PREFIX, bge_revision, build_bge_index, build_chroma_passages, load_bge,
)


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output_format = parser.add_mutually_exclusive_group()
    output_format.add_argument("--chroma", action="store_true", default=True,
                               help="Write passage embeddings to local ChromaDB (default).")
    output_format.add_argument("--numpy", dest="chroma", action="store_false",
                               help="Build the historical whole-document NumPy index.")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size for Chroma ingestion.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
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
        raise FileNotFoundError(f"No corpus documents found in {corpus_dir}")

    model = load_bge(ROOT / "models")
    if args.chroma:
        configuration = {
            "model": BGE_MODEL, "model_revision": bge_revision(ROOT / "models"),
            "dimensions": model.get_embedding_dimension(),
            "max_tokens": model.max_seq_length, "query_prompt": BGE_QUERY_PREFIX,
            "device": str(model.device), "dtype": str(next(model.parameters()).dtype),
            "versions": {name: version(name) for name in ("sentence-transformers", "transformers", "torch")},
        }
        manifest = build_chroma_passages(
            model, "bge", configuration, corpus_dir, ROOT / "indexes" / CHROMA_DIRECTORY, args.batch_size,
        )
        print(f"Chroma passage manifest: {manifest}")
        return

    output = ROOT / "indexes" / "techqa_bge_small_512.npz"
    shape = build_bge_index(model, paths, output)
    print("Saved:", output)
    print("Vector matrix:", shape)


if __name__ == "__main__":
    main()
