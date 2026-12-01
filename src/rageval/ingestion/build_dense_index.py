"""Offline ingestion entry point for the TechQA BGE benchmark.

Stream and clean corpus batches, then embed each document with BGE Small.
Write the vectors and filenames to indexes/techqa_bge_small_512.npz.
"""

from pathlib import Path

from sentence_transformers import SentenceTransformer
from rageval.ingestion.corpus import document_paths
from rageval.ingestion.indexing import build_bge_index


ROOT = Path(__file__).resolve().parents[3]


def main():
    corpus_dir = ROOT / "datasets" / "techqa" / "corpus"
    paths = document_paths(corpus_dir)
    if not paths:
        raise FileNotFoundError(f"No corpus documents found in {corpus_dir}")

    model_dir = ROOT / "models" / "bge-small-en-v1.5"
    model = SentenceTransformer(str(model_dir), local_files_only=True)
    output = ROOT / "indexes" / "techqa_bge_small_512.npz"
    shape = build_bge_index(model, paths, output)
    print("Saved:", output)
    print("Vector matrix:", shape)


if __name__ == "__main__":
    main()
