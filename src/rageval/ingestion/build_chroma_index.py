"""Import a saved Qwen document index into local ChromaDB."""

import argparse
from pathlib import Path

from .indexing import QWEN_INDEX_NAME


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "indexes" / QWEN_INDEX_NAME,
                        help="Path to the saved Qwen NumPy index.")
    parser.add_argument("--path", type=Path, default=ROOT / "indexes" / "chroma",
                        help="Directory for the local Chroma database.")
    args = parser.parse_args()

    try:
        from .chroma_store import publish_qwen_chroma
    except ModuleNotFoundError as error:
        if error.name != "chromadb":
            raise
        parser.error("Install local ChromaDB with python -m pip install -e '.[chroma]'.")

    corpus_dir = ROOT / "datasets" / "techqa" / "corpus"
    print(f"Chroma manifest: {publish_qwen_chroma(args.index, corpus_dir, args.path)}")


if __name__ == "__main__":
    main()
