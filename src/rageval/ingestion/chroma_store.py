"""Write local Chroma collections and atomically publish completed builds."""

import hashlib
import json
from pathlib import Path

from chromadb import PersistentClient
from chromadb.config import Settings
import numpy as np

from ..files import write_atomic
from .corpus import document_paths, fingerprint_corpus
from .streaming import document_batches


CHROMA_DIRECTORY = "chroma"
CHROMA_MANIFEST = "techqa-qwen-current.json"
PASSAGE_MANIFESTS = {"qwen": "techqa-qwen-passages-current.json", "bge": "techqa-bge-passages-current.json"}
WRITE_BATCH_SIZE = 256


def open_store(path: Path):
    return PersistentClient(path=str(path.resolve()), settings=Settings(anonymized_telemetry=False))


def write_manifest(path: Path, manifest: dict) -> None:
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    write_atomic(path, lambda stream: stream.write(data))


def collection_identity(index_settings, source_paths: list[str]) -> str:
    return hashlib.sha256(json.dumps([index_settings, source_paths], sort_keys=True).encode()).hexdigest()


def create_collection(client, name: str, identity: str, corpus_sha256: str):
    collection = client.get_or_create_collection(
        name=name,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"collection_sha256": identity, "corpus_sha256": corpus_sha256},
    )
    if (collection.metadata or {}).get("collection_sha256") != identity:
        raise ValueError(f"Chroma collection {name} belongs to a different build.")
    return collection


def publish_qwen_chroma(index_path: Path, corpus_dir: Path, store_dir: Path) -> Path:
    """Import a verified NumPy snapshot and publish its collection manifest."""
    from .indexing import QWEN_MODEL

    paths = document_paths(corpus_dir)
    if not paths:
        raise FileNotFoundError(f"No corpus documents found in {corpus_dir}")

    with index_path.open("rb") as source:
        index_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with np.load(source, allow_pickle=False) as saved:
            configuration = json.loads(saved["configuration"].item())
            filenames = saved["filenames"]
            vectors = saved["vectors"]

    corpus_sha256, _ = fingerprint_corpus(paths)
    if (
        configuration.get("model") != QWEN_MODEL
        or configuration.get("unit") != "whole document"
        or configuration.get("corpus_sha256") != corpus_sha256
        or not np.array_equal(filenames, [path.name for path in paths])
        or vectors.shape != (len(paths), configuration.get("dimensions"))
    ):
        raise ValueError("The Qwen index does not match this corpus. Run build_qwen_index --numpy first.")
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError("Expected finite float32 vectors in the Qwen index.")

    source_paths = [path.relative_to(corpus_dir).as_posix() for path in paths]
    collection_sha256 = collection_identity(index_sha256, source_paths)
    collection_name = f"techqa-qwen-{collection_sha256[:24]}"
    client = open_store(store_dir)
    collection = create_collection(client, collection_name, collection_sha256, corpus_sha256)

    # Stable IDs make retries safe if an earlier import stopped between batches.
    if collection.count() != len(paths):
        batch_size = min(WRITE_BATCH_SIZE, client.get_max_batch_size())
        for start, batch in document_batches(paths, batch_size):
            end = start + len(batch)
            ids = source_paths[start:end]
            collection.upsert(
                ids=ids,
                embeddings=vectors[start:end],
                metadatas=[{"source": source, "filename": path.name} for source, path in zip(ids, batch)],
            )

    if collection.count() != len(paths):
        raise RuntimeError(f"Chroma collection {collection_name} has an unexpected record count.")

    manifest = {
        "collection": collection_name,
        "records": len(paths),
        "index_sha256": index_sha256,
        "configuration": configuration,
    }
    manifest_path = store_dir / CHROMA_MANIFEST
    write_manifest(manifest_path, manifest)
    print(f"Chroma collection: {collection_name} ({len(paths):,} documents)", flush=True)
    return manifest_path
