"""Open Fujitsu Chroma stores and publish verified collection manifests."""

import hashlib
import json
from pathlib import Path

from chromadb import PersistentClient
from chromadb.config import Settings

from .files import write_atomic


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
