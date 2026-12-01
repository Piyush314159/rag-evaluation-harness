"""Search published Chroma collections and map results to source documents."""

from dataclasses import dataclass
import json
from pathlib import Path

from ..ingestion.chroma_store import open_store


@dataclass(frozen=True)
class ChromaHit:
    id: str
    source: str
    filename: str
    text: str | None


def _hits(ids, metadatas, documents):
    if documents is None:
        documents = [None] * len(ids)
    return [
        ChromaHit(identifier, metadata["source"], metadata["filename"], text)
        for identifier, metadata, text in zip(ids, metadatas, documents, strict=True)
    ]


class ChromaIndex:
    def __init__(self, manifest_path: Path):
        self.manifest = json.loads(manifest_path.read_text())
        self.configuration = self.manifest["configuration"]
        client = open_store(manifest_path.parent)
        self.collection = client.get_collection(self.manifest["collection"], embedding_function=None)
        self.count = self.collection.count()
        if not self.count or self.count != self.manifest["records"]:
            raise ValueError(f"The Chroma collection does not match its manifest at {manifest_path}.")

    def search(self, query_vector, k: int = 5) -> list[ChromaHit]:
        """Return the best matching record from each of the top k distinct sources."""
        if k < 1:
            raise ValueError("k must be positive")
        depth = min(k if self.configuration["unit"] == "whole document" else k * 4, self.count)
        while True:
            result = self.collection.query(query_embeddings=[query_vector], n_results=depth,
                                           include=["metadatas", "documents"])
            documents = (result["documents"] or [None])[0]
            grouped = {}
            for hit in _hits(result["ids"][0], result["metadatas"][0], documents):
                grouped.setdefault(hit.source, hit)
            if len(grouped) >= k or depth == self.count:
                return list(grouped.values())[:k]
            depth = min(depth * 2, self.count)

    def get(self, ids: list[str]) -> list[ChromaHit]:
        if not ids:
            return []
        result = self.collection.get(ids=ids, include=["metadatas", "documents"])
        hits = {hit.id: hit for hit in _hits(result["ids"], result["metadatas"], result["documents"])}
        if len(hits) != len(set(ids)):
            raise RuntimeError("Some passages are missing from the published Chroma collection.")
        return [hits[identifier] for identifier in ids]

    def passages(self):
        if self.configuration["unit"] != "passage":
            raise ValueError("Build the Chroma passage index before enabling passage BM25.")
        for offset in range(0, self.count, 512):
            result = self.collection.get(limit=512, offset=offset, include=["metadatas", "documents"])
            yield from _hits(result["ids"], result["metadatas"], result["documents"])
