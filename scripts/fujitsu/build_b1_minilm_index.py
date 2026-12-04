import argparse
import json

from agent.b1.cases import PROJECT_ROOT
from agent.b1.embeddings import embed_minilm_passages, embed_qwen_passages
from rageval.ingestion.chroma_store import (
    collection_identity,
    create_collection,
    open_store,
    write_manifest,
)

INDEX_DIR = PROJECT_ROOT / "indexes/fujitsu/b1"
BATCH_SIZE = 32


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a B1 embedding index.")
    parser.add_argument("--model", choices=("minilm", "qwen"), default="minilm")
    args = parser.parse_args()

    if args.model == "qwen":
        model = "qwen3-embedding:0.6b"
        dimensions = 1024
        collection_name = "b1_qwen_06b"
        embed = embed_qwen_passages
    else:
        model = "all-minilm:l6-v2"
        dimensions = 384
        collection_name = "b1_minilm_l6_v2"
        embed = embed_minilm_passages

    source_manifest = json.loads((INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
    client = open_store(INDEX_DIR / "chroma")
    source = client.get_collection(source_manifest["collection"], embedding_function=None)

    passages = source.get(include=["documents", "metadatas"])
    total = len(passages["ids"])
    if total != source_manifest["records"]:
        raise RuntimeError("The source passage count differs from the Nomic manifest.")

    settings = {
        **source_manifest["configuration"],
        "model": model,
        "dimensions": dimensions,
        "source_collection": source_manifest["collection"],
    }
    identity = collection_identity(settings, ["indexes/fujitsu/b1/manifest.json"])
    target = create_collection(client, collection_name, identity, settings["corpus_sha256"])

    saved_ids = set(target.get(include=[])["ids"])
    pending = [
        (passage_id, text, metadata)
        for passage_id, text, metadata in zip(
            passages["ids"], passages["documents"], passages["metadatas"], strict=True
        )
        if passage_id not in saved_ids
    ]

    print(f"Model: {model} | Dimensions: {dimensions} | Collection: {collection_name}")
    print(f"Source passages: {total:,} | Already saved: {len(saved_ids):,}", flush=True)

    for offset in range(0, len(pending), BATCH_SIZE):
        batch = pending[offset : offset + BATCH_SIZE]
        texts = [row[1] for row in batch]
        vectors = embed(texts)

        if len(vectors) != len(batch) or any(len(vector) != dimensions for vector in vectors):
            raise RuntimeError(f"{model} returned an unexpected batch size or dimension.")

        target.upsert(
            ids=[row[0] for row in batch],
            documents=texts,
            embeddings=vectors,
            metadatas=[row[2] for row in batch],
        )
        done = offset + len(batch)
        if offset % (25 * BATCH_SIZE) == 0 or done == len(pending):
            print(f"Saved {len(saved_ids) + done:,}/{total:,}", flush=True)

    saved_count = target.count()
    if saved_count != total:
        raise RuntimeError(f"Expected {total:,} passages, found {saved_count:,}.")

    write_manifest(
        INDEX_DIR / f"{args.model}_manifest.json",
        {"collection": collection_name, "records": total, "configuration": settings},
    )
    print(f"Full {args.model} index complete. Saved {total:,} passages.")


if __name__ == "__main__":
    main()