import hashlib
from time import perf_counter

from transformers import AutoTokenizer

from agent.b1.cases import PROJECT_ROOT
from agent.b1.embeddings import embed_nomic_passages
from agent.b1.ingestion import load_documents_by_id, split_passages
from rageval.ingestion.chroma_store import (
    collection_identity,
    create_collection,
    open_store,
    write_manifest,
)

CSV_PATH = PROJECT_ROOT / "datasets/fujitsu/raguard/documents.csv"
INDEX_DIR = PROJECT_ROOT / "indexes/fujitsu/b1"
COLLECTION_NAME = "b1_nomic_v15"
BATCH_SIZE = 32
SETTINGS = {
    "model": "nomic-embed-text:v1.5",
    "tokenizer": "nomic-ai/nomic-embed-text-v1.5",
    "dimensions": 768,
    "chunk_size": 224,
    "chunk_overlap": 32,
}


def main() -> None:
    start = perf_counter()

    with CSV_PATH.open("rb") as file:
        corpus_sha256 = hashlib.file_digest(file, "sha256").hexdigest()

    documents = load_documents_by_id(CSV_PATH)
    usable = [doc for doc in documents.values() if doc.page_content.strip()]
    tokenizer = AutoTokenizer.from_pretrained(SETTINGS["tokenizer"])
    passages = split_passages(usable, tokenizer)
    total = len(passages)

    build_settings = {**SETTINGS, "corpus_sha256": corpus_sha256}
    identity = collection_identity(
        build_settings,
        [CSV_PATH.relative_to(PROJECT_ROOT).as_posix()],
    )
    client = open_store(INDEX_DIR / "chroma")
    collection = create_collection(client, COLLECTION_NAME, identity, corpus_sha256)

    saved_ids = set(collection.get(include=[])["ids"])
    pending = [p for p in passages if p.metadata["passage_id"] not in saved_ids]
    print(f"Prepared {total:,} passages. Already saved: {len(saved_ids):,}.")

    for offset in range(0, len(pending), BATCH_SIZE):
        batch = pending[offset : offset + BATCH_SIZE]
        texts = [passage.page_content for passage in batch]
        vectors = embed_nomic_passages(texts)

        if len(vectors) != len(batch) or any(len(v) != 768 for v in vectors):
            raise RuntimeError("Ollama returned an unexpected batch size or dimension.")

        collection.upsert(
            ids=[passage.metadata["passage_id"] for passage in batch],
            documents=texts,
            embeddings=vectors,
            metadatas=[passage.metadata for passage in batch],
        )

        done = offset + len(batch)
        if offset % (25 * BATCH_SIZE) == 0 or done == len(pending):
            elapsed = (perf_counter() - start) / 60
            print(f"Saved {len(saved_ids) + done:,}/{total:,} | {elapsed:.1f} min")

    if collection.count() != total:
        raise RuntimeError(f"Expected {total:,} saved passages, found {collection.count():,}.")

    write_manifest(
        INDEX_DIR / "manifest.json",
        {
            "collection": COLLECTION_NAME,
            "records": total,
            "configuration": build_settings,
        },
    )
    print(f"Full B1 index complete. Saved {total:,} passages.")


if __name__ == "__main__":
    main()