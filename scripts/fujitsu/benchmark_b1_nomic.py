import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import argparse

from transformers import AutoTokenizer

from agent.b1.cases import PROJECT_ROOT
from agent.b1.embeddings import embed_nomic_passages
from agent.b1.ingestion import load_documents_by_id, split_passages
from rageval.ingestion.chroma_store import open_store
from agent.b1.embeddings import (
    embed_minilm_passages,
    embed_nomic_passages,
    embed_qwen_passages,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark B1 embeddings.")
    parser.add_argument("--model", choices=("nomic", "minilm", "qwen"), default="nomic")
    args = parser.parse_args()

    embedders = {
        "nomic": embed_nomic_passages,
        "minilm": embed_minilm_passages,
        "qwen": embed_qwen_passages,
    }
    embed = embedders[args.model]

    start = perf_counter()
    csv_path = PROJECT_ROOT / "datasets/fujitsu/raguard/documents.csv"
    documents = load_documents_by_id(csv_path)
    usable = [doc for doc in documents.values() if doc.page_content.strip()]
    tokenizer = AutoTokenizer.from_pretrained("nomic-ai/nomic-embed-text-v1.5")
    passages = split_passages(usable, tokenizer)
    preparation_seconds = perf_counter() - start

    print(f"Prepared {len(passages):,} passages in {preparation_seconds:.1f}s")
    sample = random.Random(42).sample(passages, 500)

    start = perf_counter()
    warmup = embed([sample[0].page_content])
    warmup_seconds = perf_counter() - start
    print(f"Model: {args.model} | Vector dimensions: {len(warmup[0])}")

    with TemporaryDirectory(prefix="b1-nomic-benchmark-") as directory:
        client = open_store(Path(directory))
        collection = client.create_collection(
            name="b1_nomic_benchmark",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

        start = perf_counter()
        for offset in range(0, len(sample), 32):
            batch = sample[offset : offset + 32]
            texts = [passage.page_content for passage in batch]
            collection.upsert(
                ids=[passage.metadata["passage_id"] for passage in batch],
                documents=texts,
                embeddings=embed(texts),
                metadatas=[passage.metadata for passage in batch],
            )
        sample_seconds = perf_counter() - start
        saved_count = collection.count()

    rate = saved_count / sample_seconds
    projected_minutes = (
        preparation_seconds + warmup_seconds + len(passages) / rate
    ) / 60

    print(f"Saved {saved_count} passages in {sample_seconds:.1f}s")
    print(f"Throughput: {rate:.1f} passages/s")
    print(f"Projected full build: {projected_minutes:.1f} minutes")


if __name__ == "__main__":
    main()