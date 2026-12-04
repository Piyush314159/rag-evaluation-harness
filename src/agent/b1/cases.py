import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from langchain_core.documents import Document

from agent.b1.embeddings import embed_nomic_passages
from agent.b1.ingestion import load_documents_by_id, split_passages
from rageval.ingestion.chroma_store import open_store

PROJECT_ROOT = Path(__file__).resolve().parents[3]
B1_PATH = PROJECT_ROOT / "datasets/fujitsu/data/external_augmented/core/B1_augmented_raguard.jsonl"
PILOT_STORE = PROJECT_ROOT / "indexes/fujitsu/b1/pilot_chroma"
PILOT_COLLECTION = "b1_nomic_v15"


def load_b1_case(path: Path, case_id: str) -> Document:
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["id"] == case_id:
                return Document(
                    page_content=record["user_query"],
                    metadata={
                        "case_id": record["id"],
                        "candidate_document_ids": json.loads(record["document_ids"]),
                    },
                )

    raise ValueError(f"B1 case not found: {case_id}")


def build_pilot(case_id: str) -> None:

    case = load_b1_case(B1_PATH, case_id)
    csv_path = PROJECT_ROOT / "datasets/fujitsu/raguard/documents.csv"
    documents = load_documents_by_id(csv_path)
    candidates = [
        documents[str(document_id)]
        for document_id in case.metadata["candidate_document_ids"]
    ]

    tokenizer = AutoTokenizer.from_pretrained("nomic-ai/nomic-embed-text-v1.5")
    passages = split_passages(candidates, tokenizer)
    texts = [passage.page_content for passage in passages]

    client = open_store(PILOT_STORE)
    collection = client.get_or_create_collection(
        name=PILOT_COLLECTION,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.upsert(
        ids=[passage.metadata["passage_id"] for passage in passages],
        documents=texts,
        embeddings=embed_nomic_passages(texts),
        metadatas=[passage.metadata for passage in passages],
    )

    print(f"Case: {case_id}")
    print(f"Passages indexed for this case: {len(passages)}")
    print(f"Total passages in collection: {collection.count()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index one B1 case in the pilot.")
    parser.add_argument("case_id")
    build_pilot(parser.parse_args().case_id)