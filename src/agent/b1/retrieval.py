import argparse
import json

from langchain_core.documents import Document

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.embeddings import embed_nomic_query
from rageval.ingestion.chroma_store import open_store


def search_b1_case(collection, case: Document, *, embed_query=embed_nomic_query):
    candidate_ids = [
        str(document_id)
        for document_id in case.metadata["candidate_document_ids"]
    ]

    return collection.query(
        query_embeddings=[embed_query(case.page_content)],
        where={"document_id": {"$in": candidate_ids}},
        n_results=3,
        include=["documents", "metadatas"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the saved B1 pilot index.")
    parser.add_argument("case_id")
    args = parser.parse_args()

    case = load_b1_case(B1_PATH, args.case_id)
    index_dir = PROJECT_ROOT / "indexes/fujitsu/b1"
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))

    client = open_store(index_dir / "chroma")
    collection = client.get_collection(manifest["collection"], embedding_function=None)
    results = search_b1_case(collection, case)

    print(f"Case: {args.case_id}")
    print(f"Saved passages: {collection.count()}")

    for passage_id, metadata, text in zip(
        results["ids"][0],
        results["metadatas"][0],
        results["documents"][0],
    ):
        print(f"\n{passage_id} | source {metadata['document_id']} | {metadata['title']}")
        print(text[:200])


if __name__ == "__main__":
    main()