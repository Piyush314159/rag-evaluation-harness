import argparse
import json

from langchain_core.documents import Document

from agent.b1.cases import B1_PATH, PROJECT_ROOT, load_b1_case
from agent.b1.embeddings import embed_nomic_query
from rageval.ingestion.chroma_store import open_store
from rageval.retrieval.bm25 import BM25


def search_b1_case(
    collection, case: Document, *, embed_query=embed_nomic_query, n_results=3
):
    candidate_ids = [
        str(doc_id) for doc_id in case.metadata["candidate_document_ids"]
    ]
    where = {"document_id": {"$in": candidate_ids}}

    if n_results is None:
        passage_ids = collection.get(where=where, include=[])["ids"]
        n_results = max(1, len(passage_ids))

    return collection.query(
        query_embeddings=[embed_query(case.page_content)],
        where=where,
        n_results=n_results,
        include=["documents", "metadatas"],
    )


def rank_dense_sources(
    collection, case: Document, *, embed_query=embed_nomic_query
) -> dict[str, Document]:
    results = search_b1_case(
        collection, case, embed_query=embed_query, n_results=None
    )

    ranked = {}
    for metadata, text in zip(
        results["metadatas"][0], results["documents"][0], strict=True
    ):
        source_id = metadata["document_id"]
        if source_id not in ranked:
            ranked[source_id] = Document(page_content=text, metadata=metadata)
        if len(ranked) == 10:
            break

    return ranked

def rank_bm25_sources(collection, case: Document) -> dict[str, Document]:
    candidate_ids = [
        str(doc_id) for doc_id in case.metadata["candidate_document_ids"]
    ]
    result = collection.get(
        where={"document_id": {"$in": candidate_ids}},
        include=["documents", "metadatas"],
    )
    if not result["ids"]:
        return {}

    passages = {
        passage_id: Document(page_content=text, metadata=metadata)
        for passage_id, text, metadata in zip(
            result["ids"], result["documents"], result["metadatas"], strict=True
        )
    }
    source_by_passage = {
        passage_id: passage.metadata["document_id"]
        for passage_id, passage in passages.items()
    }

    index = BM25((passage_id, doc.page_content) for passage_id, doc in passages.items())
    hits = index.search_grouped_passages(case.page_content, source_by_passage, k=10)

    return {
        source_by_passage[hit.filename]: passages[hit.filename]
        for hit in hits
    }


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