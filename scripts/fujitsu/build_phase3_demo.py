import json

from agent.b1.cases import PROJECT_ROOT
from agent.b1.embeddings import embed_nomic_passages
from agent.b1.ollama_startup import ensure_ollama_running
from agent.b1.tools import make_document_search
from rageval.ingestion.chroma_store import open_store


def main() -> None:
    config_path = PROJECT_ROOT / "configs/fujitsu/phase3_demos.json"
    demo = json.loads(config_path.read_text(encoding="utf-8"))["combined"]
    document = demo["document"]
    document_id = document["document_id"]
    passage_id = f"{document_id}:0"
    text = document["text"]

    ensure_ollama_running()
    client = open_store(PROJECT_ROOT / "indexes/fujitsu/phase3_demo/chroma")
    collection = client.get_or_create_collection(
        demo["collection"],
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.upsert(
        ids=[passage_id],
        documents=[text],
        embeddings=embed_nomic_passages([text]),
        metadatas=[{
            "document_id": document_id,
            "passage_id": passage_id,
            "title": document["title"],
            "source_url": document["source_url"],
        }],
    )

    search = make_document_search(collection, [document_id])
    hits = search.invoke({"query": demo["question"]})
    if not hits or hits[0]["passage_id"] != passage_id:
        raise RuntimeError("B1 did not retrieve the demo policy passage.")

    print(f"Retrieved {hits[0]['passage_id']}")
    print(hits[0]["excerpt"])


if __name__ == "__main__":
    main()