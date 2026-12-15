from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, ToolException, tool
from agent.b1.embeddings import embed_nomic_query
from agent.b1.retrieval import search_b1_case
from agent.b1.ollama_startup import ensure_ollama_running


def format_document_hits(results: dict) -> list[dict[str, str]]:
    return [
        {
            "document_id": str(metadata["document_id"]),
            "passage_id": passage_id,
            "title": metadata["title"],
            "source_url": metadata["source_url"],
            "excerpt": text,
        }
        for passage_id, metadata, text in zip(
            results["ids"][0], results["metadatas"][0], results["documents"][0], strict=True,
        )
    ]


def make_document_search(                                       #this function gives the model the ability to choose between the different data sources 
    collection, candidate_document_ids: Sequence[str | int] | None = None
) -> BaseTool:
    candidate_ids = list(candidate_document_ids) if candidate_document_ids is not None else None

    @tool
    def search_documents(query: str) -> list[dict[str, str]]:       #this is for b1 data source
        """Search source documents for passages relevant to the query."""
        query = query.strip()
        if not query:
            raise ToolException("Enter a document search query.")
        if candidate_ids is None:
            ensure_ollama_running()
            return format_document_hits(collection.query(
                query_embeddings=[embed_nomic_query(query)], n_results=8,
                include=["documents", "metadatas"],
            ))
        if not candidate_ids:
            return []
        case = Document(
            page_content=query,                                     #the striped query we are using to search for relevant pasages in chroma db
            metadata={"candidate_document_ids": candidate_ids},     #which are supporting documents for the query is given
        )
        
        ensure_ollama_running()
        results = search_b1_case(collection, case, n_results=3)
        return format_document_hits(results)

    return search_documents
