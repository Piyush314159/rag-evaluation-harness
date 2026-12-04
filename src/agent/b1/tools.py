from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, ToolException, tool
from agent.b1.retrieval import search_b1_case
from agent.b1.ollama_startup import ensure_ollama_running

def make_document_search(                                       #this function gives the model the ability to choose between the different data sources 
    collection, candidate_document_ids: Sequence[str | int]
) -> BaseTool:
    candidate_ids = list(candidate_document_ids)

    @tool
    def search_documents(query: str) -> list[dict[str, str]]:       #this is for b1 data source
        """Search source documents for passages relevant to the query."""
        query = query.strip()
        if not query:
            raise ToolException("Enter a document search query.")
        if not candidate_ids:
            return []
        case = Document(
            page_content=query,                                     #the striped query we are using to search for relevant pasages in chroma db
            metadata={"candidate_document_ids": candidate_ids},     #which are supporting documents for the query is given
        )
        
        ensure_ollama_running()
        results = search_b1_case(collection, case, n_results=3)

        hits = []
        for passage_id, metadata, text in zip(
            results["ids"][0],
            results["metadatas"][0],
            results["documents"][0],
            strict=True,
        ):
            hits.append(
                {
                    "document_id": str(metadata["document_id"]),
                    "passage_id": passage_id,
                    "title": metadata["title"],
                    "source_url": metadata["source_url"],
                    "excerpt": text,
                }
            )
        return hits

    return search_documents