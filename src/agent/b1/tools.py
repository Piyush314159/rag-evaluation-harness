import re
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


def cited_document(collection, citations: list[str]) -> str | None:
    """Accept only existing passage IDs from one indexed B1 document."""
    if not citations or not all(re.fullmatch(r"[0-9]+:[0-9]+", key) for key in citations):
        return None
    documents = {key.split(":")[0] for key in citations}
    if len(documents) != 1:
        return None
    document = documents.pop()
    keys = set(citations)
    rows = collection.get(ids=sorted(keys), include=["metadatas"])
    if set(rows["ids"]) == keys and all(str(m.get("document_id")) == document for m in rows["metadatas"]):
        return document
    return None


# Only single-clause questions about a reported amount can bypass routing.
_AMOUNT = (
    r"(?:(?:first|last|initial|final|original|new|monthly|annual|average|total|quoted|reported) )?"
    r"(?:(?:sale|purchase|retail|rental|renewal|installation|delivery|entry|ticket|bill) )?"
    r"(?:amount|price|cost|fee|charge|bill|rate|total)"
)
_TITLE_QUESTIONS = (
    rf"what (?P<fact>{_AMOUNT}) did the author of (?P<title>.+) (?:report|mention|quote|state)",
    rf"did the author of (?P<title>.+) say (?:their|the) {_AMOUNT} was [$£€]?[0-9]+(?:[.,][0-9]+)*%?",
    rf"according to (?P<title>.+), what was the (?P<fact>{_AMOUNT})",
    rf"what was the (?P<fact>{_AMOUNT}) in (?P<title>.+)",
)


def title_question(question: str) -> re.Match | None:
    for pattern in _TITLE_QUESTIONS:
        match = re.fullmatch(pattern, question.removesuffix("?"), re.IGNORECASE)
        if match:
            return match
    return None


def cacheable_fact(question: str) -> str | None:
    """Keep all qualifiers. Exclude proposed values and generic amounts."""
    match = title_question(question)
    fact = match and match.groupdict().get("fact")
    if fact and re.search(
        r"(?:bill amount|(?:sale|purchase|retail|rental|renewal|installation|delivery|entry|ticket) "
        r"(?:price|cost|fee|charge))$", fact.lower(),
    ):
        return fact.lower()
    return None


def query_embedding(query: str) -> list[float]:
    ensure_ollama_running()
    return embed_nomic_query(query)


class AmbiguousTitle(ValueError):
    """A short phrase identifies multiple B1 documents."""


def short_title_phrase(question: str) -> str | None:
    """Require a self-contained amount question with at least two identifying words."""
    match = re.fullmatch(
        r"(?:what|how much) (?:was|is) the ((?:[a-z]+ ){2,5}(?:bill|price|fee|cost|charge))\??",
        " ".join(question.casefold().split()),
    )
    if not match or title_question(question):
        return None
    phrase = match[1]
    if set(phrase.split()) & {
        "my", "our", "your", "their", "his", "her", "its", "this", "that", "other",
        "and", "or", "vs", "record", "account", "inventory", "sku", "private", "personal",
    }:
        return None
    return phrase


def make_title_resolver(collection, record_titles: Sequence[str] = ()):
    """Return one indexed passage as a document hint, never as answer evidence."""
    def normalize(text):
        return text.strip().strip('“”"').rstrip("?.!").casefold()

    titles = {}
    rows = collection.get(include=["metadatas"])
    for key, metadata in zip(rows["ids"], rows["metadatas"], strict=True):
        title = normalize(metadata["title"])
        previous = titles.setdefault(title, key)
        if previous and previous.partition(":")[0] != key.partition(":")[0]:
            titles[title] = None

    def resolve(question: str) -> str | None:
        match = title_question(question)
        if match:
            title = normalize(match["title"])
            if len(title.split()) >= 3:
                return titles.get(title)
        phrase = short_title_phrase(question)
        if not phrase:
            return None
        subject = phrase.rsplit(" ", 1)[0]
        if any(subject in name.casefold() or name.casefold() in subject for name in record_titles if name):
            return None
        # A duplicate title maps to None even when there is only one title string.
        pattern = re.compile(r"\b" + re.escape(phrase) + r"\b")
        matches = [key for title, key in titles.items() if pattern.search(title)]
        if len(matches) > 1 or matches == [None]:
            raise AmbiguousTitle(phrase)
        return matches[0] if matches else None

    return resolve


def make_document_search(                                       #this function gives the model the ability to choose between the different data sources 
    collection, candidate_document_ids: Sequence[str | int] | None = None
) -> BaseTool:
    candidate_ids = list(candidate_document_ids) if candidate_document_ids is not None else None

    @tool
    def search_documents(query: str, citations: list[str] | None = None,
                         query_vector: list[float] | None = None) -> list[dict[str, str]]:
        """Search source documents for passages relevant to the query."""
        query = query.strip()
        if not query:
            raise ToolException("Enter a document search query.")
        if candidate_ids is None:
            document = cited_document(collection, citations) if citations else None
            return format_document_hits(collection.query(
                where={"document_id": document} if document else None,
                query_embeddings=[query_vector or query_embedding(query)], n_results=8,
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
