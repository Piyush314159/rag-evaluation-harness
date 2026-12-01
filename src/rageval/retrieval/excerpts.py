"""Select a query-relevant excerpt from a retrieved document."""

from ..tokenization import TOKEN


MAX_EXCERPT_CHARS = 1600
EXCERPT_OVERLAP = 320


def select_excerpt(text: str, query_terms: set[str]) -> str:
    if len(text) <= MAX_EXCERPT_CHARS:
        return text.strip()
    last_start = len(text) - MAX_EXCERPT_CHARS
    starts = [*range(0, last_start, MAX_EXCERPT_CHARS - EXCERPT_OVERLAP), last_start]
    excerpts = (text[start:start + MAX_EXCERPT_CHARS] for start in starts)
    return max(excerpts, key=lambda excerpt: len(query_terms.intersection(TOKEN.findall(excerpt.casefold())))).strip()
