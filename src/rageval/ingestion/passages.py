"""Chunker for the TechQA BM25 passage experiment.

Split documents into windows of up to 256 tokens with 64 tokens of overlap.
The BGE and Qwen dense indexes use one vector per source document.
"""

from collections.abc import Iterator

from ..tokenization import TOKEN


PASSAGE_TOKENS = 256
OVERLAP_TOKENS = 64


def document_passages(text: str) -> Iterator[str]:
    tokens = TOKEN.findall(text.casefold())
    stride = PASSAGE_TOKENS - OVERLAP_TOKENS
    for start in range(0, max(1, len(tokens) - OVERLAP_TOKENS), stride):
        yield " ".join(tokens[start:start + PASSAGE_TOKENS])
