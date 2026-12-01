"""Split documents for shared retrieval and for the legacy BM25 benchmark."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..tokenization import TOKEN


PASSAGE_TOKENS = 256
OVERLAP_TOKENS = 64
PASSAGE_CHARS = 1200
OVERLAP_CHARS = 240


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    start: int
    end: int

    @property
    def id(self) -> str:
        return f"{self.source}#{self.start}"

    @property
    def filename(self) -> str:
        return PurePosixPath(self.source).name


def text_passages(source: str, text: str) -> Iterator[Passage]:
    """Yield overlapping slices with offsets into the cleaned source text."""
    start = 0
    while start < len(text):
        end = min(start + PASSAGE_CHARS, len(text))
        if end < len(text):
            # Prefer a newline or space near the end of the window.
            near_end = end - OVERLAP_CHARS // 2
            boundary = max(text.rfind("\n", near_end, end), text.rfind(" ", near_end, end))
            if boundary >= 0:
                end = boundary + 1

        passage = text[start:end]
        if passage.strip():
            yield Passage(source, passage, start, end)
        if end == len(text):
            break
        start = end - OVERLAP_CHARS


def document_passages(text: str) -> Iterator[str]:
    """Yield the normalized token windows used by the original BM25 benchmark."""
    tokens = TOKEN.findall(text.casefold())
    stride = PASSAGE_TOKENS - OVERLAP_TOKENS
    for start in range(0, max(1, len(tokens) - OVERLAP_TOKENS), stride):
        yield " ".join(tokens[start:start + PASSAGE_TOKENS])
