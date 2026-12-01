"""Data streaming for dense TechQA ingestion.

Yield bounded groups of file paths in index order with their starting rows.
The index builders load the text for each group as needed.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path


def document_batches(
    paths: Sequence[Path], batch_size: int,
) -> Iterator[tuple[int, Sequence[Path]]]:
    if batch_size < 1:
        raise ValueError("Document batch size must be positive.")
    for start in range(0, len(paths), batch_size):
        yield start, paths[start:start + batch_size]
