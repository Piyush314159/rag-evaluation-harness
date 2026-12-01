"""Data streaming for dense TechQA ingestion.

Yield bounded groups of file paths in index order with their starting rows.
The index builders load the text for each group as needed.
"""

from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path


def document_batches(
    paths: Iterable[Path], batch_size: int,
) -> Iterator[tuple[int, tuple[Path, ...]]]:
    """Consume one batch at a time and yield its zero-based starting row."""
    if batch_size < 1:
        raise ValueError("Document batch size must be positive.")

    remaining = iter(paths)
    start = 0
    while batch := tuple(islice(remaining, batch_size)):
        yield start, batch
        start += len(batch)
