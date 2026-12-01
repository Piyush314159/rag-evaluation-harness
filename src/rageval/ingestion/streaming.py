"""Stream bounded batches of file paths or prepared passage records."""

from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar


T = TypeVar("T")


def document_batches(
    records: Iterable[T], batch_size: int,
) -> Iterator[tuple[int, tuple[T, ...]]]:
    """Consume one batch at a time and yield its zero-based starting row."""
    if batch_size < 1:
        raise ValueError("Document batch size must be positive.")

    remaining = iter(records)
    start = 0
    while batch := tuple(islice(remaining, batch_size)):
        yield start, batch
        start += len(batch)
