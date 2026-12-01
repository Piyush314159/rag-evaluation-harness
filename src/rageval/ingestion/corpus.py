"""Discover and read the text files used by the retrieval indexes."""

from collections.abc import Iterable, Iterator
import hashlib
from pathlib import Path


def document_paths(folder: Path) -> list[Path]:
    """Return corpus files in index row order, excluding macOS metadata files."""
    return sorted(
        path for path in folder.rglob("*.txt")
        if path.is_file() and not path.name.startswith("._")
    )


def read_documents(
    paths: Iterable[Path], *, digest=None
) -> Iterator[tuple[str, str]]:
    """Yield filename and text, optionally updating the benchmark fingerprint."""
    for path in paths:
        data = path.read_bytes()
        if digest is not None:
            digest.update(path.name.encode("utf-8") + b"\x00" + hashlib.sha256(data).digest())
        yield path.name, data.decode("utf-8", errors="replace")
