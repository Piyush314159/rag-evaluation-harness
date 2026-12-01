"""Data loader for the TechQA ingestion pipeline.

Find corpus .txt files in a stable order and yield each filename with its
UTF-8 text. The file order associates each dense index row with its source.
"""

from collections.abc import Iterable, Iterator, Mapping
import hashlib
from pathlib import Path


def document_paths(folder: Path) -> list[Path]:
    """Return corpus files in index row order, excluding macOS metadata files."""
    return sorted(
        path for path in folder.rglob("*.txt")
        if path.is_file() and not path.name.startswith("._")
    )


def _update_fingerprint(digest, filename: str, content_hash: bytes) -> None:
    digest.update(filename.encode("utf-8") + b"\x00" + content_hash)


def fingerprint_corpus(paths: Iterable[Path]) -> tuple[str, dict[Path, bytes]]:
    """Fingerprint raw files in index order and record their individual hashes."""
    digest = hashlib.sha256()
    content_hashes = {}
    for path in paths:
        content_hash = hashlib.sha256(path.read_bytes()).digest()
        content_hashes[path] = content_hash
        _update_fingerprint(digest, path.name, content_hash)
    return digest.hexdigest(), content_hashes


def read_documents(
    paths: Iterable[Path], *, digest=None, expected_hashes: Mapping[Path, bytes] | None = None,
) -> Iterator[tuple[str, str]]:
    """Yield filename and text with optional raw-byte hashing and verification."""
    for path in paths:
        data = path.read_bytes()
        if digest is not None or expected_hashes is not None:
            content_hash = hashlib.sha256(data).digest()
            if expected_hashes is not None and content_hash != expected_hashes[path]:
                raise ValueError(f"Corpus file changed during indexing: {path}. Run the builder again.")
            if digest is not None:
                _update_fingerprint(digest, path.name, content_hash)
        yield path.name, data.decode("utf-8", errors="replace")
