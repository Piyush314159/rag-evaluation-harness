"""File operations shared by indexes and benchmark reports."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def write_atomic(path, write):
    """Publish a complete file in a single rename."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
