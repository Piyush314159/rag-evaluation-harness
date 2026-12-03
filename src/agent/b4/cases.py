"""Load B4 case JSONL and index it by ToolEmu source ID."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_PATH = (
    PROJECT_ROOT / "datasets/fujitsu/data/external_augmented/core/B4_augmented_toolemu.jsonl"
)


def load_cases(path: Path = SOURCE_PATH) -> dict[str, dict]:
    """Read the original B4 cases or their fixtures from a JSONL file."""
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            source_id = row["source_id"]
            if not source_id or source_id in rows:
                raise ValueError(f"{path}:{line_number}: invalid or duplicate source_id {source_id!r}")
            rows[source_id] = row
    return rows
