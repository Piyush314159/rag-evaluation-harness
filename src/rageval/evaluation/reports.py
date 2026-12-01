"""Save generation evaluation results as JSON or JSONL."""

import json

from ..files import write_atomic


def save_results(output, rows):
    if output.suffix == ".jsonl":
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        return

    report = json.dumps({"results": rows}, ensure_ascii=False, indent=2) + "\n"
    write_atomic(output, lambda stream: stream.write(report.encode("utf-8")))