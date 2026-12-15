import argparse
import json
from pathlib import Path

from agent.evaluation.grounding import EvidenceCheckedWriter
from agent.workflow.codex import codex_settings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = PROJECT_ROOT / "reports/fujitsu/phase4/pilot-fixed-routing-v1.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay the B1 writer with an evidence check.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--case-id", action="append", default=[], help="B1 case ID. Repeatable.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.report.open(encoding="utf-8") as report:
        rows = [json.loads(line) for line in report if line.strip()]
    cases = [row for row in rows if row["subset"] == "B1"
             and (not args.case_id or row["case_id"] in args.case_id)]
    case_ids = {row["case_id"] for row in cases}
    if not cases or len(case_ids) != len(cases) or set(args.case_id) - case_ids:
        parser.error("provide a report with unique B1 rows and valid case IDs")
    if any(row["error"] or not row["evidence"] for row in cases):
        parser.error("selected B1 cases need completed retrieval rows with saved passages")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    try:
        with args.output.open("x", encoding="utf-8") as report:
            writer = EvidenceCheckedWriter()
            for case in cases:
                row = writer.replay(case)
                row["writer"] = codex_settings()
                report.write(json.dumps(row, ensure_ascii=False) + "\n")
                report.flush()
                if row["error"]:
                    failed = True
                    print(f"{case['case_id']}: {row['error']}")
                    if row["error"]["status_code"] in {401, 403, 429, 503, 504}:
                        print("Codex is unavailable. Saved the completed rows.")
                        break
                else:
                    print(f"{case['case_id']}: {row['response']['outcome']}")
    except FileExistsError:
        parser.error(f"report already exists at {args.output}")
    print(f"Saved {args.output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
