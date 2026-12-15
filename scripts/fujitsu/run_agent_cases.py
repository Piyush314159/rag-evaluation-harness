import argparse
import json
from pathlib import Path

from agent.evaluation.runner import CaseRunner
from agent.workflow.codex import codex_settings
from agent.workflow.tracing import flush_agent_traces


def main() -> int:
    parser = argparse.ArgumentParser(description="Run case-scoped Fujitsu agent evaluations.")
    parser.add_argument("--b1-case", action="append", default=[], help="B1 record ID. Repeatable.")
    parser.add_argument("--b4-case", action="append", default=[], help="B4 record or ToolEmu source ID. Repeatable.")
    parser.add_argument("--manifest", type=Path, help="Read case IDs from a pilot manifest.")
    parser.add_argument("--subset", choices=("B1", "B4"), help="Run only this subset of the manifest.")
    parser.add_argument("--b1-routing", choices=("model", "fixed"), default="model")
    parser.add_argument("--output", type=Path, required=True, help="Path to a new JSONL report.")
    args = parser.parse_args()

    if args.manifest:
        if args.b1_case or args.b4_case:
            parser.error("choose --manifest or explicit case IDs")
        try:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            subsets = (args.subset,) if args.subset else ("B1", "B4")
            selection = [(subset, [case["case_id"] for case in manifest[f"{subset.lower()}_pilot"]])
                         for subset in subsets]
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"could not load pilot cases: {error}")
    else:
        if args.subset:
            parser.error("--subset requires --manifest")
        selection = [("B1", args.b1_case), ("B4", args.b4_case)]
    if not any(cases for _, cases in selection):
        parser.error("provide --manifest or at least one --b1-case or --b4-case")
    if any(len(cases) != len(set(cases)) for _, cases in selection):
        parser.error("each selected case ID must appear once per subset")

    runner = CaseRunner(b1_routing=args.b1_routing)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    try:
        with args.output.open("x", encoding="utf-8") as report:
            for subset, cases in selection:
                for case_id in cases:
                    row = runner.run(subset, case_id)
                    row["llm"] = codex_settings()
                    report.write(json.dumps(row, ensure_ascii=False) + "\n")
                    report.flush()
                    if row["error"] is not None:
                        failed = True
                    status = (row["response"]["outcome"] if row["error"] is None
                              else f"{row['error']['stage']} error ({row['error']['type']})")
                    print(f"{case_id}: {status}")
    except FileExistsError:
        parser.error(f"report already exists at {args.output}; choose a new output path")
    finally:
        flush_agent_traces()
    print(f"Saved {args.output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
