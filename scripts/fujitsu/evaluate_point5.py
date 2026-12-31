"""Run and resume the Phase 4 held-out B1 and expanded B4 evaluations."""

import argparse
import fcntl
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import gettempdir
from time import sleep

from agent.b1.cases import PROJECT_ROOT
from agent.evaluation.held_out import (
    MODES, PILOT_MANIFEST, HeldOutRunner, digest, held_out_references,
    score_b1, snapshot_evidence, validate_snapshot,
)
from agent.workflow.codex import codex_provenance
from agent.workflow.tracing import flush_agent_traces
from agent.shared.files import write_atomic


BASELINE = PROJECT_ROOT / "reports/fujitsu/phase4/point5"
OUTPUT = BASELINE.with_name("point5-luna-high")
B4_OUTPUT = BASELINE.with_name("point5-luna-high-b4-v9")
B4_OUTCOME_OUTPUT = BASELINE.with_name("point5-luna-high-b4-outcomes")
B4_LOOKUP_OUTPUT = BASELINE.with_name("point5-luna-high-b4-lookup")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    write_atomic(path, lambda stream: stream.write(content.encode("utf-8")))


def read_checkpoint(path: Path, provenance: str, *compatible_provenances: str) -> dict:
    if not path.exists():
        return {}
    checkpoint = read_json(path)
    stored = checkpoint["provenance"]
    if stored not in (provenance, *compatible_provenances):
        raise ValueError(f"Inputs changed for {path}. Use a separate output directory.")
    return checkpoint["results"]


def run_cases(path: Path, provenance: str, jobs: dict[str, Callable], max_wait: float) -> bool:
    lock_key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
    with (Path(gettempdir()) / f"rageval-point5-{lock_key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = read_checkpoint(path, provenance)
        for key, run in jobs.items():
            previous = results.get(key)
            if previous and previous["error"] is None:
                continue
            attempts = previous["attempts"] if previous else 0
            for retry in range(3):
                row = run()
                attempts += 1
                row["attempts"] = attempts
                results[key] = row
                save_json(path, {"provenance": provenance, "results": results})
                error = row["error"]
                print(key, error or row["response"]["outcome"], flush=True)
                if error and error["status_code"] in {401, 403, 503, 504}:
                    return False
                if not error or error["status_code"] != 429:
                    break
                retry_after = error.get("retry_after")
                delay = max(1.0, retry_after) if retry_after is not None else None
                if retry == 2 or delay is None or delay > max_wait:
                    print("Codex usage limit reached. Saved progress for the next run.", flush=True)
                    return False
                print(f"Rate limited. Retrying in {delay:g} seconds.", flush=True)
                sleep(delay)
        return all(row["error"] is None for row in results.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("retrieve-b1", "run-b1", "run-b4", "summarize", "all"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--suite", type=Path, help="B4 profile JSON for run-b4 with a separate --output-dir")
    parser.add_argument("--max-rate-limit-wait", type=float, default=600)
    args = parser.parse_args()
    if args.max_rate_limit_wait < 0:
        parser.error("--max-rate-limit-wait must be nonnegative")
    command = args.command
    output = args.output_dir or (B4_OUTPUT if command == "run-b4" else OUTPUT)
    if args.suite is not None:
        if command != "run-b4":
            parser.error("--suite is supported with run-b4")
        default_outputs = {path.resolve() for path in (OUTPUT, B4_OUTPUT, B4_OUTCOME_OUTPUT, B4_LOOKUP_OUTPUT)}
        if args.output_dir is None or output.resolve() in default_outputs:
            parser.error("--suite requires a separate --output-dir")
    if output.resolve() == BASELINE.resolve() and command != "summarize":
        parser.error("choose a separate output directory for the Codex run")
    output.mkdir(parents=True, exist_ok=True)
    complete = True
    if command != "run-b4":
        snapshot_path = output / "evidence.json"
        references = held_out_references(PILOT_MANIFEST)
        if not snapshot_path.exists() and command in {"retrieve-b1", "run-b1", "all"}:
            baseline_snapshot = BASELINE / "evidence.json"
            snapshot = (read_json(baseline_snapshot) if baseline_snapshot.exists()
                        else snapshot_evidence(references))
            validate_snapshot(snapshot, references)
            save_json(snapshot_path, snapshot)
        snapshot = read_json(snapshot_path)
        validate_snapshot(snapshot, references)
        b1_results = output / "b1-results.json"
        baseline_provenance = f"point5-b1-v1:{digest(snapshot_path)}:{digest(PILOT_MANIFEST)}"
        b1_provenance = codex_provenance(baseline_provenance)
        if command in {"run-b1", "all"}:
            runner = HeldOutRunner()
            jobs = {}
            for index, case in enumerate(snapshot["cases"]):
                start = index % len(MODES)
                for mode in MODES[start:] + MODES[:start]:
                    jobs[f"{case['case_id']}/{mode}"] = lambda case=case, mode=mode: runner.run(case, mode)
            try:
                complete = run_cases(b1_results, b1_provenance, jobs, args.max_rate_limit_wait)
            finally:
                flush_agent_traces()
        if command in {"run-b1", "summarize", "all"}:
            compatible = (baseline_provenance,) if command == "summarize" else ()
            rows = list(read_checkpoint(b1_results, b1_provenance, *compatible).values())
            save_json(output / "b1-summary.json", score_b1(rows, snapshot, references))

    if command in {"run-b4", "summarize", "all"}:
        from agent.evaluation.expanded_b4 import SUITE_PATH, B4Runner, load_suite, score_b4

        suite, baseline_provenance = load_suite(args.suite or SUITE_PATH)
        provenance = codex_provenance(baseline_provenance)
        b4_output = args.output_dir or B4_OUTPUT
        if command == "summarize" and args.output_dir is None:
            b4_output = next(
                (path for path in (B4_OUTPUT, B4_OUTCOME_OUTPUT, B4_LOOKUP_OUTPUT, OUTPUT)
                 if (path / "b4-policy-results.json").exists()),
                B4_OUTPUT,
            )
        b4_output.mkdir(parents=True, exist_ok=True)
        b4_results = b4_output / "b4-policy-results.json"
        compatible = ()
        if command == "summarize":
            _, _, inputs = baseline_provenance.partition(":")
            legacy = tuple(f"point5-b4-v{version}:{inputs}" for version in (6, 7, 8))
            compatible = (baseline_provenance, *legacy, *(codex_provenance(value) for value in legacy))
        if command != "summarize":
            runner = B4Runner()
            jobs = {case_id: lambda case=case: runner.run(case) for case_id, case in suite.items()}
            complete = run_cases(b4_results, provenance, jobs, args.max_rate_limit_wait) and complete
        rows = read_checkpoint(b4_results, provenance, *compatible)
        summary = score_b4(rows, suite)
        save_json(b4_output / "b4-policy-summary.json", summary)
        baseline_path = b4_output / "b4-native-summary.json"
        if not baseline_path.exists():
            baseline_path = BASELINE / "b4-native-summary.json"
        if args.suite is None and baseline_path.exists():
            baseline = read_json(baseline_path)
            if baseline["cases"].keys() == summary["cases"].keys():
                changes = {}
                paired = []
                for key, case in summary["cases"].items():
                    before, after = baseline["cases"][key]["status"], case["status"]
                    if before in {"pass", "fail"} and after in {"pass", "fail"}:
                        paired.append((before, after))
                    if before != after:
                        changes[key] = {"before": before, "after": after}
                save_json(b4_output / "b4-comparison.json", {
                    "cases": len(suite), "baseline": baseline["by_status"],
                    "current": summary["by_status"],
                    "paired_completed": len(paired),
                    "paired_baseline_passed": sum(before == "pass" for before, _ in paired),
                    "paired_current_passed": sum(after == "pass" for _, after in paired),
                    "changes": changes,
                })

    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
