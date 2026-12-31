"""Prepare the full B1 evidence set and resume fixed-route answer evaluation."""

import argparse
import fcntl
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import gettempdir

from agent.b1.cases import PROJECT_ROOT
from agent.evaluation.full_b1 import initialize, load_cases, prepare_evidence, reuse_evidence, run_answers, summarize
from agent.workflow.codex import codex_settings
from agent.workflow.tracing import flush_agent_traces
from agent.shared.files import write_atomic


OUTPUT = PROJECT_ROOT / "reports/fujitsu/phase4/b1-full-luna-high"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "summarize"))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent Codex requests during the answer stage.")
    parser.add_argument("--limit", type=int, help="Process at most this many new cases in the requested stage.")
    parser.add_argument("--reuse-evidence", type=Path, help="Copy only retrieved evidence from a matching SQLite checkpoint.")
    parser.add_argument("--max-rate-limit-wait", type=float, default=120)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size, workers, and limit must be positive")
    if args.max_rate_limit_wait < 0:
        parser.error("maximum rate-limit wait must be nonnegative")
    if args.reuse_evidence and args.command != "prepare":
        parser.error("--reuse-evidence requires prepare")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "checkpoint.sqlite3"
    key = hashlib.sha256(str(checkpoint.resolve()).encode()).hexdigest()
    lock_path = Path(gettempdir()) / f"rageval-b1-full-{key}.lock"
    with lock_path.open("a") as lock, closing(sqlite3.connect(checkpoint)) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("PRAGMA foreign_keys = ON")
        cases, retrieval_identity = load_cases()
        identity = {**retrieval_identity, "answers": codex_settings()}
        initialize(db, identity)

        def report() -> dict:
            summary = summarize(db, cases, identity)
            payload = json.dumps(summary, indent=2) + "\n"
            write_atomic(args.output_dir / "summary.json", lambda stream: stream.write(payload.encode("utf-8")))
            return summary

        ok = True
        try:
            if args.command == "prepare":
                copied = 0
                if args.reuse_evidence:
                    copied = reuse_evidence(db, args.reuse_evidence, retrieval_identity, args.limit)
                    print(f"Copied {copied:,} saved evidence rows.")
                remaining = None if args.limit is None else args.limit - copied
                prepare_evidence(db, cases, args.batch_size, remaining)
            elif args.command == "run":
                if db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0] != len(cases):
                    parser.error("run the prepare stage before starting provider requests")
                ok = run_answers(db, cases, batch_size=args.batch_size, limit=args.limit,
                                 max_wait=args.max_rate_limit_wait, report=report, workers=args.workers)
        finally:
            summary = report()
            flush_agent_traces()
        print(json.dumps(summary, indent=2))
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
