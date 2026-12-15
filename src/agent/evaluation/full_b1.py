"""Local evidence preparation and case-by-case checkpoints for the full B1 benchmark."""

import json
import sqlite3
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from contextvars import copy_context
from pathlib import Path
from time import perf_counter, sleep

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from agent.b1.cases import B1_PATH, PROJECT_ROOT
from agent.b1.embeddings import embed_nomic_queries
from agent.b1.ollama_startup import ensure_ollama_running
from agent.b1.retrieval import search_b1_case
from agent.b1.tools import format_document_hits
from agent.evaluation.held_out import PILOT_MANIFEST, HeldOutRunner, digest, make_fact_writer, score_b1
from agent.evaluation.runner import B1_INDEX, CaseRunner


def load_cases() -> tuple[dict, dict]:
    manifest = json.loads(PILOT_MANIFEST.read_text(encoding="utf-8"))
    source_hash = digest(B1_PATH)
    if source_hash != manifest["sources"][str(B1_PATH.relative_to(PROJECT_ROOT))]:
        raise ValueError("The B1 source differs from the frozen benchmark manifest")
    cases = {}
    with B1_PATH.open(encoding="utf-8") as source:
        for record in map(json.loads, source):
            key = record["id"]
            if key in cases or type(record["ground_truth_verdict"]) is not bool:
                raise ValueError(f"Invalid or repeated B1 reference: {key}")
            cases[key] = {
                "case_id": key, "question": record["user_query"].strip(),
                "candidate_ids": list(map(str, json.loads(record["document_ids"]))),
                "expected_verdict": record["ground_truth_verdict"],
            }
    expected = {item["case_id"] for group in ("b1_pilot", "b1_held_out") for item in manifest[group]}
    if not expected <= cases.keys():
        raise ValueError("The B1 source is missing a pilot or held-out case")
    identity = {
        "version": "fixed-b1-v1", "source_sha256": source_hash,
        "index_manifest_sha256": digest(B1_INDEX / "manifest.json"),
    }
    return cases, identity


def initialize(db: sqlite3.Connection, identity: dict) -> None:
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS configuration (slot INTEGER PRIMARY KEY CHECK (slot = 1), value TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS evidence (case_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS results (
            case_id TEXT PRIMARY KEY REFERENCES evidence(case_id),
            completed INTEGER NOT NULL, attempts INTEGER NOT NULL, payload TEXT NOT NULL
        )""")
        previous = db.execute("SELECT value FROM configuration WHERE slot = 1").fetchone()
        if previous is None:
            db.execute("INSERT INTO configuration VALUES (1, ?)", (json.dumps(identity),))
        elif json.loads(previous[0]) != identity:
            raise ValueError("The checkpoint belongs to different benchmark inputs or model settings. Choose a new output directory.")


def reuse_evidence(db: sqlite3.Connection, source: Path, retrieval_identity: dict, limit: int | None) -> int:
    saved = {key for key, in db.execute("SELECT case_id FROM evidence")}
    with closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as previous:
        row = previous.execute("SELECT value FROM configuration WHERE slot = 1").fetchone()
        settings = json.loads(row[0]) if row else {}
        if any(settings.get(key) != value for key, value in retrieval_identity.items()):
            raise ValueError("The evidence checkpoint belongs to a different benchmark version, source, or index")
        evidence = [(key, payload) for key, payload in previous.execute("SELECT case_id, payload FROM evidence")
                    if key not in saved][:limit]
    with db:
        db.executemany("INSERT INTO evidence VALUES (?, ?)", evidence)
    return len(evidence)


def prepare_evidence(db: sqlite3.Connection, cases: dict, batch_size: int, limit: int | None) -> None:
    saved = {key for key, in db.execute("SELECT case_id FROM evidence")}
    pending = [case for key, case in cases.items() if key not in saved][:limit]
    if not pending:
        return
    ensure_ollama_running()
    collection = CaseRunner().b1_collection
    manifest = json.loads((B1_INDEX / "manifest.json").read_text(encoding="utf-8"))
    if collection.count() != manifest["records"]:
        raise ValueError("The installed index passage count differs from the manifest")
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        started = perf_counter()
        embeddings = embed_nomic_queries([case["question"] for case in batch])
        embed_ms = (perf_counter() - started) * 1_000 / len(batch)
        with db:
            for case, vector in zip(batch, embeddings, strict=True):
                started = perf_counter()
                scoped = Document(page_content=case["question"], metadata={"candidate_document_ids": case["candidate_ids"]})
                hits = format_document_hits(search_b1_case(collection, scoped, embed_query=lambda _: vector))
                if any(hit["document_id"] not in case["candidate_ids"] for hit in hits):
                    raise ValueError(f"Document returned outside the scope for {case['case_id']}")
                result = {
                    "case_id": case["case_id"], "question": case["question"], "evidence": hits,
                    "retrieval_ms": round(embed_ms + (perf_counter() - started) * 1_000, 2),
                }
                db.execute("INSERT INTO evidence VALUES (?, ?)", (case["case_id"], json.dumps(result)))
        prepared = len(saved) + start + len(batch)
        print(f"Saved evidence for {prepared:,}/{len(cases):,} B1 cases", flush=True)


def pending_cases(db: sqlite3.Connection, cases: dict) -> list[str]:
    remaining = {key for key, in db.execute("""
        SELECT evidence.case_id FROM evidence LEFT JOIN results USING (case_id)
        WHERE results.case_id IS NULL OR results.completed = 0
    """)}
    return [key for key in cases if key in remaining]


def run_answers(
    db: sqlite3.Connection, cases: dict, *, batch_size: int, limit: int | None,
    max_wait: float, report: Callable[[], None], runner: HeldOutRunner | None = None, workers: int = 1,
) -> bool:
    if workers < 1:
        raise ValueError("workers must be positive")
    pending = pending_cases(db, cases)[:limit]
    if not pending:
        return True
    runner = runner or HeldOutRunner(write=make_fact_writer(minimal_evidence=True))

    def answer(case: dict) -> dict:
        try:
            return runner.run(case, "fixed")
        except (OutputParserException, ValidationError) as error:
            return {"case_id": case["case_id"], "mode": "fixed", "response": None,
                    "error": {"stage": "writer", "type": type(error).__name__, "status_code": None}}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(pending), batch_size):
            batch = deque((case_id, 1) for case_id in pending[start:start + batch_size])
            while batch:
                wave = {}
                for _ in range(min(workers, len(batch))):
                    case_id, attempt = batch.popleft()
                    raw = db.execute("SELECT payload FROM evidence WHERE case_id = ?", (case_id,)).fetchone()[0]
                    future = executor.submit(copy_context().run, answer, json.loads(raw))
                    wave[future] = (case_id, attempt)

                stop = False
                retry_delay = 0.0
                retry_cases = []
                for future in as_completed(wave):
                    case_id, attempt = wave[future]
                    row = future.result()
                    error = row["error"]
                    with db:
                        db.execute("""
                            INSERT INTO results (case_id, completed, attempts, payload) VALUES (?, ?, 1, ?)
                            ON CONFLICT (case_id) DO UPDATE SET
                                completed = excluded.completed, attempts = results.attempts + 1, payload = excluded.payload
                        """, (case_id, error is None, json.dumps(row)))
                    status = error.get("status_code") if error else None
                    if status in {401, 403, 503, 504}:
                        print(f"Codex request failed for {case_id}. {error.get('message', '')}", flush=True)
                        stop = True
                    elif status == 429:
                        retry_after = error.get("retry_after")
                        delay = max(1.0, retry_after) if retry_after is not None else None
                        if delay is None or delay > max_wait or attempt == 6:
                            print(f"Codex reached a usage limit at {case_id}.", flush=True)
                            stop = True
                        else:
                            retry_delay = max(retry_delay, delay)
                            retry_cases.append((case_id, attempt + 1))

                # Drain all launched calls before stopping or starting the next wave.
                if stop:
                    print("Checkpoint saved.", flush=True)
                    report()
                    return False
                if retry_cases:
                    print(f"Codex rate limited. Waiting {retry_delay:g} seconds before retrying.", flush=True)
                    sleep(retry_delay)
                    batch.extendleft(reversed(retry_cases))
            complete, errors = db.execute("""
                SELECT COALESCE(SUM(completed), 0), COUNT(*) - COALESCE(SUM(completed), 0) FROM results
            """).fetchone()
            print(f"Completed {complete:,}/{len(cases):,} answers with {errors:,} saved errors", flush=True)
            report()
    return set(pending).isdisjoint(pending_cases(db, cases))


def summarize(db: sqlite3.Connection, cases: dict, identity: dict) -> dict:
    evidence = [json.loads(payload) for payload, in db.execute("SELECT payload FROM evidence")]
    if not evidence:
        return {**identity, "planned": len(cases), "prepared": 0, "completed": 0, "errors": 0}
    rows = [json.loads(payload) for payload, in db.execute("SELECT payload FROM results")]
    empty = {row["case_id"] for row in evidence if not row["evidence"]}
    scored = score_b1(rows, {"cases": evidence}, cases, modes=("fixed",))
    return {
        **identity, "routing_mode": "fixed", "prepared": len(evidence),
        "median_amortized_retrieval_ms": scored["median_retrieval_ms"],
        **scored["modes"]["fixed"],
        "locally_completed_empty_retrievals": sum(row["error"] is None and row["case_id"] in empty for row in rows),
    }
