"""Disposable cache for independently reviewed amounts in public B1 posts."""

import hashlib
import json
import logging
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agent.workflow.codex import codex_settings
from agent.workflow.schemas import AgentResponse

MAX_ENTRIES = 256
MIN_COSINE = 0.90
POLICY_VERSION = 1
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheKey:
    scope: str
    vector: bytes


def cache_key(fact: str, hint: str, vector: list[float], evidence: list[dict], revision: str) -> CacheKey | None:
    """Fingerprint the entire fresh source set, including text and metadata."""
    doc = hint.partition(":")[0]
    # A full search page might omit conflicting evidence in a longer document.
    if len(evidence) >= 8 or hint not in {row.get("passage_id") for row in evidence} or any(
        str(row.get("document_id")) != doc or not row.get("passage_id", "").startswith(doc + ":")
        for row in evidence
    ):
        return None
    embedding = np.asarray(vector, dtype="<f4")
    norm = np.linalg.norm(embedding)
    if embedding.shape != (768,) or not np.isfinite(norm) or norm == 0:
        return None
    scope = [POLICY_VERSION, revision, codex_settings(), doc, fact,
             sorted(evidence, key=lambda row: row["passage_id"])]
    digest = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    return CacheKey(digest, (embedding / norm).tobytes())


def supported_amount(answer: AgentResponse, evidence: list[dict]) -> bool:
    """Only short, single-value quotes with a matching literal in the cited passage."""
    if answer.outcome != "answer" or len(answer.citations) != 1 or len(answer.message) > 160:
        return False
    amounts = re.findall(r"[$£€]\d+(?:,\d{3})*(?:\.\d+)?", answer.message)
    if len(amounts) != 1:
        return False
    # Exclude extra details, names, personal information and qualified estimates.
    words = answer.message.replace(amounts[0], "", 1).lower().strip().rstrip(".").split()
    if not set(words) <= set(
        "the a an author reported stated quoted mentioned said their was is of for at "
        "bill amount sale purchase retail rental renewal installation delivery entry ticket "
        "price cost fee charge initial first last final original new monthly annual total".split()
    ):
        return False
    amount = re.compile(re.escape(amounts[0]) + r"(?!\d|[.,]\d)")
    return any(row["passage_id"] == answer.citations[0] and amount.search(row["excerpt"])
               for row in evidence)


class AnswerCache:
    def __init__(self, path: Path, revision: str):
        self.path = path
        self.revision = revision

    def lookup(self, key: CacheKey, evidence: list[dict]) -> AgentResponse | None:
        try:
            if not self.path.is_file():
                return None
            with closing(sqlite3.connect(self.path, timeout=0.05)) as db:
                row = db.execute("SELECT vector, response, checksum FROM answers WHERE scope = ?",
                                 (key.scope,)).fetchone()
            if row:
                vector, payload, checksum = row
                if hashlib.sha256(key.scope.encode() + vector + payload.encode()).digest() != checksum:
                    return None
                cosine = np.frombuffer(vector, "<f4") @ np.frombuffer(key.vector, "<f4")
                if MIN_COSINE <= cosine <= 1.00001:
                    answer = AgentResponse.model_validate_json(payload)
                    if supported_amount(answer, evidence):
                        return answer
        except (sqlite3.Error, OSError, TypeError, ValueError, AttributeError):
            logger.warning("Skipping unavailable or invalid answer cache entry")
        return None

    def store(self, key: CacheKey, answer: AgentResponse, evidence: list[dict]) -> None:
        if not supported_amount(answer, evidence):
            return
        try:
            with closing(sqlite3.connect(self.path, timeout=0.05)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS answers (
                    scope TEXT UNIQUE NOT NULL, vector BLOB NOT NULL, response TEXT NOT NULL,
                    checksum BLOB NOT NULL)""")
                payload = answer.model_dump_json()
                checksum = hashlib.sha256(key.scope.encode() + key.vector + payload.encode()).digest()
                db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?)",
                           (key.scope, key.vector, payload, checksum))
                db.execute("DELETE FROM answers WHERE rowid NOT IN "
                           "(SELECT rowid FROM answers ORDER BY rowid DESC LIMIT ?)", (MAX_ENTRIES,))
        except sqlite3.Error:
            logger.warning("Skipping unavailable answer cache write")
