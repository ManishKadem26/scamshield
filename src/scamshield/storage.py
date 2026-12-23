"""SQLite storage. By default it holds hashes and verdicts, never message text."""

import hashlib
import hmac
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .checker import Result
from .text import normalise, redact

_SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    channel TEXT NOT NULL,
    user_hash TEXT,
    message_hash TEXT NOT NULL,
    verdict TEXT NOT NULL,
    score REAL NOT NULL,
    rules TEXT NOT NULL,
    model_version TEXT NOT NULL,
    feedback INTEGER CHECK (feedback IN (0, 1))
);
CREATE INDEX IF NOT EXISTS checks_user ON checks (user_hash);
CREATE TABLE IF NOT EXISTS donations (
    check_id TEXT PRIMARY KEY REFERENCES checks (id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    redacted_text TEXT NOT NULL
);
"""


class Storage:
    def __init__(self, path: Path, hash_key: bytes):
        self._path, self._key = path, hash_key
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode = WAL")  # the API and the bot share this file
            db.executescript(_SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def hash(self, value: str) -> str:
        """Keyed hash. A plain SHA-256 of a Telegram id could be reversed by trying every id."""
        return hmac.new(self._key, value.encode(), hashlib.sha256).hexdigest()[:32]

    def _user(self, user_id: int | None) -> str | None:
        return None if user_id is None else self.hash(f"user:{user_id}")

    def record(self, text: str, result: Result, channel: str, user_id: int | None = None) -> str:
        check_id = uuid.uuid4().hex
        with self._db() as db:
            db.execute(
                "INSERT INTO checks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    check_id,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    channel,
                    self._user(user_id),
                    self.hash("msg:" + normalise(text).casefold()),
                    result.verdict,
                    round(result.score, 4),
                    json.dumps([h.rule for h in result.hits]),
                    result.model_version,
                ),
            )
        return check_id

    def feedback(self, check_id: str, correct: bool, user_id: int | None = None) -> bool:
        """Save feedback. Only the user who made the check may rate it."""
        with self._db() as db:
            cur = db.execute(
                "UPDATE checks SET feedback = ? WHERE id = ? AND user_hash IS ?",
                (int(correct), check_id, self._user(user_id)),
            )
            return cur.rowcount == 1

    def donate(self, check_id: str, text: str, user_id: int) -> bool:
        with self._db() as db:
            row = db.execute(
                "SELECT message_hash FROM checks WHERE id = ? AND user_hash = ?",
                (check_id, self._user(user_id)),
            ).fetchone()
            if not row or row["message_hash"] != self.hash("msg:" + normalise(text).casefold()):
                return False
            db.execute(
                "INSERT OR IGNORE INTO donations VALUES (?, ?, ?)",
                (check_id, datetime.now(UTC).isoformat(timespec="seconds"), redact(text)),
            )
            return True

    def forget(self, user_id: int) -> int:
        with self._db() as db:
            return db.execute(
                "DELETE FROM checks WHERE user_hash = ?", (self._user(user_id),)
            ).rowcount

    def stats(self) -> dict:
        with self._db() as db:
            total = db.execute(
                "SELECT COUNT(*) checks, COUNT(DISTINCT user_hash) users, COUNT(feedback) rated,"
                " COALESCE(SUM(feedback), 0) correct FROM checks"
            ).fetchone()
            verdicts = dict(
                db.execute("SELECT verdict, COUNT(*) FROM checks GROUP BY verdict").fetchall()
            )
            donations = db.execute("SELECT COUNT(*) FROM donations").fetchone()[0]
        return {
            "messages_checked": total["checks"],
            "unique_telegram_users": total["users"],
            "verdicts": {v: verdicts.get(v, 0) for v in ("SAFE", "SUSPICIOUS", "LIKELY_SCAM")},
            "feedback_count": total["rated"],
            "user_reported_accuracy": total["correct"] / total["rated"] if total["rated"] else None,
            "donated_messages": donations,
        }
