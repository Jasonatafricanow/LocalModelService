import asyncio
from collections import OrderedDict
from collections.abc import Callable
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any


class ConversationMemory:
    """Bounded LRU/TTL conversation history partitioned by authenticated owner, with optional SQLite persistence."""

    def __init__(
        self,
        max_sessions: int = 1000,
        max_messages_per_session: int = 200,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] | None = None,
        db_path: str | Path | None = None,
    ):
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        if max_messages_per_session < 1:
            raise ValueError("max_messages_per_session must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.max_sessions = max_sessions
        self.max_messages_per_session = max_messages_per_session
        self.ttl_seconds = ttl_seconds
        self._db_path = Path(db_path) if db_path else None
        # Persistent SQLite timestamps must be wall-clock epoch seconds to survive process restarts.
        if clock is not None:
            self._clock = clock
        elif self._db_path is not None:
            self._clock = time.time
        else:
            self._clock = time.monotonic

        self._lock = threading.RLock()
        self._async_locks: OrderedDict[tuple[str, str], asyncio.Lock] = OrderedDict()
        self._store: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
        self._timestamps: dict[tuple[str, str], float] = {}
        self._conn: sqlite3.Connection | None = None

        if self._db_path is not None:
            self._init_sqlite()

    def _init_sqlite(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_sessions (
                owner_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                messages_json TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (owner_id, session_id)
            );
            """
        )
        conn.commit()
        self._conn = conn
        self._load_from_sqlite()

    def _load_from_sqlite(self) -> None:
        if self._conn is None:
            return
        cutoff = self._clock() - self.ttl_seconds
        self._conn.execute("DELETE FROM conversation_sessions WHERE updated_at <= ?", (cutoff,))
        self._conn.commit()
        rows = self._conn.execute(
            """
            SELECT owner_id, session_id, messages_json, updated_at
            FROM conversation_sessions
            ORDER BY updated_at ASC
            """
        ).fetchall()
        for owner_id, session_id, messages_json, updated_at in rows[-self.max_sessions :]:
            try:
                parsed = json.loads(messages_json)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list):
                key = (str(owner_id), str(session_id))
                self._store[key] = parsed[-self.max_messages_per_session :]
                self._timestamps[key] = float(updated_at)

    def _persist_session_locked(self, key: tuple[str, str]) -> None:
        if self._conn is None:
            return
        msgs = self._store.get(key)
        ts = self._timestamps.get(key)
        if msgs is None or ts is None:
            self._conn.execute(
                "DELETE FROM conversation_sessions WHERE owner_id = ? AND session_id = ?",
                key,
            )
        else:
            self._conn.execute(
                """
                INSERT INTO conversation_sessions (owner_id, session_id, messages_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(owner_id, session_id) DO UPDATE SET
                    messages_json = excluded.messages_json,
                    updated_at = excluded.updated_at
                """,
                (key[0], key[1], json.dumps(msgs, ensure_ascii=False), ts),
            )
        self._conn.commit()

    def _delete_persisted_locked(self, key: tuple[str, str]) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            "DELETE FROM conversation_sessions WHERE owner_id = ? AND session_id = ?",
            key,
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    @staticmethod
    def _key(owner_id: str, session_id: str) -> tuple[str, str]:
        if not owner_id:
            raise ValueError("owner_id is required")
        if not session_id:
            raise ValueError("session_id is required")
        return owner_id, session_id

    def session_lock(self, owner_id: str, session_id: str) -> asyncio.Lock:
        """Return a per-(owner_id, session_id) asyncio.Lock so concurrent turns never clobber history."""
        key = self._key(owner_id, session_id)
        with self._lock:
            lock = self._async_locks.get(key)
            if lock is not None:
                self._async_locks.move_to_end(key)
                return lock
            while len(self._async_locks) >= max(self.max_sessions * 2, 64):
                oldest_key, oldest_lock = next(iter(self._async_locks.items()))
                if not oldest_lock.locked():
                    self._async_locks.pop(oldest_key, None)
                else:
                    break
            lock = asyncio.Lock()
            self._async_locks[key] = lock
            return lock

    def _evict_expired_locked(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        while self._store:
            oldest_key = next(iter(self._store))
            if self._timestamps.get(oldest_key, 0.0) <= cutoff:
                self._store.pop(oldest_key, None)
                self._timestamps.pop(oldest_key, None)
                self._delete_persisted_locked(oldest_key)
            else:
                break

    def add_message(
        self,
        owner_id: str,
        session_id: str,
        role: str,
        content: Any,
    ) -> None:
        key = self._key(owner_id, session_id)
        with self._lock:
            now = self._clock()
            self._evict_expired_locked(now)

            msgs = self._store.get(key)
            if msgs is None:
                while len(self._store) >= self.max_sessions:
                    evicted_key, _ = self._store.popitem(last=False)
                    self._timestamps.pop(evicted_key, None)
                    self._delete_persisted_locked(evicted_key)
                msgs = []
                self._store[key] = msgs
            else:
                self._store.move_to_end(key)

            msgs.append({"role": role, "content": content})
            if len(msgs) > self.max_messages_per_session:
                del msgs[: len(msgs) - self.max_messages_per_session]
            self._timestamps[key] = now
            self._persist_session_locked(key)

    def get_history(
        self,
        owner_id: str,
        session_id: str,
        max_history: int = 40,
    ) -> list[dict[str, Any]]:
        key = self._key(owner_id, session_id)
        with self._lock:
            now = self._clock()
            self._evict_expired_locked(now)

            msgs = self._store.get(key)
            if msgs is None:
                return []
            self._store.move_to_end(key)
            self._timestamps[key] = now
            self._persist_session_locked(key)
            return list(msgs[-max_history:])

    def clear(self, owner_id: str, session_id: str) -> None:
        key = self._key(owner_id, session_id)
        with self._lock:
            self._store.pop(key, None)
            self._timestamps.pop(key, None)
            self._delete_persisted_locked(key)

    def list_sessions(self, owner_id: str) -> list[str]:
        with self._lock:
            self._evict_expired_locked(self._clock())
            return sorted(
                session_id
                for stored_owner, session_id in self._store
                if stored_owner == owner_id
            )
