from collections import OrderedDict
import time
from typing import Callable


class ConversationMemory:
    """Bounded LRU/TTL in-memory conversation history partitioned by authenticated owner."""

    def __init__(
        self,
        max_sessions: int = 1000,
        max_messages_per_session: int = 200,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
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
        self._clock = clock
        self._store: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
        self._timestamps: dict[tuple[str, str], float] = {}

    @staticmethod
    def _key(owner_id: str, session_id: str) -> tuple[str, str]:
        if not owner_id:
            raise ValueError("owner_id is required")
        if not session_id:
            raise ValueError("session_id is required")
        return owner_id, session_id

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        # OrderedDict is kept in LRU/most-recent-access order, so oldest entries sit at the front.
        while self._store:
            oldest_key = next(iter(self._store))
            if self._timestamps.get(oldest_key, 0.0) <= cutoff:
                self._store.pop(oldest_key, None)
                self._timestamps.pop(oldest_key, None)
            else:
                break

    def add_message(
        self,
        owner_id: str,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        key = self._key(owner_id, session_id)
        now = self._clock()
        self._evict_expired(now)

        msgs = self._store.get(key)
        if msgs is None:
            while len(self._store) >= self.max_sessions:
                evicted_key, _ = self._store.popitem(last=False)
                self._timestamps.pop(evicted_key, None)
            msgs = []
            self._store[key] = msgs
        else:
            self._store.move_to_end(key)

        msgs.append({"role": role, "content": content})
        if len(msgs) > self.max_messages_per_session:
            del msgs[: len(msgs) - self.max_messages_per_session]
        self._timestamps[key] = now

    def get_history(
        self,
        owner_id: str,
        session_id: str,
        max_history: int = 40,
    ) -> list[dict]:
        key = self._key(owner_id, session_id)
        now = self._clock()
        self._evict_expired(now)

        msgs = self._store.get(key)
        if msgs is None:
            return []
        self._store.move_to_end(key)
        self._timestamps[key] = now
        return list(msgs[-max_history:])

    def clear(self, owner_id: str, session_id: str) -> None:
        key = self._key(owner_id, session_id)
        self._store.pop(key, None)
        self._timestamps.pop(key, None)

    def list_sessions(self, owner_id: str) -> list[str]:
        self._evict_expired(self._clock())
        return sorted(
            session_id
            for stored_owner, session_id in self._store
            if stored_owner == owner_id
        )
