"""Smart Cache: bounded LRU cache whose budget is expressed in bytes."""

from __future__ import annotations

import pickle
import sys
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Hashable, Optional, Tuple

#: ``(text_hash, pipeline_signature, extractor_id)``
CacheKey = Tuple[str, str, str]


@dataclass
class CacheEntry:
    """A cached value with its accounted size.

    Attributes:
        kind: ``"doc"`` (a ``Doc`` copy), ``"docbin"`` (DocBin bytes) or ``"obj"``
            (an extractor result).
        payload: The cached value.
        size_bytes: Estimated memory footprint used for the budget.
    """

    kind: str
    payload: Any
    size_bytes: int


@dataclass
class CacheStats:
    """Counters exposed by :class:`SmartCache`."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    entries: int = 0
    size_bytes: int = 0
    max_bytes: int = 0


def estimate_size(value: Any) -> int:
    """Estimates the memory footprint of an arbitrary (extractor) value.

    Args:
        value: Any Python object.

    Returns:
        Size in bytes (pickle length, or ``sys.getsizeof`` as fallback).
    """
    if isinstance(value, (bytes, bytearray)):
        return len(value) + 33
    try:
        return len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)) + 64
    except Exception:  # noqa: BLE001 - any unpicklable object
        return sys.getsizeof(value)


class SmartCache:
    """A bounded LRU cache whose limit is expressed in bytes.

    Args:
        max_bytes: Maximum accounted size. ``0`` disables storage.
    """

    def __init__(self, max_bytes: int) -> None:
        self._data: "OrderedDict[Hashable, CacheEntry]" = OrderedDict()
        self._max_bytes = max(0, int(max_bytes))
        self._size = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._data

    @property
    def size_bytes(self) -> int:
        """Current accounted size in bytes."""
        return self._size

    @property
    def max_bytes(self) -> int:
        """Current byte limit."""
        return self._max_bytes

    def get(self, key: Hashable) -> Optional[CacheEntry]:
        """Returns the entry for ``key`` (marking it most recently used) or ``None``."""
        entry = self._data.get(key)
        if entry is None:
            self._misses += 1
            return None
        self._data.move_to_end(key)
        self._hits += 1
        return entry

    def put(self, key: Hashable, entry: CacheEntry) -> bool:
        """Inserts or replaces an entry, evicting LRU items to stay in budget.

        Args:
            key: Cache key.
            entry: Entry to store.

        Returns:
            ``True`` if stored, ``False`` if the entry alone exceeds the budget.
        """
        if entry.size_bytes > self._max_bytes:
            return False
        old = self._data.pop(key, None)
        if old is not None:
            self._size -= old.size_bytes
        self._data[key] = entry
        self._size += entry.size_bytes
        self._evict_to(self._max_bytes)
        return True

    def resize(self, max_bytes: int) -> None:
        """Changes the byte limit, evicting immediately if needed."""
        self._max_bytes = max(0, int(max_bytes))
        self._evict_to(self._max_bytes)

    def _evict_to(self, limit: int) -> None:
        while self._data and self._size > limit:
            _, entry = self._data.popitem(last=False)
            self._size -= entry.size_bytes
            self._evictions += 1

    def clear(self) -> None:
        """Drops every entry."""
        self._data.clear()
        self._size = 0

    def stats(self) -> CacheStats:
        """Returns a snapshot of the cache counters."""
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            entries=len(self._data),
            size_bytes=self._size,
            max_bytes=self._max_bytes,
        )
