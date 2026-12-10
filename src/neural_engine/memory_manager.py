"""Memory Manager: RAM monitoring and Smart Cache budget enforcement."""

from __future__ import annotations

import logging
from typing import Optional

import psutil

from .smart_cache import CacheEntry, CacheKey, CacheStats, SmartCache, estimate_size

__all__ = ["MemoryManager", "CacheEntry", "CacheKey", "CacheStats", "SmartCache", "estimate_size"]

logger = logging.getLogger(__name__)

_MB = 1024 * 1024


class MemoryManager:
    """Owns the Smart Cache and reacts to RAM pressure.

    The cache budget is a share of the mode's RAM budget. Before every
    ``process()`` call :meth:`enforce` checks the free RAM: below the soft floor
    the cache is halved, below the hard floor it is cleared.

    Args:
        cache_budget_mb: Cache limit in MB (``0`` disables caching).
        min_free_ram_mb: Soft floor of free RAM; below it the cache shrinks.
    """

    def __init__(self, cache_budget_mb: float, min_free_ram_mb: float) -> None:
        self.cache_budget_bytes = int(max(0.0, cache_budget_mb) * _MB)
        self.min_free_ram_mb = max(0.0, min_free_ram_mb)
        self.cache = SmartCache(self.cache_budget_bytes)

    @staticmethod
    def available_ram_mb() -> float:
        """Returns the currently available system RAM in MB."""
        return psutil.virtual_memory().available / _MB

    def enforce(self, available_mb: Optional[float] = None) -> str:
        """Shrinks or clears the cache under RAM pressure.

        Args:
            available_mb: Override for the measured free RAM (for testing).

        Returns:
            ``"ok"``, ``"shrunk"`` or ``"cleared"``.
        """
        free = self.available_ram_mb() if available_mb is None else available_mb
        if free < self.min_free_ram_mb / 2:
            logger.warning("RAM critically low (%.0f MB): clearing Smart Cache", free)
            self.cache.clear()
            return "cleared"
        if free < self.min_free_ram_mb:
            new_limit = self.cache.size_bytes // 2
            logger.info("RAM low (%.0f MB): shrinking Smart Cache to %d bytes", free, new_limit)
            self.cache.resize(new_limit)
            return "shrunk"
        if self.cache.max_bytes != self.cache_budget_bytes:
            self.cache.resize(self.cache_budget_bytes)
        return "ok"
