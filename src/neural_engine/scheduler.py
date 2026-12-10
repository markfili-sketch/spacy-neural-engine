"""Intelligent Scheduler: level 1 (pool sizing) and level 2 (dynamic batching)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .intelligence import PerformanceIntelligence
from .profiler import HardwareProfile

logger = logging.getLogger(__name__)

VALID_MODES = ("conservative", "balanced", "performance")


@dataclass(frozen=True)
class ModeBudget:
    """Resource budget of an engine mode.

    Attributes:
        core_fraction: Fraction of physical cores usable (``None`` = ``cores - 1``).
        ram_fraction: Fraction of free RAM usable by workers + cache.
        cache_share: Share of the RAM budget reserved to the Smart Cache.
        target_chunk_chars: Characters per task sent to a worker.
    """

    core_fraction: Optional[float]
    ram_fraction: float
    cache_share: float
    target_chunk_chars: int


MODE_BUDGETS: Dict[str, ModeBudget] = {
    "conservative": ModeBudget(0.50, 0.40, 0.10, 20_000),
    "balanced": ModeBudget(0.75, 0.65, 0.10, 40_000),
    "performance": ModeBudget(None, 0.80, 0.10, 80_000),
}

#: Estimated in-flight memory per character (text + Doc + DocBin) in bytes.
BYTES_PER_CHAR_IN_FLIGHT = 400
MIN_BATCH = 4
MAX_BATCH = 2_000
#: Minimum number of tasks per worker, for load balancing.
TASKS_PER_WORKER = 8
#: Safety margin applied to a measured worker RSS (workers grow a little with use).
MEASURED_MEMORY_MARGIN = 1.15


@dataclass
class ExecutionPlan:
    """Result of level-1 planning.

    Attributes:
        mode: Engine mode.
        n_workers: Worker processes to spawn.
        ram_budget_mb: RAM usable by workers + cache.
        cache_budget_mb: RAM reserved to the Smart Cache.
        worker_mem_mb: RAM per worker used for sizing (measured or estimated).
        preferred_batch_size: Historically best batch size, if any.
        source: ``"heuristic"``, ``"history"`` or ``"autotune"``.
        candidates: Worker counts the autotuner may try (always includes ``n_workers``).
        ram_cap: Maximum workers that fit in the RAM budget.
        worker_mem_source: ``"estimated"`` (from the model size on disk) or
            ``"measured"`` (RSS of real workers on this machine).
        base_workers: Worker count allowed by the mode's core budget.
        ram_for_workers_mb: Part of the RAM budget available to workers.
        override: ``True`` when the user fixed ``n_workers``.
    """

    mode: str
    n_workers: int
    ram_budget_mb: float
    cache_budget_mb: float
    worker_mem_mb: float
    preferred_batch_size: Optional[int] = None
    source: str = "heuristic"
    candidates: List[int] = field(default_factory=list)
    ram_cap: int = 1
    worker_mem_source: str = "estimated"
    base_workers: int = 1
    ram_for_workers_mb: float = 0.0
    override: bool = False


class IntelligentScheduler:
    """Plans the pool size (level 1) and the batch size (level 2).

    Args:
        hardware: Detected hardware profile.
        mode: ``"conservative"``, ``"balanced"`` or ``"performance"``.
        intelligence: Optional history store (``None`` when ``auto_profile=False``).
        pipeline_signature: Signature of the pipeline being scheduled.
        autotune: Allow trying a worker count above the mode's core share (up to the
            physical cores and the RAM budget) and keep whichever measures faster.
            ``conservative`` never exceeds its budget.
    """

    def __init__(
        self,
        hardware: HardwareProfile,
        mode: str,
        intelligence: Optional[PerformanceIntelligence],
        pipeline_signature: str,
        autotune: bool = False,
    ) -> None:
        if mode not in MODE_BUDGETS:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        self.hardware = hardware
        self.mode = mode
        self.budget = MODE_BUDGETS[mode]
        self.intelligence = intelligence
        self.pipeline_signature = pipeline_signature
        self.autotune = autotune and intelligence is not None

    # ------------------------------------------------------------------ level 1
    def max_workers_by_cores(self) -> int:
        """Core-based worker cap for the current mode."""
        cores = self.hardware.physical_cores
        if self.budget.core_fraction is None:
            return max(1, cores - 1)
        return max(1, int(math.floor(cores * self.budget.core_fraction)))

    def plan_pool(
        self,
        worker_mem_mb: float,
        n_workers_override: Optional[int] = None,
        worker_mem_source: str = "estimated",
    ) -> ExecutionPlan:
        """Sizes the worker pool within the mode's CPU and RAM budgets.

        Args:
            worker_mem_mb: RAM per worker process (measured or estimated).
            n_workers_override: Explicit worker count (still capped by RAM).
            worker_mem_source: ``"estimated"`` or ``"measured"``.

        Returns:
            The :class:`ExecutionPlan`.
        """
        ram_budget = self.hardware.available_ram_mb * self.budget.ram_fraction
        cache_budget = ram_budget * self.budget.cache_share
        ram_for_workers = max(0.0, ram_budget - cache_budget)
        ram_cap = max(1, int(ram_for_workers // max(worker_mem_mb, 1.0)))
        core_cap = self.max_workers_by_cores()
        n_workers = max(1, min(core_cap, ram_cap))
        if n_workers_override is not None:
            n_workers = max(1, min(int(n_workers_override), ram_cap))
        plan = ExecutionPlan(
            mode=self.mode,
            n_workers=n_workers,
            ram_budget_mb=ram_budget,
            cache_budget_mb=cache_budget,
            worker_mem_mb=worker_mem_mb,
            worker_mem_source=worker_mem_source,
            base_workers=max(1, min(core_cap, ram_cap)),
            ram_for_workers_mb=ram_for_workers,
            override=n_workers_override is not None,
        )
        plan.ram_cap = ram_cap
        plan.candidates = self.worker_candidates(n_workers, ram_cap) if n_workers_override is None else [n_workers]
        if self.intelligence is not None:
            cap = n_workers if n_workers_override is not None else max(plan.candidates)
            best = self.intelligence.get_best_config(
                self.hardware.hw_fingerprint, self.pipeline_signature, self.mode, max_workers=cap
            )
            if best is not None:
                if n_workers_override is None:
                    plan.n_workers = max(1, best[0])
                plan.preferred_batch_size = best[1]
                plan.source = "history"
        logger.info("Level-1 plan: %s", plan)
        return plan

    def refit_worker_memory(self, plan: ExecutionPlan, measured_rss_mb: float) -> bool:
        """Re-sizes the RAM limits of ``plan`` with a measured worker RSS.

        Args:
            plan: The current plan (updated in place).
            measured_rss_mb: Largest RSS observed among real workers.

        Returns:
            ``True`` if ``ram_cap`` changed.
        """
        if measured_rss_mb <= 0:
            return False
        worker_mem = measured_rss_mb * MEASURED_MEMORY_MARGIN
        old_cap = plan.ram_cap
        plan.worker_mem_mb = worker_mem
        plan.worker_mem_source = "measured"
        plan.ram_cap = max(1, int(plan.ram_for_workers_mb // max(worker_mem, 1.0)))
        if plan.override:
            plan.candidates = [max(1, min(plan.n_workers, plan.ram_cap))]
        else:
            base = max(1, min(plan.base_workers, plan.ram_cap))
            plan.candidates = self.worker_candidates(base, plan.ram_cap)
        plan.n_workers = max(1, min(plan.n_workers, plan.ram_cap))
        if plan.ram_cap != old_cap:
            logger.info("Worker RSS measured at %.0f MB: RAM cap %d -> %d workers", measured_rss_mb, old_cap, plan.ram_cap)
        return plan.ram_cap != old_cap

    def worker_candidates(self, base: int, ram_cap: int) -> List[int]:
        """Worker counts the autotuner may compare.

        Args:
            base: Worker count from the mode budget.
            ram_cap: Maximum workers that fit in RAM.

        Returns:
            Sorted starting points (``base`` and the physical-core count); just
            ``[base]`` without autotuning or in ``conservative`` mode.
            :meth:`choose_workers` then hill-climbs from the best of them.
        """
        if not self.autotune or self.mode == "conservative":
            return [base]
        upper = max(1, min(self.hardware.physical_cores, ram_cap))
        return sorted({base, max(base, upper)})

    def explore_range(self, candidates: List[int]) -> tuple[int, int]:
        """Worker counts the hill climb may visit: ``[max(1, min // 2), max]``."""
        return max(1, min(candidates) // 2), max(candidates)

    def choose_workers(self, candidates: List[int], current: int, workload: Optional[str] = None) -> tuple[int, str]:
        """Picks the worker count for a large workload (explore, then exploit).

        The starting candidates are measured first. After that the search
        hill-climbs: the neighbours (``best - 1``, ``best + 1``) of the fastest
        count so far are tried while they are inside :meth:`explore_range` and
        unmeasured. When both neighbours are measured and slower, the best one is
        kept. Speed is the mean *characters per second* of comparable runs
        (characters, not documents, so runs with different text lengths compare
        fairly).

        Args:
            candidates: From :meth:`worker_candidates`.
            current: Current pool size.
            workload: ``"doc"`` / ``"extractor"``: only comparable runs are used.

        Returns:
            ``(n_workers, reason)``.
        """
        if self.intelligence is None or len(candidates) < 2:
            return current, "fixed"
        lo, hi = self.explore_range(candidates)
        stats = {
            n: cps
            for n, cps in self.intelligence.worker_stats(
                self.hardware.hw_fingerprint, self.pipeline_signature, self.mode, workload
            ).items()
            if lo <= n <= hi
        }
        untried = [c for c in candidates if c not in stats]
        if untried:
            choice = current if current in untried else untried[0]
            return choice, f"autotune: exploring n_workers={choice}"
        best = max(stats, key=lambda n: stats[n])
        for neighbour in (best + 1, best - 1):
            if lo <= neighbour <= hi and neighbour not in stats:
                return neighbour, f"autotune: exploring n_workers={neighbour} (next to best {best})"
        return best, f"autotune: n_workers={best} is fastest ({stats[best]:,.0f} chars/s)"

    # ------------------------------------------------------------------ level 2
    def plan_batch(
        self,
        n_docs: int,
        avg_doc_len: float,
        n_workers: int,
        available_ram_mb: float,
        ram_budget_mb: float,
        preferred_batch_size: Optional[int] = None,
    ) -> int:
        """Computes the number of documents per worker task.

        The batch targets ``target_chunk_chars`` characters, is capped so every
        worker gets at least :data:`TASKS_PER_WORKER` tasks, and is reduced when the
        estimated in-flight memory would not fit in the currently free RAM.

        Args:
            n_docs: Documents to process.
            avg_doc_len: Mean characters per document.
            n_workers: Pool size.
            available_ram_mb: Free RAM right now.
            ram_budget_mb: Mode RAM budget.
            preferred_batch_size: Historical hint used as starting point.

        Returns:
            Batch size (>= 1).
        """
        if n_docs <= 0:
            return 1
        avg = max(avg_doc_len, 1.0)
        batch = preferred_batch_size or int(self.budget.target_chunk_chars / avg)
        balance_cap = math.ceil(n_docs / (max(n_workers, 1) * TASKS_PER_WORKER))
        batch = max(MIN_BATCH, min(batch, balance_cap, MAX_BATCH))

        # RAM guard: in-flight memory ~ 2 chunks per worker (one running, one queued)
        usable_mb = min(available_ram_mb * self.budget.ram_fraction, max(ram_budget_mb, 1.0))
        per_doc_mb = avg * BYTES_PER_CHAR_IN_FLIGHT / (1024 * 1024)
        while batch > 1 and batch * per_doc_mb * 2 * max(n_workers, 1) > usable_mb:
            batch //= 2
        batch = max(1, min(batch, n_docs))
        logger.debug("Level-2 batch: n_docs=%d avg_len=%.0f -> %d", n_docs, avg, batch)
        return batch


#: Backwards-compatible alias (v1.0 name).
SmartScheduler = IntelligentScheduler
