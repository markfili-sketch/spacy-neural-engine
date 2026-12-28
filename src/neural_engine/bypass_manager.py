"""Bypass Manager: decides between native ``nlp.pipe()`` and the worker pool."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .intelligence import PerformanceIntelligence

logger = logging.getLogger(__name__)

#: Cold-start heuristic thresholds (used when no comparable history exists).
BYPASS_MIN_DOCS = 50
BYPASS_MIN_CHARS = 25_000
#: Below ``BYPASS_MIN_DOCS`` documents the pool is started anyway when there are this many characters
#: and no text holds more than ``1 / BYPASS_LONG_SPLIT`` of them. Measured on 4 cores, start-up
#: included: +12-20% at 400,000 characters, a loss at 200,000 or with only two texts.
BYPASS_LONG_CHARS = 400_000
BYPASS_LONG_SPLIT = 4
VALID_POLICIES = ("auto", "always", "never")


@dataclass
class BypassDecision:
    """Whether to skip the worker pool, and why."""

    bypass: bool
    reason: str


class BypassManager:
    """Chooses the execution path for one ``process()`` call.

    Decision order:

    1. nothing to process -> bypass;
    2. extractor not picklable -> bypass (it cannot run in workers);
    3. explicit policy (``"always"`` / ``"never"``);
    4. history: estimated latency of native vs pool on similar workloads;
    5. single worker: a pool of one process adds IPC without any parallelism,
       so native spaCy is used;
    6. cold-start heuristic: bypass if ``< 50`` docs or ``< 25 000`` chars,
       unless the pool is already warm, or the few documents are so long
       (``>= 400 000`` chars in all) that they repay its start-up.

    Args:
        policy: ``"auto"``, ``"always"`` or ``"never"``.
        intelligence: History store, or ``None`` when ``auto_profile=False``.
        hw_fingerprint: Hardware fingerprint for history lookups.
        pipeline_signature: Pipeline signature for history lookups.
        min_docs: Cold-start document threshold.
        min_chars: Cold-start character threshold.
    """

    def __init__(
        self,
        policy: str = "auto",
        intelligence: Optional[PerformanceIntelligence] = None,
        hw_fingerprint: str = "",
        pipeline_signature: str = "",
        min_docs: int = BYPASS_MIN_DOCS,
        min_chars: int = BYPASS_MIN_CHARS,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"bypass_policy must be one of {VALID_POLICIES}, got {policy!r}")
        self.policy = policy
        self.intelligence = intelligence
        self.hw_fingerprint = hw_fingerprint
        self.pipeline_signature = pipeline_signature
        self.min_docs = min_docs
        self.min_chars = min_chars

    def decide(
        self,
        n_docs: int,
        total_chars: int,
        pool_warm: bool,
        extractor_picklable: bool = True,
        max_workers: int = 2,
        longest: Optional[int] = None,
    ) -> BypassDecision:
        """Returns the :class:`BypassDecision` for a workload.

        Args:
            n_docs: Unique, non-cached documents to process.
            total_chars: Their total characters.
            pool_warm: Whether worker processes are already running.
            extractor_picklable: Whether the extractor can be sent to workers.
            max_workers: Largest pool size the scheduler may use for this workload.
            longest: Characters of the longest document (``None`` = unknown).
        """
        if n_docs == 0:
            decision = BypassDecision(True, "all results served by cache")
        elif not extractor_picklable:
            decision = BypassDecision(True, "extractor not picklable: in-process fallback")
        elif self.policy == "always":
            decision = BypassDecision(True, "bypass_policy=always")
        elif self.policy == "never":
            decision = BypassDecision(False, "bypass_policy=never")
        else:
            decision = self._auto(n_docs, total_chars, pool_warm, max_workers, longest)
        logger.debug("Bypass decision for %d docs: %s", n_docs, decision)
        return decision

    def _auto(
        self, n_docs: int, total_chars: int, pool_warm: bool, max_workers: int = 2, longest: Optional[int] = None
    ) -> BypassDecision:
        if self.intelligence is not None:
            verdict = self.intelligence.should_bypass(
                self.hw_fingerprint, self.pipeline_signature, n_docs, total_chars / n_docs
            )
            if verdict is not None:
                return BypassDecision(verdict, "history")
        if max_workers <= 1:
            return BypassDecision(True, "single worker: no parallelism, native spaCy is faster")
        small = n_docs < self.min_docs or total_chars < self.min_chars
        if (
            small
            and not pool_warm
            and longest is not None
            and total_chars >= max(BYPASS_LONG_CHARS, BYPASS_LONG_SPLIT * longest)
        ):
            return BypassDecision(False, "cold-start heuristic: few but very long documents")
        if small and not pool_warm:
            return BypassDecision(True, "cold-start heuristic: small workload")
        if small:
            return BypassDecision(False, "small workload but pool already warm")
        return BypassDecision(False, "cold-start heuristic: large workload")
