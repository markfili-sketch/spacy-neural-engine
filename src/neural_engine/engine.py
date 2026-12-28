"""Public API: :class:`NeuralEngine` orchestrates every component."""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import time
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence, Union

import spacy
from spacy.language import Language
from spacy.tokens import Doc

from .adapter import SpacyAdapter
from .bypass_manager import BypassDecision, BypassManager
from .input_manager import InputManager
from .intelligence import PerformanceIntelligence, RunRecord
from .memory_manager import CacheEntry, MemoryManager
from .profiler import ENGINE_VERSION, HardwareProfile, ResourceProfiler, pipeline_signature
from .scheduler import MEASURED_MEMORY_MARGIN, VALID_MODES, ExecutionPlan, IntelligentScheduler
from .verification import DEFAULT_VERIFY_FRACTION, VerifyReport, compare, sample_positions
from .worker_pool import ModelMismatchError, PersistentWorkerPool, WorkerError, WorkerHungError

logger = logging.getLogger(__name__)

#: Only workloads at least this large are used to explore/compare worker counts.
AUTOTUNE_MIN_DOCS = 200
#: Minimum seconds between two RSS samples of the process tree during a call.
RSS_SAMPLE_INTERVAL = 0.25
#: Default watchdog: seconds a busy worker may go without returning a result.
DEFAULT_TASK_TIMEOUT = 300.0
HUNG_WORKER_POLICIES = ("native", "raise")
HEALTH_STATES = ("green", "yellow", "red")


class ExtractorNotPicklableWarning(UserWarning):
    """The extractor cannot be sent to workers; the engine runs it in-process."""


class CustomComponentWarning(UserWarning):
    """The pipeline has custom components, whose code and state the workers cannot be checked for."""


@dataclass
class RunMetrics:
    """Metrics of the last ``process()`` call.

    Attributes:
        doc_count: Input documents.
        unique_doc_count: Unique documents after deduplication.
        cache_hits: Unique documents served by the Smart Cache.
        processed_count: Documents actually run through spaCy.
        used_bypass: Whether native ``nlp.pipe()`` was used.
        bypass_reason: Why the bypass decision was taken.
        n_workers: Pool size (0 when bypassed).
        batch_size: Maximum documents per worker task (0 when bypassed).
        avg_doc_len: Mean characters per unique doc.
        duration_sec: Wall time of the call.
        throughput_dps: ``doc_count / duration_sec``.
        avg_latency_ms: ``duration_sec / doc_count`` in milliseconds.
        peak_ram_mb: Peak RSS of main process + workers sampled during the call.
        fallback_reason: Set when the pool failed and documents were re-run natively.
        pool_startup_sec: Worker start-up time paid inside this call (cold or resized pool).
        worker_rss_mb: RSS of the largest worker after the call (0 when the pool was not used).
        health: ``"green"`` (pool healthy), ``"yellow"`` (degraded: a pool failure,
            a verification mismatch or an in-process extractor) or ``"red"`` (pool
            disabled, native spaCy only), after this call.
        health_reason: Why the health is not green.
        verify: Report of the sampled verification (``None`` when not requested).
        verify_sec: Time spent re-processing the verification sample natively
            (and, with ``strict_verify``, re-running the pool results).
        verify_rerun: Pool results re-run natively because the strict verification
            found a mismatch (0 otherwise).
    """

    doc_count: int = 0
    unique_doc_count: int = 0
    cache_hits: int = 0
    processed_count: int = 0
    used_bypass: bool = True
    bypass_reason: str = ""
    n_workers: int = 0
    batch_size: int = 0
    avg_doc_len: float = 0.0
    duration_sec: float = 0.0
    throughput_dps: float = 0.0
    avg_latency_ms: float = 0.0
    peak_ram_mb: float = 0.0
    fallback_reason: str = ""
    pool_startup_sec: float = 0.0
    worker_rss_mb: float = 0.0
    health: str = "green"
    health_reason: str = ""
    verify: Optional[VerifyReport] = None
    verify_sec: float = 0.0
    verify_rerun: int = 0


def _shutdown(pool: PersistentWorkerPool, adapter: SpacyAdapter) -> None:
    """Finalizer shared by ``close()`` and garbage collection / interpreter exit."""
    try:
        pool.close()
    finally:
        adapter.cleanup()


class NeuralEngine:
    """Adaptive runtime around ``nlp.pipe()``.

    Example:
        >>> with NeuralEngine(nlp, mode="balanced") as engine:  # doctest: +SKIP
        ...     docs = engine.process(texts)

    Args:
        nlp: A ``spacy.Language`` instance.
        mode: ``"conservative"``, ``"balanced"`` or ``"performance"``.
        extractor: Optional picklable ``Callable[[Doc], Any]`` run inside the workers.
            A non-picklable one (e.g. a lambda) triggers a warning and a safe
            in-process fallback (native ``nlp.pipe()``).
        smart_cache: Enables the LRU Smart Cache.
        auto_profile: Enables reading/writing the SQLite history.
        db_path: SQLite path (default ``~/.cache/spacy_neural_engine/profiles.db``).
        n_workers: Optional explicit pool size (still capped by the RAM budget).
        cache_max_mb: Optional explicit cache size in MB (default: mode budget share).
        bypass_policy: ``"auto"`` (default), ``"always"`` (native only) or ``"never"`` (pool only).
        transfer_tensors: Send ``doc.tensor`` back from the workers (default ``True``) so
            ``Doc`` objects are identical to native spaCy. ``False`` saves IPC bandwidth
            when only annotations are needed.
        autotune: Let the scheduler try neighbouring worker counts on large workloads
            (three runs each, compared by their median) and keep another one than the
            mode's own only if it is over 10% faster. Uses the SQLite history (needs
            ``auto_profile``).
        projection: Run only these components (e.g. ``["ner"]``), in the workers and
            on the native path. The components they cannot work without are kept
            automatically (``engine.components`` lists what runs), and a
            :class:`ProjectionWarning` names those that can still influence the results.
            Attributes set by excluded components stay empty. ``None`` runs the full
            pipeline.
        prestart: Start the worker processes in the background as soon as the engine
            is created, so the first large call does not wait for the whole start-up.
        verify_fraction: Share of pool-processed documents re-checked against native
            spaCy when ``process(..., verify=True)`` (at least 8 documents).
        strict_verify: Verify every call (``verify_fraction``, unless ``process`` gets
            an explicit ``verify``) and, when a sampled document differs, re-run all
            pool results of that call with native spaCy before returning them. The
            mismatch counts as a pool failure, so a pool that keeps disagreeing is
            disabled (health red).
        task_timeout: Watchdog for workers that stay alive but stop answering: a
            worker that has work and returns nothing for this many seconds is killed
            and ``on_hung_worker`` applies. ``None`` disables it.
        on_hung_worker: ``"native"`` (default) re-runs the unfinished documents in the
            main process, which can hang too if a text is the cause. ``"raise"`` raises
            :class:`WorkerHungError` instead: its ``documents`` are the positions of the
            suspect texts, and the results already received stay in the Smart Cache, so
            the call can be repeated without those texts. With ``bypass_policy="never"``
            texts then run in the main process only to verify a sample or after a worker
            crash.
    """

    def __init__(
        self,
        nlp: Language,
        mode: str = "balanced",
        extractor: Optional[Callable[[Doc], Any]] = None,
        smart_cache: bool = True,
        auto_profile: bool = True,
        db_path: Optional[str | Path] = None,
        *,
        n_workers: Optional[int] = None,
        cache_max_mb: Optional[float] = None,
        bypass_policy: str = "auto",
        transfer_tensors: bool = True,
        autotune: bool = True,
        projection: Optional[Sequence[str]] = None,
        prestart: bool = False,
        verify_fraction: float = DEFAULT_VERIFY_FRACTION,
        strict_verify: bool = False,
        task_timeout: Optional[float] = DEFAULT_TASK_TIMEOUT,
        on_hung_worker: str = "native",
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        if extractor is not None and not callable(extractor):
            raise TypeError("extractor must be callable")
        if not 0.0 < verify_fraction <= 1.0:
            raise ValueError("verify_fraction must be in (0, 1]")
        if task_timeout is not None and task_timeout <= 0:
            raise ValueError("task_timeout must be positive or None")
        if on_hung_worker not in HUNG_WORKER_POLICIES:
            raise ValueError(f"on_hung_worker must be one of {HUNG_WORKER_POLICIES}, got {on_hung_worker!r}")

        self.nlp = nlp
        self.mode = mode
        self.extractor = extractor
        self.smart_cache = smart_cache
        self.auto_profile = auto_profile
        self.bypass_policy = bypass_policy
        self.on_hung_worker = on_hung_worker
        self.last_metrics: Optional[RunMetrics] = None
        self._closed = False
        self._pool_failures = 0
        #: After this many pool failures the engine stays on native spaCy.
        self.max_pool_failures = 2
        self.verify_fraction = verify_fraction
        self.strict_verify = strict_verify
        self.transfer_tensors = transfer_tensors
        self._verify_mismatches = 0
        init_start = time.perf_counter()

        self.adapter = SpacyAdapter(nlp)
        #: Components that actually run (all active pipes unless ``projection`` is set).
        self.components = self.adapter.set_projection(projection)
        self.hardware: HardwareProfile = ResourceProfiler.detect()
        self.pipeline_signature = pipeline_signature(nlp, components=self.components)
        self.intelligence: Optional[PerformanceIntelligence] = (
            PerformanceIntelligence(db_path) if auto_profile else None
        )
        self._extractor_picklable, self.extractor_id = self._inspect_extractor(extractor)

        self.bypass = BypassManager(bypass_policy, self.intelligence, self.hardware.hw_fingerprint, self.pipeline_signature)
        self.scheduler = IntelligentScheduler(
            self.hardware, mode, self.intelligence, self.pipeline_signature, autotune=autotune
        )
        measured = (
            self.intelligence.worker_memory_mb(self.hardware.hw_fingerprint, self.pipeline_signature)
            if self.intelligence is not None
            else None
        )
        if measured is not None:
            worker_mem, mem_source = measured * MEASURED_MEMORY_MARGIN, "measured"
        else:
            worker_mem, mem_source = self.adapter.estimate_worker_memory_mb(), "estimated"
        self.plan: ExecutionPlan = self.scheduler.plan_pool(
            worker_mem, n_workers_override=n_workers, worker_mem_source=mem_source
        )

        cache_mb = cache_max_mb if cache_max_mb is not None else self.plan.cache_budget_mb
        min_free = self.hardware.total_ram_mb * (1.0 - self.scheduler.budget.ram_fraction) * 0.5
        self.memory = MemoryManager(cache_mb if smart_cache else 0.0, min_free_ram_mb=min_free)

        self.pool = PersistentWorkerPool(
            self.adapter.worker_source(),
            self.plan.n_workers,
            extractor if self._extractor_picklable else None,
            include_tensors=transfer_tensors,
            task_timeout=task_timeout,
        )
        self._finalizer = weakref.finalize(self, _shutdown, self.pool, self.adapter)
        custom = self.adapter.custom_components()
        if custom and self._pool_usable():
            warnings.warn(
                f"custom components {list(custom)}: the workers rebuild them from their configuration, and "
                "model_fingerprint does not cover their code, nor any state they do not serialize with "
                "to_bytes/to_disk. Check them once with process(..., verify=True).",
                CustomComponentWarning,
                stacklevel=2,
            )
        if prestart and self._pool_usable():
            self.pool.start()  # non-blocking: workers load the model while the caller goes on
        #: Seconds spent in the constructor (profiling, planning, model-source resolution).
        self.init_overhead_sec = time.perf_counter() - init_start

    # ------------------------------------------------------------- lifecycle
    def __enter__(self) -> "NeuralEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Stops the workers and releases temporary resources (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._finalizer()
        self.memory.cache.clear()

    @property
    def is_pool_warm(self) -> bool:
        """``True`` when worker processes are running."""
        return self.pool.is_warm

    @property
    def pool_enabled(self) -> bool:
        """``False`` once the pool failed ``max_pool_failures`` times (native only)."""
        return self._pool_failures < self.max_pool_failures

    @property
    def health(self) -> str:
        """``"green"``, ``"yellow"`` or ``"red"`` (see :class:`RunMetrics`)."""
        return self._health()[0]

    def _health(self) -> tuple[str, str]:
        if not self.pool_enabled:
            return "red", f"worker pool disabled after {self._pool_failures} failures: native spaCy only"
        reasons = []
        if self._pool_failures:
            reasons.append(f"{self._pool_failures} pool failure(s), documents re-run natively")
        if self._verify_mismatches:
            reasons.append(f"{self._verify_mismatches} verification mismatch(es)")
        if not self._extractor_picklable:
            reasons.append("extractor not picklable: in-process only")
        return ("yellow", "; ".join(reasons)) if reasons else ("green", "")

    def _pool_usable(self) -> bool:
        return (
            self._extractor_picklable
            and self.pool_enabled
            and self.bypass_policy != "always"
            and (self.bypass_policy == "never" or self._max_workers() > 1)
        )

    def _max_workers(self) -> int:
        return max(self.plan.candidates or [self.plan.n_workers])

    def warmup(self, wait: bool = True) -> float:
        """Starts the worker pool ahead of the first large call.

        Args:
            wait: Block until every worker has loaded the model. With ``False`` the
                processes start in the background and the call returns at once.

        Returns:
            Seconds spent (the one-off pool initialization overhead when waiting).
        """
        self._check_open()
        t0 = time.perf_counter()
        if not wait:
            if self._extractor_picklable and self.pool_enabled:
                self.pool.start()
            return time.perf_counter() - t0
        if self._extractor_picklable and self.pool_enabled:
            self._ensure_pool_ready()
            list(self.pool.map_chunks([["warmup"]] * self.pool.n_workers))
            self._measure_workers()
        return time.perf_counter() - t0

    # ------------------------------------------------------------- main API
    def process(self, documents: Iterable[str], verify: Optional[Union[bool, float]] = None) -> List[Any]:
        """Processes documents, returning results in the original order.

        Args:
            documents: Iterable of texts.
            verify: Re-process a sample of the documents handled by the worker pool
                with native spaCy and compare the results (``True`` uses
                ``verify_fraction``; a float in ``(0, 1]`` sets the share). The report
                is in ``last_metrics.verify``; mismatches turn the health yellow.
                ``None`` (default) means ``False``, or ``True`` with ``strict_verify``.

        Returns:
            One ``Doc`` (``extractor=None``) or extractor result per input text,
            in the same order. Duplicates yield independent ``Doc`` objects.

        Raises:
            RuntimeError: If the engine is closed.
            TypeError: If a document is not a string.
            WorkerHungError: If a worker hangs and ``on_hung_worker="raise"``.

        Other worker failures (crash, initialization error) never lose documents: the
        unfinished chunks are re-run natively and ``last_metrics.fallback_reason``
        is set. Exceptions raised by the extractor itself propagate.
        """
        self._check_open()
        start = time.perf_counter()
        own_pid = os.getpid()
        peak = ResourceProfiler.process_tree_rss_mb([own_pid])
        last_sample = time.perf_counter()
        if verify is None:
            verify = self.strict_verify
        if verify is True:
            verify_fraction = self.verify_fraction
        elif verify is False:
            verify_fraction = 0.0
        else:
            verify_fraction = float(verify)
            if not 0.0 < verify_fraction <= 1.0:
                raise ValueError("verify must be a bool or a float in (0, 1]")

        texts = documents if isinstance(documents, list) else list(documents)
        prepared = InputManager.prepare(texts)
        metrics = RunMetrics(
            doc_count=prepared.doc_count,
            unique_doc_count=prepared.unique_count,
            avg_doc_len=prepared.avg_doc_len,
        )
        if self.smart_cache:
            self.memory.enforce()

        # 1. Smart Cache lookup
        unique_results: List[Optional[CacheEntry]] = [None] * prepared.unique_count
        missing: List[int] = []
        for i, h in enumerate(prepared.unique_hashes):
            entry = self.memory.cache.get(self._cache_key(h)) if self.smart_cache else None
            if entry is None:
                missing.append(i)
            else:
                unique_results[i] = entry
        metrics.cache_hits = prepared.unique_count - len(missing)
        metrics.processed_count = len(missing)

        # 2. Bypass decision
        lengths = [len(prepared.unique_texts[i]) for i in missing]
        missing_chars = sum(lengths)
        decision = self._decide_bypass(len(missing), missing_chars, max(lengths, default=0))
        metrics.used_bypass = decision.bypass
        metrics.bypass_reason = decision.reason

        fresh: dict[int, Any] = {}
        from_pool: List[int] = []
        if missing:
            ordered = InputManager.sort_by_length(missing, prepared.unique_texts, descending=not decision.bypass)
            if decision.bypass:
                outputs = self.adapter.run_native([prepared.unique_texts[i] for i in ordered], self.extractor)
                fresh.update(zip(ordered, outputs))
            else:
                if len(missing) >= AUTOTUNE_MIN_DOCS:
                    target, why = self.scheduler.choose_workers(
                        self.plan.candidates, self.pool.n_workers, self._workload, AUTOTUNE_MIN_DOCS
                    )
                    if target != self.pool.n_workers:
                        self.pool.resize(target)
                    if why != "fixed":
                        metrics.bypass_reason += f"; {why}"
                if self.pool.n_workers > self.plan.ram_cap:
                    metrics.bypass_reason += f"; RAM cap: n_workers={self.plan.ram_cap}"
                    self.pool.resize(self.plan.ram_cap)
                avg_missing = missing_chars / len(missing)
                batch = self.scheduler.plan_batch(
                    len(missing),
                    avg_missing,
                    self.pool.n_workers,
                    ResourceProfiler.available_ram_mb(),
                    self.plan.ram_budget_mb,
                    self.plan.preferred_batch_size,
                )
                metrics.n_workers = self.pool.n_workers
                metrics.batch_size = batch
                max_chars = self.scheduler.max_chunk_chars(missing_chars, self.pool.n_workers)
                chunks = InputManager.make_chunks(ordered, batch, prepared.unique_texts, max_chars)
                text_chunks = [[prepared.unique_texts[i] for i in c] for c in chunks]
                done = 0
                try:
                    metrics.pool_startup_sec = self._ensure_pool_ready()
                    for idx_chunk, result in zip(chunks, self.pool.map_chunks(text_chunks)):
                        if result.kind == "docbin":
                            values: List[Any] = self.adapter.docs_from_docbin(result.payload, result.tensors)
                        else:
                            values = result.payload
                        if len(values) != len(idx_chunk):
                            raise WorkerError("worker returned a wrong number of results")
                        fresh.update(zip(idx_chunk, values))
                        from_pool.extend(idx_chunk)
                        done += 1
                        if time.perf_counter() - last_sample >= RSS_SAMPLE_INTERVAL:
                            peak = max(peak, ResourceProfiler.process_tree_rss_mb([own_pid, *self.pool.worker_pids()]))
                            last_sample = time.perf_counter()
                    metrics.worker_rss_mb = self._measure_workers()
                except WorkerError as exc:
                    if isinstance(exc, WorkerHungError) and self.on_hung_worker == "raise":
                        # not a pool failure: disabling the pool would send the text to this process
                        self.pool.close(timeout=2.0, force=True)
                        self._cache_results(prepared, fresh)
                        if exc.task_id is not None:
                            suspects = set(chunks[exc.task_id])
                            exc.documents = [pos for pos, u in enumerate(prepared.inverse) if u in suspects]
                        raise
                    self._pool_failures += 1
                    self.pool.close(timeout=2.0, force=True)
                    left = [i for c in chunks[done:] for i in c]
                    logger.warning(
                        "Worker pool failed (%s); re-running %d documents with native spaCy%s",
                        exc, len(left), "" if self.pool_enabled else " (pool disabled from now on)",
                    )
                    metrics.fallback_reason = str(exc)
                    left_texts = [prepared.unique_texts[i] for i in left]
                    fresh.update(zip(left, self.adapter.run_native(left_texts, self.extractor)))

            if verify_fraction > 0:
                metrics.verify = self._verify(prepared, from_pool, fresh, verify_fraction, metrics)
                if self.strict_verify and metrics.verify.mismatches:
                    self._rerun_after_mismatch(prepared, from_pool, fresh, metrics)

            self._cache_results(prepared, fresh)

        # 3. Re-map to the original order (each duplicate gets its own Doc)
        results: List[Any] = []
        handed_out: set[int] = set()
        for u in prepared.inverse:
            if u in fresh:
                value = fresh[u]
                if self.extractor is None and u in handed_out:
                    value = value.copy()
                handed_out.add(u)
            else:
                entry = unique_results[u]
                assert entry is not None
                value = self.adapter.decode_doc(entry) if self.extractor is None else entry.payload
            results.append(value)

        peak = max(peak, ResourceProfiler.process_tree_rss_mb([own_pid, *self.pool.worker_pids()]))
        metrics.duration_sec = time.perf_counter() - start
        metrics.throughput_dps = metrics.doc_count / metrics.duration_sec if metrics.duration_sec > 0 else 0.0
        metrics.avg_latency_ms = 1000 * metrics.duration_sec / metrics.doc_count if metrics.doc_count else 0.0
        metrics.peak_ram_mb = peak
        if verify_fraction > 0 and metrics.verify is None:
            metrics.verify = VerifyReport()  # nothing went through the pool: nothing to check
        metrics.health, metrics.health_reason = self._health()
        self.last_metrics = metrics
        self._record(metrics)
        return results

    # -------------------------------------------------------------- helpers
    @property
    def _workload(self) -> str:
        return "doc" if self.extractor is None else "extractor"

    def _cache_results(self, prepared: Any, fresh: dict[int, Any]) -> None:
        if not self.smart_cache:
            return
        for i, value in fresh.items():
            entry = self.adapter.encode_doc(value) if self.extractor is None else self.adapter.encode_value(value)
            self.memory.cache.put(self._cache_key(prepared.unique_hashes[i]), entry)

    def _measure_workers(self) -> float:
        """Measures the largest worker RSS, stores it and refits the RAM limits."""
        rss = ResourceProfiler.max_rss_mb(self.pool.worker_pids())
        if rss <= 0:
            return 0.0
        if self.intelligence is not None:
            self.intelligence.record_worker_memory(self.hardware.hw_fingerprint, self.pipeline_signature, rss)
        # only grow the per-worker figure within a session: a later, smaller sample
        # (fresh worker) must not loosen a limit set by a bigger one
        if self.plan.worker_mem_source != "measured" or rss * MEASURED_MEMORY_MARGIN > self.plan.worker_mem_mb:
            self.scheduler.refit_worker_memory(self.plan, rss)
        return rss

    def _verify(
        self,
        prepared: Any,
        from_pool: List[int],
        fresh: dict[int, Any],
        fraction: float,
        metrics: RunMetrics,
    ) -> VerifyReport:
        """Re-runs a sample of the pool results natively and compares them."""
        t0 = time.perf_counter()
        first_position: dict[int, int] = {}
        for pos, u in enumerate(prepared.inverse):
            first_position.setdefault(u, pos)
        # the sample is spread over the pool's (longest-first) order, so short and
        # long documents are both checked; the report is in input order
        picked = sorted((from_pool[p] for p in sample_positions(len(from_pool), fraction)), key=first_position.get)
        texts = [prepared.unique_texts[i] for i in picked]
        native = self.adapter.run_native(texts, self.extractor)
        report = compare(
            [first_position[i] for i in picked],
            texts,
            [fresh[i] for i in picked],
            native,
            is_doc=self.extractor is None,
            check_tensor=self.transfer_tensors,
        )
        if report.mismatches:
            self._verify_mismatches += len(report.mismatches)
            logger.warning(
                "Verification: %d of %d sampled documents differ from native spaCy: %s",
                len(report.mismatches), report.checked, report.mismatches[:3],
            )
        metrics.verify_sec = time.perf_counter() - t0
        return report

    def _ensure_pool_ready(self) -> float:
        """Waits for the workers; switches to a serialized copy of ``nlp`` if the
        installed package they loaded is not the caller's model."""
        try:
            return self.pool.ensure_ready()
        except ModelMismatchError as exc:
            t0 = time.perf_counter()
            logger.warning("%s; workers will load a serialized copy of the pipeline instead", exc)
            self.pool.close(timeout=2.0, force=True)
            self.adapter.use_disk_source()
            self.pool.source = self.adapter.worker_source()
            return (time.perf_counter() - t0) + self.pool.ensure_ready()

    def _rerun_after_mismatch(
        self, prepared: Any, from_pool: List[int], fresh: dict[int, Any], metrics: RunMetrics
    ) -> None:
        """Strict verification: replaces every pool result of this call with native output."""
        t0 = time.perf_counter()
        self._pool_failures += 1
        texts = [prepared.unique_texts[i] for i in from_pool]
        fresh.update(zip(from_pool, self.adapter.run_native(texts, self.extractor)))
        metrics.verify_rerun = len(from_pool)
        metrics.verify_sec += time.perf_counter() - t0
        metrics.fallback_reason = (
            f"strict verification: {len(metrics.verify.mismatches)} sampled mismatch(es), "
            f"{len(from_pool)} pool results re-run natively"
        )
        logger.warning(
            "%s%s", metrics.fallback_reason, "" if self.pool_enabled else " (pool disabled from now on)"
        )
        if not self.pool_enabled:
            self.pool.close(timeout=2.0, force=True)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("NeuralEngine is closed")

    def _cache_key(self, text_hash: str) -> tuple[str, str, str]:
        return (text_hash, self.pipeline_signature, self.extractor_id)

    def _decide_bypass(self, n_docs: int, total_chars: int, longest: int) -> BypassDecision:
        if n_docs and self._extractor_picklable and not self.pool_enabled:
            return BypassDecision(True, "worker pool disabled after repeated failures")
        return self.bypass.decide(
            n_docs, total_chars, self.pool.is_warm, self._extractor_picklable, max_workers=self._max_workers(),
            longest=longest,
        )

    def _record(self, metrics: RunMetrics) -> None:
        if self.intelligence is None or metrics.processed_count == 0 or metrics.fallback_reason:
            return
        # Pool start-up is a one-off cost: excluding it keeps worker counts comparable.
        work_sec = metrics.duration_sec - metrics.pool_startup_sec - metrics.verify_sec  # pure cache hits say nothing about pool vs native speed
        self.intelligence.record_run(
            RunRecord(
                engine_version=ENGINE_VERSION,
                spacy_version=spacy.__version__,
                model_name=self.adapter.model_name,
                pipeline_signature=self.pipeline_signature,
                hw_fingerprint=self.hardware.hw_fingerprint,
                mode=self.mode,
                used_bypass=metrics.used_bypass,
                n_workers=metrics.n_workers,
                batch_size=metrics.batch_size,
                doc_count=metrics.doc_count,
                unique_doc_count=metrics.processed_count,
                avg_doc_len=metrics.avg_doc_len,
                duration_sec=metrics.duration_sec,
                throughput_dps=metrics.processed_count / work_sec if work_sec > 0 else 0.0,
                peak_ram_mb=metrics.peak_ram_mb,
                workload=self._workload,
                pool_startup_sec=metrics.pool_startup_sec,
            )
        )

    @staticmethod
    def _inspect_extractor(extractor: Optional[Callable[[Doc], Any]]) -> tuple[bool, str]:
        """Checks picklability and builds a stable extractor id for cache keys."""
        if extractor is None:
            return True, "doc"
        name = f"{getattr(extractor, '__module__', '?')}.{getattr(extractor, '__qualname__', type(extractor).__name__)}"
        try:
            blob = pickle.dumps(extractor)
        except Exception as exc:  # noqa: BLE001 - lambdas, closures, local functions
            warnings.warn(
                f"extractor {name!r} is not picklable ({type(exc).__name__}: {exc}); it cannot run in "
                "worker processes, so NeuralEngine falls back to in-process nlp.pipe(). Define it as a "
                "top-level function to enable the worker pool.",
                ExtractorNotPicklableWarning,
                stacklevel=3,
            )
            return False, f"{name}#{id(extractor)}"
        digest = hashlib.blake2b(blob, digest_size=8).hexdigest()
        return True, f"{name}#{digest}"
