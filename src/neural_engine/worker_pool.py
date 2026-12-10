"""Persistent Worker Pool: spawn-based processes that load spaCy once and stay alive."""

from __future__ import annotations

import logging
import multiprocessing as mp
import threading
from dataclasses import dataclass
from multiprocessing.pool import Pool
from typing import Any, Callable, Iterator, List, Optional, Sequence

import psutil

from .adapter import ModelSource

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------- worker side
_WORKER_NLP: Any = None
_WORKER_EXTRACTOR: Optional[Callable[[Any], Any]] = None
_WORKER_INIT_ERROR: Optional[str] = None


class WorkerError(RuntimeError):
    """Raised in the main process when a worker fails to initialize or process."""


class ExtractorError(RuntimeError):
    """The user extractor raised inside a worker (a bug in user code, not a pool failure)."""


class WorkerCrashedError(WorkerError):
    """A worker process died (segfault, OOM kill, ``os._exit``...) while the pool was busy."""


@dataclass
class ChunkResult:
    """What a worker sends back for one task.

    Attributes:
        kind: ``"docbin"`` (payload = DocBin bytes) or ``"extracted"`` (payload = list).
        payload: Serialized documents or extractor results, in task order.
        n_docs: Number of documents in the task.
    """

    kind: str
    payload: Any
    n_docs: int


def _init_worker(source: ModelSource, extractor: Optional[Callable[[Any], Any]]) -> None:
    """Pool initializer: loads the pipeline exactly once per worker.

    Errors are stored instead of raised: a raising initializer makes
    ``multiprocessing.Pool`` respawn workers forever, hanging the caller.
    """
    global _WORKER_NLP, _WORKER_EXTRACTOR, _WORKER_INIT_ERROR
    try:
        import spacy

        _WORKER_NLP = spacy.load(source.location, disable=list(source.disable))
        _WORKER_EXTRACTOR = extractor
    except BaseException as exc:  # noqa: BLE001 - reported on first task
        _WORKER_INIT_ERROR = f"{type(exc).__name__}: {exc}"


def _process_chunk(texts: Sequence[str]) -> ChunkResult:
    """Pool task: runs ``nlp.pipe`` on a chunk and serializes the output."""
    if _WORKER_INIT_ERROR is not None or _WORKER_NLP is None:
        raise WorkerError(f"worker initialization failed: {_WORKER_INIT_ERROR}")
    docs = _WORKER_NLP.pipe(texts, batch_size=max(1, min(len(texts), 256)))
    if _WORKER_EXTRACTOR is not None:
        out = []
        for doc in docs:
            try:
                out.append(_WORKER_EXTRACTOR(doc))
            except Exception as exc:  # noqa: BLE001 - re-raised with context in the main process
                raise ExtractorError(f"extractor failed on {doc.text[:60]!r}: {type(exc).__name__}: {exc}") from None
        return ChunkResult("extracted", out, len(texts))
    from spacy.tokens import DocBin

    return ChunkResult("docbin", DocBin(docs=docs, store_user_data=True).to_bytes(), len(texts))


# ------------------------------------------------------------------ main side
def _is_dead(proc: Any) -> bool:
    """``True`` if a worker exited, even if someone else already reaped it."""
    if proc.exitcode is not None:
        return True
    try:
        return psutil.Process(proc.pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:
        return False


def _run_with_timeout(fn: Callable[[], Any], timeout: float) -> bool:
    """Runs ``fn`` in a daemon thread; returns ``True`` if it finished in time."""
    thread = threading.Thread(target=fn, daemon=True)
    thread.start()
    thread.join(timeout)
    return not thread.is_alive()



class PersistentWorkerPool:
    """A lazily started, persistent ``multiprocessing.Pool`` (``spawn`` context).

    Args:
        source: How workers load the pipeline (never the pickled ``nlp``).
        n_workers: Number of worker processes.
        extractor: Optional picklable callable run inside the workers.
    """

    def __init__(
        self,
        source: ModelSource,
        n_workers: int,
        extractor: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.source = source
        self.n_workers = max(1, int(n_workers))
        self.extractor = extractor
        self._pool: Optional[Pool] = None
        self._procs: List[Any] = []
        self._lock = threading.Lock()
        self.poll_interval = 0.05

    @property
    def is_warm(self) -> bool:
        """``True`` once the processes have been started."""
        return self._pool is not None

    def start(self) -> None:
        """Starts the worker processes (idempotent)."""
        with self._lock:
            if self._pool is not None:
                return
            ctx = mp.get_context("spawn")
            logger.info("Starting %d spawn workers (%s)", self.n_workers, self.source.location)
            self._pool = ctx.Pool(
                processes=self.n_workers,
                initializer=_init_worker,
                initargs=(self.source, self.extractor),
            )
            self._procs = list(getattr(self._pool, "_pool", []))

    def worker_pids(self) -> List[int]:
        """Returns the pids of the live worker processes."""
        if self._pool is None:
            return []
        procs = getattr(self._pool, "_pool", [])
        return [p.pid for p in procs if p.pid is not None and p.is_alive()]

    def _crashed_worker(self) -> Optional[Any]:
        """Returns a watched worker that has exited, if any; starts watching new ones."""
        for proc in list(getattr(self._pool, "_pool", [])):
            if proc not in self._procs and not _is_dead(proc):
                self._procs.append(proc)
        for proc in self._procs:
            if _is_dead(proc):
                return proc
        return None

    def map_chunks(self, chunks: Sequence[Sequence[str]]) -> Iterator[ChunkResult]:
        """Processes chunks in parallel, yielding results in submission order.

        All chunks are submitted up front; results are awaited in order while the
        original worker processes are watched. ``multiprocessing.Pool`` silently
        replaces a dead worker and the task it was running is lost forever, so a
        plain ``imap`` would hang: here a dead worker raises
        :class:`WorkerCrashedError` and the pool is torn down.

        Args:
            chunks: Lists of texts (one task each).

        Yields:
            One :class:`ChunkResult` per chunk, in the same order.

        Raises:
            WorkerCrashedError: If a worker process died.
            WorkerError: If a task raised (including worker initialization errors).
        """
        if self._pool is not None and any(_is_dead(p) for p in self._procs):
            # A worker died while idle. It may have been killed while holding the
            # task-queue lock, which would deadlock every replacement: restart cleanly.
            logger.warning("A worker died while idle: restarting the pool")
            self.close(timeout=2.0, force=True)
        self.start()
        assert self._pool is not None
        pending = [self._pool.apply_async(_process_chunk, (list(chunk),)) for chunk in chunks]
        for res in pending:
            while not res.ready():
                res.wait(self.poll_interval)
                dead = self._crashed_worker()
                if dead is not None and not res.ready():
                    code = dead.exitcode
                    logger.error("Worker pid=%s died with exit code %s: resetting pool", dead.pid, code)
                    self.close(timeout=2.0, force=True)
                    raise WorkerCrashedError(f"worker pid={dead.pid} died (exit code {code})")
            try:
                yield res.get()
            except (WorkerError, ExtractorError):
                raise
            except Exception as exc:  # noqa: BLE001 - surface with context
                raise WorkerError(f"worker task failed: {type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _hard_terminate(pool: Pool, procs: List[Any], timeout: float) -> None:
        """Kills every worker, then tears the pool down without risking a deadlock.

        A worker killed while waiting for a task dies holding the task queue's
        read lock, and ``Pool.terminate()`` would block forever trying to take it.
        So workers are killed first, the orphaned lock is released, and
        ``terminate()`` runs with a timeout.
        """
        for proc in procs:
            if proc.exitcode is None:
                proc.kill()
        for proc in procs:
            proc.join(timeout=2.0)
        rlock = getattr(getattr(pool, "_inqueue", None), "_rlock", None)
        if rlock is not None:
            try:
                if rlock.acquire(block=False):
                    rlock.release()
                else:  # held by a dead worker: no live process can own it any more
                    rlock.release()
            except (ValueError, OSError) as exc:
                logger.debug("Could not reset task-queue lock: %s", exc)
        if not _run_with_timeout(pool.terminate, timeout):
            logger.warning("Pool.terminate() did not return in %.1fs; pool abandoned", timeout)

    def close(self, timeout: float = 10.0, force: bool = False) -> None:
        """Stops the workers gracefully, terminating them after ``timeout`` seconds.

        Every process is joined (reaped), so no zombie is left behind.

        Args:
            timeout: Seconds to wait for a graceful shutdown.
            force: Terminate immediately (used after a crash, when lost tasks
                would make a graceful join wait forever).
        """
        with self._lock:
            pool, self._pool = self._pool, None
            originals, self._procs = self._procs, []
        if pool is None:
            return
        procs = list({id(p): p for p in [*originals, *getattr(pool, "_pool", [])]}.values())
        graceful = False
        if not force and not any(_is_dead(p) for p in procs):
            try:
                pool.close()
                graceful = _run_with_timeout(pool.join, timeout)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error while closing pool gracefully: %s", exc)
        if not graceful:
            self._hard_terminate(pool, procs, timeout)
        for proc in procs:  # belt and braces: reap anything still around
            if proc.exitcode is None:
                proc.kill()
            proc.join(timeout=1.0)
        logger.info("Worker pool closed")
