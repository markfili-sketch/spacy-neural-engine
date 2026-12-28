"""Persistent Worker Pool: spawn-based processes that load spaCy once and stay alive.

Since v1.1 the pool no longer uses ``multiprocessing.Pool``. Every worker owns a
private duplex pipe, so there is no shared task-queue lock: a worker that dies
(while idle or busy) cannot block the others, crashes are detected through the
process sentinel, and no private attribute of the standard library is used.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import psutil

from .adapter import ModelSource

logger = logging.getLogger(__name__)

#: Tasks queued per worker at the same time (one running, one ready to go).
PREFETCH_PER_WORKER = 2
#: Seconds between liveness checks while waiting for results.
POLL_INTERVAL = 0.2


class WorkerError(RuntimeError):
    """Raised in the main process when a worker fails to initialize or process."""


class ExtractorError(RuntimeError):
    """The user extractor raised inside a worker (a bug in user code, not a pool failure)."""


class WorkerCrashedError(WorkerError):
    """A worker process died (segfault, OOM kill, ``os._exit``...) while it had work."""


class WorkerHungError(WorkerCrashedError):
    """A worker stayed alive but returned nothing for ``task_timeout`` seconds; it was killed.

    Attributes:
        task_id: Position of the chunk it was working on, in the call to ``map_chunks``.
        documents: Positions, in the list given to ``process()``, of the documents of that task:
            one of them is probably the cause. Set by the engine.
    """

    def __init__(self, message: str, task_id: Optional[int] = None) -> None:
        super().__init__(message)
        self.task_id = task_id
        self.documents: List[int] = []


class ModelMismatchError(WorkerError):
    """The installed package a worker loaded differs from the caller's ``nlp`` (fingerprint)."""


@dataclass
class ChunkResult:
    """What a worker sends back for one task.

    Attributes:
        kind: ``"docbin"`` (payload = DocBin bytes) or ``"extracted"`` (payload = list).
        payload: Serialized documents or extractor results, in task order.
        n_docs: Number of documents in the task.
        tensors: ``doc.tensor`` arrays (one per doc) when tensor transfer is enabled.
    """

    kind: str
    payload: Any
    n_docs: int
    tensors: Optional[List[Any]] = None


# ----------------------------------------------------------------- worker side
def _process_texts(
    nlp: Any, texts: Sequence[str], extractor: Optional[Callable[[Any], Any]], include_tensors: bool
) -> ChunkResult:
    """Runs ``nlp.pipe`` on a chunk and serializes the output."""
    docs = list(nlp.pipe(texts, batch_size=max(1, min(len(texts), 256))))
    if extractor is not None:
        out = []
        for doc in docs:
            try:
                out.append(extractor(doc))
            except Exception as exc:  # noqa: BLE001 - re-raised with context in the main process
                raise ExtractorError(
                    f"extractor failed on {doc.text[:60]!r}: {type(exc).__name__}: {exc}"
                ) from None
        return ChunkResult("extracted", out, len(texts))
    from spacy.tokens import DocBin

    tensors = [doc.tensor for doc in docs] if include_tensors else None
    return ChunkResult("docbin", DocBin(docs=docs, store_user_data=True).to_bytes(), len(texts), tensors)


def _receive_tasks(conn: Connection, tasks: "queue.SimpleQueue[Any]") -> None:
    """Reads tasks from the pipe in a background thread of the worker.

    The main process sends the next task while the worker is still busy. If nobody
    read it, a task larger than the pipe buffer would block the main process in
    ``send`` while the worker blocks sending a large result: a deadlock.
    """
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):  # main process went away
            message = None
        tasks.put(message)
        if message is None:
            return


def _worker_main(
    conn: Connection,
    source: ModelSource,
    extractor: Optional[Callable[[Any], Any]],
    include_tensors: bool,
) -> None:
    """Entry point of a worker process: load once, then serve tasks until told to stop."""
    import os

    try:
        import spacy

        nlp = spacy.load(source.location, disable=list(source.disable))
        if source.fingerprint is not None:
            from .adapter import model_fingerprint

            loaded = model_fingerprint(nlp)
            if loaded != source.fingerprint:
                try:
                    conn.send(("model_mismatch", None, f"{source.location}: fingerprint {loaded} != {source.fingerprint}"))
                finally:
                    conn.close()
                return
    except BaseException as exc:  # noqa: BLE001 - reported to the main process
        try:
            conn.send(("init_error", None, f"{type(exc).__name__}: {exc}"))
        finally:
            conn.close()
        return
    conn.send(("ready", None, os.getpid()))
    tasks: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
    threading.Thread(target=_receive_tasks, args=(conn, tasks), daemon=True).start()
    while True:
        message = tasks.get()
        if message is None:
            break
        task_id, texts = message
        try:
            result = _process_texts(nlp, texts, extractor, include_tensors)
            conn.send(("ok", task_id, result))
        except ExtractorError as exc:
            conn.send(("extractor_error", task_id, str(exc)))
        except Exception as exc:  # noqa: BLE001 - never kill the worker for one task
            conn.send(("error", task_id, f"{type(exc).__name__}: {exc}"))
    conn.close()


# ------------------------------------------------------------------ main side
@dataclass
class _Worker:
    """Main-process handle of one worker."""

    process: Any
    conn: Connection
    ready: bool = False
    inflight: Set[int] = field(default_factory=set)
    #: Set when the pool saw this worker fail; it is replaced before the next task.
    broken: bool = False
    #: ``perf_counter`` of the last progress (task handed out to an idle worker, or result).
    last_progress: float = 0.0

    def is_dead(self) -> bool:
        if self.broken:
            return True
        # The sentinel becomes ready when the process ends, even if someone else
        # (e.g. psutil.wait) already reaped it and exitcode can no longer be read.
        # It can lag a few milliseconds behind the kernel, so /proc is checked too.
        if wait([self.process.sentinel], timeout=0):
            return True
        try:
            return psutil.Process(self.process.pid).status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True
        except psutil.Error:
            return False


class PersistentWorkerPool:
    """A lazily started, persistent pool of ``spawn`` worker processes.

    Args:
        source: How workers load the pipeline (never the pickled ``nlp``).
        n_workers: Number of worker processes.
        extractor: Optional picklable callable run inside the workers.
        include_tensors: Also send ``doc.tensor`` back (exact ``Doc`` compatibility).
        task_timeout: Watchdog. A worker that has work but returns nothing for this
            many seconds is killed and :class:`WorkerHungError` is raised. ``None``
            disables it.
    """

    def __init__(
        self,
        source: ModelSource,
        n_workers: int,
        extractor: Optional[Callable[[Any], Any]] = None,
        include_tensors: bool = True,
        task_timeout: Optional[float] = None,
    ) -> None:
        if task_timeout is not None and task_timeout <= 0:
            raise ValueError("task_timeout must be positive or None")
        self.source = source
        self.n_workers = max(1, int(n_workers))
        self.extractor = extractor
        self.include_tensors = include_tensors
        self.task_timeout = task_timeout
        self._workers: List[_Worker] = []
        self._lock = threading.Lock()
        self._task_ids = itertools.count()
        self._ctx = mp.get_context("spawn")

    # -------------------------------------------------------------- lifecycle
    @property
    def is_warm(self) -> bool:
        """``True`` once the processes have been started."""
        return bool(self._workers)

    def _spawn_worker(self) -> _Worker:
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_worker_main,
            args=(child_conn, self.source, self.extractor, self.include_tensors),
            name="neural-engine-worker",
            daemon=True,
        )
        proc.start()
        child_conn.close()
        return _Worker(proc, parent_conn)

    def start(self) -> None:
        """Starts the worker processes (idempotent)."""
        with self._lock:
            if self._workers:
                return
            logger.info("Starting %d spawn workers (%s)", self.n_workers, self.source.location)
            self._workers = [self._spawn_worker() for _ in range(self.n_workers)]

    def ensure_ready(self, timeout: float = 300.0) -> float:
        """Starts the workers if needed and waits until every one has loaded the model.

        Args:
            timeout: Maximum seconds to wait.

        Returns:
            Seconds spent waiting (0 when the pool was already ready).

        Raises:
            WorkerError: If a worker failed to initialize or the timeout expired.
            WorkerCrashedError: If a worker died while loading.
        """
        t0 = time.perf_counter()
        if self._workers:
            self._replace_idle_dead_workers()
        self.start()
        deadline = t0 + timeout
        while not all(w.ready for w in self._workers):
            if time.perf_counter() > deadline:
                raise WorkerError(f"workers not ready after {timeout:.0f}s")
            waiting = [w for w in self._workers if not w.ready]
            by_conn = {w.conn: w for w in waiting}
            by_sentinel = {w.process.sentinel: w for w in waiting}
            # messages first: a worker that refuses the model writes why, then exits
            ready = sorted(wait(list(by_conn) + list(by_sentinel), timeout=POLL_INTERVAL), key=lambda o: o not in by_conn)
            for obj in ready:
                worker = by_conn.get(obj)
                if worker is not None:
                    try:
                        status, _, value = worker.conn.recv()
                    except (EOFError, OSError):
                        raise self._crash(worker, "connection closed") from None
                    self._check_init_status(worker, status, value)
                    worker.ready = worker.ready or status == "ready"
                elif not by_sentinel[obj].ready:
                    raise self._crash(by_sentinel[obj], "process exited while loading")
        return time.perf_counter() - t0

    def resize(self, n_workers: int) -> None:
        """Changes the pool size; the new pool starts lazily on the next task."""
        n_workers = max(1, int(n_workers))
        if n_workers == self.n_workers:
            return
        logger.info("Resizing worker pool %d -> %d", self.n_workers, n_workers)
        self.close(timeout=5.0)
        self.n_workers = n_workers

    def worker_pids(self) -> List[int]:
        """Returns the pids of the live worker processes."""
        return [w.process.pid for w in self._workers if w.process.pid is not None and not w.is_dead()]

    def _replace_idle_dead_workers(self) -> None:
        """Replaces workers that died while idle: no task was lost, so this is transparent."""
        for i, worker in enumerate(self._workers):
            if worker.is_dead():
                logger.warning("Worker pid=%s died while idle: replacing it", worker.process.pid)
                self._reap(worker, timeout=1.0)
                self._workers[i] = self._spawn_worker()

    # -------------------------------------------------------------- execution
    def map_chunks(self, chunks: Sequence[Sequence[str]]) -> Iterator[ChunkResult]:
        """Processes chunks in parallel, yielding results in submission order.

        Each worker receives at most :data:`PREFETCH_PER_WORKER` tasks at a time,
        always the next chunk in order, so the heaviest chunks (sorted first by the
        engine) start first.

        Args:
            chunks: Lists of texts (one task each).

        Yields:
            One :class:`ChunkResult` per chunk, in the same order.

        Raises:
            WorkerCrashedError: If a worker process died while it had work.
            WorkerError: If a worker failed to initialize or a task failed.
            ExtractorError: If the user extractor raised inside a worker.
        """
        if self._workers:
            self._replace_idle_dead_workers()
        self.start()
        pending: Deque[Tuple[int, Sequence[str]]] = deque((next(self._task_ids), list(c)) for c in chunks)
        order = [task_id for task_id, _ in pending]
        expected = set(order)
        results: Dict[int, ChunkResult] = {}
        next_pos = 0

        while next_pos < len(order):
            # 1. hand out work to ready workers with free slots
            for worker in self._workers:
                while pending and worker.ready and len(worker.inflight) < PREFETCH_PER_WORKER:
                    if not worker.inflight:
                        worker.last_progress = time.perf_counter()
                    task_id, texts = pending.popleft()
                    try:
                        worker.conn.send((task_id, texts))
                    except (BrokenPipeError, OSError) as exc:
                        raise self._crash(worker, f"could not send task: {exc}") from exc
                    worker.inflight.add(task_id)

            # 2. wait for messages or deaths
            by_conn = {w.conn: w for w in self._workers}
            by_sentinel = {w.process.sentinel: w for w in self._workers}
            ready = wait(list(by_conn) + list(by_sentinel), timeout=POLL_INTERVAL)
            for obj in ready:  # messages first: a worker may answer, then exit
                worker = by_conn.get(obj)
                if worker is None:
                    continue
                try:
                    status, task_id, value = worker.conn.recv()
                except (EOFError, OSError):
                    raise self._crash(worker, "connection closed") from None
                if status == "ready":
                    worker.ready = True
                    continue
                self._check_init_status(worker, status, value)
                worker.inflight.discard(task_id)
                worker.last_progress = time.perf_counter()
                if task_id not in expected:
                    continue  # stale result of an earlier, aborted call
                if status == "ok":
                    results[task_id] = value
                elif status == "extractor_error":
                    raise ExtractorError(value)
                else:
                    raise WorkerError(f"worker task failed: {value}")
            for obj in ready:
                worker = by_sentinel.get(obj)
                if worker is not None and (worker.inflight or not worker.ready):
                    raise self._crash(worker, "process exited")
            try:
                self._check_hung()
            except WorkerHungError as exc:  # report the position of the chunk, not the internal id
                exc.task_id = order.index(exc.task_id) if exc.task_id in expected else None
                raise

            # 3. yield every result that is now in order
            while next_pos < len(order) and order[next_pos] in results:
                yield results.pop(order[next_pos])
                next_pos += 1

    @staticmethod
    def _check_init_status(worker: _Worker, status: str, value: Any) -> None:
        if status == "init_error":
            raise WorkerError(f"worker initialization failed: {value}")
        if status == "model_mismatch":
            worker.broken = True
            raise ModelMismatchError(f"installed model differs from the caller's pipeline ({value})")

    def _check_hung(self) -> None:
        """Watchdog: kills a worker that is alive, has work and made no progress."""
        if self.task_timeout is None:
            return
        now = time.perf_counter()
        for worker in self._workers:
            if worker.inflight and now - worker.last_progress > self.task_timeout:
                worker.broken = True
                pid = worker.process.pid
                logger.error("Worker pid=%s returned nothing for %.0fs: killing it", pid, self.task_timeout)
                worker.process.kill()
                worker.process.join(1.0)
                raise WorkerHungError(
                    f"worker pid={pid} made no progress for {self.task_timeout:.0f}s (task_timeout) and was killed",
                    min(worker.inflight),  # tasks are served in order: the first is the one running
                )

    def _crash(self, worker: _Worker, reason: str) -> WorkerCrashedError:
        worker.broken = True
        code = worker.process.exitcode
        logger.error("Worker pid=%s died (%s, exit code %s)", worker.process.pid, reason, code)
        return WorkerCrashedError(f"worker pid={worker.process.pid} died (exit code {code})")

    # -------------------------------------------------------------- shutdown
    @staticmethod
    def _reap(worker: _Worker, timeout: float) -> None:
        proc = worker.process
        proc.join(timeout)
        if proc.is_alive():
            proc.terminate()
            proc.join(1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(1.0)
        try:
            worker.conn.close()
        except OSError:
            pass

    def close(self, timeout: float = 10.0, force: bool = False) -> None:
        """Stops the workers, terminating any that do not exit within ``timeout``.

        Every process is joined (reaped), so no zombie is left behind.

        Args:
            timeout: Seconds to wait for a graceful shutdown.
            force: Skip the graceful shutdown (used after a failure).
        """
        with self._lock:
            workers, self._workers = self._workers, []
        if not workers:
            return
        if not force:
            for worker in workers:
                try:
                    worker.conn.send(None)
                except (BrokenPipeError, OSError):
                    pass
        for worker in workers:
            if force and worker.process.is_alive():
                worker.process.terminate()
            self._reap(worker, timeout=0.5 if force else timeout)
        logger.info("Worker pool closed")
