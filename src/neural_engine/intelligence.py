"""Performance Intelligence: persistent run history on SQLite."""

from __future__ import annotations

import logging
import sqlite3
import statistics
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Hashable, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path.home() / ".cache" / "spacy_neural_engine" / "profiles.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    engine_version TEXT NOT NULL,
    spacy_version TEXT NOT NULL,
    model_name TEXT NOT NULL,
    pipeline_signature TEXT NOT NULL,
    hw_fingerprint TEXT NOT NULL,
    mode TEXT NOT NULL,
    used_bypass INTEGER NOT NULL,
    n_workers INTEGER NOT NULL,
    batch_size INTEGER NOT NULL,
    doc_count INTEGER NOT NULL,
    unique_doc_count INTEGER NOT NULL,
    avg_doc_len REAL NOT NULL,
    duration_sec REAL NOT NULL,
    throughput_dps REAL NOT NULL,
    peak_ram_mb REAL NOT NULL,
    workload TEXT NOT NULL DEFAULT 'doc',
    pool_startup_sec REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_runs_lookup
    ON runs (hw_fingerprint, pipeline_signature, mode);
CREATE TABLE IF NOT EXISTS worker_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    hw_fingerprint TEXT NOT NULL,
    pipeline_signature TEXT NOT NULL,
    rss_mb REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_worker_memory_lookup
    ON worker_memory (hw_fingerprint, pipeline_signature);
"""

#: Measurements considered when estimating the RAM of one worker.
WORKER_MEMORY_WINDOW = 5

_V11_COLUMNS = {
    "workload": "TEXT NOT NULL DEFAULT 'doc'",
    "pool_startup_sec": "REAL NOT NULL DEFAULT 0",
}

#: Minimum and maximum ratio for a historical batch to count as "similar".
SIMILARITY_RATIO = 2.0

#: Runs of one configuration needed before it is compared: one run can be off by 10-20%.
MIN_RUNS = 3
#: Most recent runs of a configuration that count, so the history follows the machine.
RUN_WINDOW = 15


def _medians(rows: Iterable[Tuple[Hashable, float]], min_runs: int = 1) -> Dict[Hashable, float]:
    """Median of the last :data:`RUN_WINDOW` values of each key (rows: most recent first)."""
    values: Dict[Hashable, List[float]] = {}
    for key, value in rows:
        kept = values.setdefault(key, [])
        if len(kept) < RUN_WINDOW:
            kept.append(float(value))
    return {key: statistics.median(kept) for key, kept in values.items() if len(kept) >= min_runs}


@dataclass
class RunRecord:
    """One row of the ``runs`` table (``id`` excluded).

    ``workload`` is ``"doc"`` or ``"extractor"`` (they have different IPC costs).
    ``pool_startup_sec`` is the worker start-up time paid inside the call; it is
    already excluded from ``throughput_dps`` so configurations compare fairly.
    """

    engine_version: str
    spacy_version: str
    model_name: str
    pipeline_signature: str
    hw_fingerprint: str
    mode: str
    used_bypass: bool
    n_workers: int
    batch_size: int
    doc_count: int
    unique_doc_count: int
    avg_doc_len: float
    duration_sec: float
    throughput_dps: float
    peak_ram_mb: float
    workload: str = "doc"
    pool_startup_sec: float = 0.0
    timestamp: float = field(default_factory=time.time)


class PerformanceIntelligence:
    """Reads and writes the historical performance profile.

    A short-lived connection is opened per operation: this keeps the object
    picklable/thread-agnostic and the cost (~0.1 ms) is negligible compared to
    an NLP run. Every error is logged and swallowed, because profiling must never
    break document processing.

    Args:
        db_path: SQLite file path. Defaults to ``~/.cache/spacy_neural_engine/profiles.db``.
    """

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA)
            # v1.0 databases: add the columns introduced in v1.1
            existing = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
            for column, ddl in _V11_COLUMNS.items():
                if column not in existing:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {ddl}")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=5.0)

    def record_run(self, record: RunRecord) -> None:
        """Stores one run with a single INSERT.

        Args:
            record: Metrics of the finished ``process()`` call.
        """
        data = asdict(record)
        data["used_bypass"] = int(bool(data["used_bypass"]))
        cols = ", ".join(data)
        marks = ", ".join(f":{k}" for k in data)
        try:
            with closing(self._connect()) as conn, conn:
                conn.execute(f"INSERT INTO runs ({cols}) VALUES ({marks})", data)
        except sqlite3.Error as exc:
            logger.warning("Could not record run in %s: %s", self.db_path, exc)

    def get_best_config(
        self,
        hw_fingerprint: str,
        pipeline_signature: str,
        mode: str,
        max_workers: Optional[int] = None,
    ) -> Optional[Tuple[int, int]]:
        """Returns the historically best ``(n_workers, batch_size)``.

        Only pool runs (no bypass) are considered. A configuration needs
        :data:`MIN_RUNS` runs, and the configurations are ranked by their median
        characters per second (not documents, so different text lengths compare fairly).

        Args:
            hw_fingerprint: Hardware fingerprint.
            pipeline_signature: Pipeline signature.
            mode: Engine mode.
            max_workers: Optional upper bound (RAM/core constraint) on ``n_workers``.

        Returns:
            ``(n_workers, batch_size)`` or ``None`` when no configuration has enough runs.
        """
        query = (
            "SELECT n_workers, batch_size, throughput_dps * avg_doc_len FROM runs "
            "WHERE hw_fingerprint=? AND pipeline_signature=? AND mode=? AND used_bypass=0 "
            "AND throughput_dps>0 "
        )
        params: list = [hw_fingerprint, pipeline_signature, mode]
        if max_workers is not None:
            query += "AND n_workers<=? "
            params.append(int(max_workers))
        query += "ORDER BY id DESC"
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(query, params).fetchall()
        except sqlite3.Error as exc:
            logger.warning("History lookup failed: %s", exc)
            return None
        speeds = _medians((((int(n), int(batch)), cps) for n, batch, cps in rows), MIN_RUNS)
        return max(speeds, key=lambda config: speeds[config]) if speeds else None  # type: ignore[return-value]

    def worker_stats(
        self,
        hw_fingerprint: str,
        pipeline_signature: str,
        mode: str,
        workload: Optional[str] = None,
        min_docs: int = 0,
    ) -> dict[int, float]:
        """Median characters per second of pool runs, by worker count.

        Args:
            hw_fingerprint: Hardware fingerprint.
            pipeline_signature: Pipeline signature.
            mode: Engine mode.
            workload: ``"doc"`` / ``"extractor"`` filter (``None`` = all).
            min_docs: Ignore runs that processed fewer documents.

        Returns:
            ``{n_workers: chars_per_sec}`` for the worker counts with at least
            :data:`MIN_RUNS` pool runs.
        """
        query = (
            "SELECT n_workers, throughput_dps * avg_doc_len FROM runs "
            "WHERE hw_fingerprint=? AND pipeline_signature=? AND mode=? AND used_bypass=0 "
            "AND n_workers>0 AND throughput_dps>0 AND unique_doc_count>=? "
        )
        params: list = [hw_fingerprint, pipeline_signature, mode, int(min_docs)]
        if workload is not None:
            query += "AND workload=? "
            params.append(workload)
        query += "ORDER BY id DESC"
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(query, params).fetchall()
        except sqlite3.Error as exc:
            logger.warning("Worker stats lookup failed: %s", exc)
            return {}
        return _medians(((int(n), cps) for n, cps in rows), MIN_RUNS)  # type: ignore[return-value]

    def should_bypass(
        self,
        hw_fingerprint: str,
        pipeline_signature: str,
        doc_count: int,
        avg_doc_len: float,
    ) -> Optional[bool]:
        """Decides from history whether native ``nlp.pipe()`` beats the pool.

        Runs with a similar size (``doc_count`` and ``avg_doc_len`` within a factor
        :data:`SIMILARITY_RATIO`) are compared via the estimated latency
        ``doc_count / median_throughput`` of each execution path.

        Args:
            hw_fingerprint: Hardware fingerprint.
            pipeline_signature: Pipeline signature.
            doc_count: Number of documents that would be processed.
            avg_doc_len: Average document length in characters.

        Returns:
            ``True``/``False`` when both paths have history, ``None`` otherwise.
        """
        if doc_count <= 0:
            return True
        r = SIMILARITY_RATIO
        avg = max(avg_doc_len, 1.0)
        query = (
            "SELECT used_bypass, throughput_dps FROM runs "
            "WHERE hw_fingerprint=? AND pipeline_signature=? "
            "AND unique_doc_count BETWEEN ? AND ? AND avg_doc_len BETWEEN ? AND ? "
            "AND throughput_dps > 0 ORDER BY id DESC"
        )
        params = (
            hw_fingerprint,
            pipeline_signature,
            doc_count / r,
            doc_count * r,
            avg / r,
            avg * r,
        )
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(query, params).fetchall()
        except sqlite3.Error as exc:
            logger.warning("Bypass lookup failed: %s", exc)
            return None
        stats = _medians((bool(bypass), dps) for bypass, dps in rows)
        if True not in stats or False not in stats:
            return None
        native_latency = doc_count / stats[True]
        pool_latency = doc_count / stats[False]
        return native_latency <= pool_latency

    def record_worker_memory(self, hw_fingerprint: str, pipeline_signature: str, rss_mb: float) -> None:
        """Stores the measured RSS of the largest worker after a pool run.

        Args:
            hw_fingerprint: Hardware fingerprint.
            pipeline_signature: Pipeline signature.
            rss_mb: Resident memory of the biggest worker, in MB.
        """
        if rss_mb <= 0:
            return
        try:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    "INSERT INTO worker_memory (timestamp, hw_fingerprint, pipeline_signature, rss_mb) "
                    "VALUES (?, ?, ?, ?)",
                    (time.time(), hw_fingerprint, pipeline_signature, float(rss_mb)),
                )
        except sqlite3.Error as exc:
            logger.warning("Could not record worker memory in %s: %s", self.db_path, exc)

    def worker_memory_mb(self, hw_fingerprint: str, pipeline_signature: str) -> Optional[float]:
        """Measured RAM of one worker: the maximum of the last few measurements.

        Args:
            hw_fingerprint: Hardware fingerprint.
            pipeline_signature: Pipeline signature.

        Returns:
            MB, or ``None`` when this pipeline was never measured on this machine.
        """
        query = (
            "SELECT MAX(rss_mb) FROM (SELECT rss_mb FROM worker_memory "
            "WHERE hw_fingerprint=? AND pipeline_signature=? ORDER BY id DESC LIMIT ?)"
        )
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(query, (hw_fingerprint, pipeline_signature, WORKER_MEMORY_WINDOW)).fetchone()
        except sqlite3.Error as exc:
            logger.warning("Worker memory lookup failed: %s", exc)
            return None
        return float(row[0]) if row and row[0] is not None else None

    def count_runs(self) -> int:
        """Returns the number of stored runs (diagnostics/testing)."""
        try:
            with closing(self._connect()) as conn:
                return int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        except sqlite3.Error:
            return 0
