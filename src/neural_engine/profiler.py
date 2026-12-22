"""Resource Profiler: hardware detection, hardware fingerprint and pipeline signature."""

from __future__ import annotations

import hashlib
import logging
import platform
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional, Sequence

import psutil

if TYPE_CHECKING:  # pragma: no cover
    from spacy.language import Language

logger = logging.getLogger(__name__)

ENGINE_VERSION = "2.1.1"
_MB = 1024 * 1024
_GB = 1024 * 1024 * 1024


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of the machine resources relevant to scheduling.

    Attributes:
        physical_cores: Number of physical CPU cores (falls back to logical).
        logical_cores: Number of logical CPU cores.
        total_ram_mb: Total system RAM in MB.
        available_ram_mb: RAM available at detection time in MB.
        cpu_arch: CPU architecture string (e.g. ``x86_64``).
        hw_fingerprint: Deterministic hash identifying the hardware class.
    """

    physical_cores: int
    logical_cores: int
    total_ram_mb: float
    available_ram_mb: float
    cpu_arch: str
    hw_fingerprint: str


class ResourceProfiler:
    """Detects CPU/RAM resources through ``psutil``."""

    @staticmethod
    def detect() -> HardwareProfile:
        """Detects the current hardware profile.

        Returns:
            A populated :class:`HardwareProfile`.
        """
        logical = psutil.cpu_count(logical=True) or 1
        physical = psutil.cpu_count(logical=False) or logical
        vm = psutil.virtual_memory()
        arch = platform.machine() or "unknown"
        fingerprint = ResourceProfiler.hw_fingerprint(physical, vm.total, arch)
        profile = HardwareProfile(
            physical_cores=int(physical),
            logical_cores=int(logical),
            total_ram_mb=vm.total / _MB,
            available_ram_mb=vm.available / _MB,
            cpu_arch=arch,
            hw_fingerprint=fingerprint,
        )
        logger.debug("Detected hardware profile: %s", profile)
        return profile

    @staticmethod
    def hw_fingerprint(physical_cores: int, total_ram_bytes: int, cpu_arch: str) -> str:
        """Builds a deterministic hardware fingerprint.

        Args:
            physical_cores: Physical core count.
            total_ram_bytes: Total RAM in bytes (rounded to the nearest GB).
            cpu_arch: CPU architecture string.

        Returns:
            A 16-hex-char blake2b digest.
        """
        ram_gb = int(round(total_ram_bytes / _GB))
        payload = f"{physical_cores}|{ram_gb}|{cpu_arch}".encode("utf-8")
        return hashlib.blake2b(payload, digest_size=8).hexdigest()

    @staticmethod
    def available_ram_mb() -> float:
        """Returns the currently available system RAM in MB."""
        return psutil.virtual_memory().available / _MB

    @staticmethod
    def process_tree_rss_mb(pids: Iterable[int]) -> float:
        """Sums the RSS of the given processes, ignoring the ones that vanished.

        Args:
            pids: Process ids to measure.

        Returns:
            Total resident memory in MB.
        """
        total = 0
        for pid in pids:
            try:
                total += psutil.Process(pid).memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return total / _MB

    @staticmethod
    def max_rss_mb(pids: Iterable[int]) -> float:
        """Largest RSS among the given processes, ignoring the ones that vanished.

        Args:
            pids: Process ids to measure.

        Returns:
            Resident memory of the biggest process in MB (0 when none is alive).
        """
        best = 0
        for pid in pids:
            try:
                best = max(best, psutil.Process(pid).memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return best / _MB


def pipeline_signature(
    nlp: "Language", engine_version: str = ENGINE_VERSION, components: Optional[Sequence[str]] = None
) -> str:
    """Computes a unique signature for a spaCy pipeline.

    The hash covers ``(spacy.__version__, engine_version, meta name, meta version,
    tuple(pipe_names))`` so cache entries and historical profiles never mix
    results of different pipelines.

    Args:
        nlp: The spaCy ``Language`` object.
        engine_version: Engine version string.
        components: Components that actually run (projection); default ``nlp.pipe_names``.

    Returns:
        A 16-hex-char blake2b digest.
    """
    import spacy

    meta = nlp.meta or {}
    parts = (
        spacy.__version__,
        engine_version,
        f"{meta.get('lang', nlp.lang)}_{meta.get('name', 'pipeline')}",
        str(meta.get("version", "0.0.0")),
        tuple(nlp.pipe_names if components is None else components),
    )
    return hashlib.blake2b(repr(parts).encode("utf-8"), digest_size=8).hexdigest()
