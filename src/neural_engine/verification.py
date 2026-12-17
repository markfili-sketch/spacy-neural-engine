"""Sampled verification: compares pool results with native spaCy on a few documents."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Sequence

import numpy

#: Absolute tolerance used to compare ``doc.tensor`` arrays.
TENSOR_ATOL = 1e-5
#: Default share of pool-processed documents re-checked when ``verify=True``.
DEFAULT_VERIFY_FRACTION = 0.05
#: Minimum number of documents checked (when that many were processed by the pool).
MIN_VERIFY_DOCS = 8


@dataclass
class Mismatch:
    """One document whose pool result differs from native spaCy.

    Attributes:
        position: Index of the document in the ``process()`` input.
        text: First characters of the text.
        fields: Names of the attributes that differ (``"tokens"``, ``"ents"``...).
    """

    position: int
    text: str
    fields: List[str]


@dataclass
class VerifyReport:
    """Outcome of a sampled verification.

    Attributes:
        checked: Documents re-processed natively and compared.
        mismatches: Documents that differ, with the attributes involved.
    """

    checked: int = 0
    mismatches: List[Mismatch] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` when every checked document matched."""
        return not self.mismatches


def sample_positions(n: int, fraction: float, minimum: int = MIN_VERIFY_DOCS) -> List[int]:
    """Evenly spaced, deterministic sample of ``range(n)``.

    Args:
        n: Population size.
        fraction: Share to sample, in ``(0, 1]``.
        minimum: Lower bound on the sample size.

    Returns:
        Sorted positions.
    """
    if n <= 0:
        return []
    k = min(n, max(minimum, math.ceil(n * fraction)))
    if k >= n:
        return list(range(n))
    step = n / k
    return sorted({int(i * step) for i in range(k)})


def _tensor_equal(a: Any, b: Any) -> bool:
    a_size = getattr(a, "size", 0)
    b_size = getattr(b, "size", 0)
    if not a_size and not b_size:
        return True
    if getattr(a, "shape", None) != getattr(b, "shape", None):
        return False
    return bool(numpy.allclose(numpy.asarray(a), numpy.asarray(b), atol=TENSOR_ATOL))


def doc_differences(pool_doc: Any, native_doc: Any, check_tensor: bool = True) -> List[str]:
    """Attributes on which two ``Doc`` objects differ.

    Args:
        pool_doc: Document produced by the worker pool.
        native_doc: The same text processed by native spaCy.
        check_tensor: Also compare ``doc.tensor``.

    Returns:
        Names of the differing attributes (empty when identical).
    """
    checks = {
        "tokens": lambda d: [(t.text, t.whitespace_) for t in d],
        "tags": lambda d: [(t.tag_, t.pos_) for t in d],
        "morph": lambda d: [str(t.morph) for t in d],
        "lemmas": lambda d: [t.lemma_ for t in d],
        "deps": lambda d: [(t.dep_, t.head.i) for t in d],
        "ents": lambda d: [(e.start, e.end, e.label_) for e in d.ents],
        "sents": lambda d: [t.is_sent_start for t in d],
    }
    diffs = [name for name, get in checks.items() if get(pool_doc) != get(native_doc)]
    if check_tensor and not _tensor_equal(pool_doc.tensor, native_doc.tensor):
        diffs.append("tensor")
    return diffs


def value_differences(pool_value: Any, native_value: Any) -> List[str]:
    """Compares two extractor results (``==``, falling back to ``repr``)."""
    try:
        same = pool_value == native_value
        if not isinstance(same, bool):
            same = bool(numpy.all(same))
    except Exception:  # noqa: BLE001 - incomparable objects
        same = repr(pool_value) == repr(native_value)
    return [] if same else ["extractor_result"]


def compare(
    positions: Sequence[int],
    texts: Sequence[str],
    pool_values: Sequence[Any],
    native_values: Sequence[Any],
    is_doc: bool,
    check_tensor: bool,
) -> VerifyReport:
    """Builds a :class:`VerifyReport` from aligned pool and native results."""
    report = VerifyReport(checked=len(positions))
    for pos, text, got, want in zip(positions, texts, pool_values, native_values):
        fields = doc_differences(got, want, check_tensor) if is_doc else value_differences(got, want)
        if fields:
            report.mismatches.append(Mismatch(pos, text[:60], fields))
    return report
