"""Input Manager: validation, deduplication, length sorting and chunking."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

def text_hash(text: str) -> str:
    """Returns the blake2b (128-bit) hex digest of a text."""
    return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).hexdigest()


@dataclass
class PreparedInput:
    """Deduplicated view of a ``process()`` input.

    Attributes:
        unique_texts: Unique texts, in first-occurrence order.
        unique_hashes: Hash of each unique text.
        inverse: For each original position, the index into ``unique_texts``.
        total_chars: Characters across the unique texts.
    """

    unique_texts: List[str]
    unique_hashes: List[str]
    inverse: List[int]
    total_chars: int

    @property
    def doc_count(self) -> int:
        """Number of original documents."""
        return len(self.inverse)

    @property
    def unique_count(self) -> int:
        """Number of unique documents."""
        return len(self.unique_texts)

    @property
    def avg_doc_len(self) -> float:
        """Mean length of the unique texts in characters."""
        return self.total_chars / self.unique_count if self.unique_texts else 0.0


class InputManager:
    """Prepares inputs for execution (dedup, ordering, chunking)."""

    @staticmethod
    def prepare(texts: Sequence[str]) -> PreparedInput:
        """Validates and deduplicates the input texts.

        Args:
            texts: Input texts.

        Returns:
            The :class:`PreparedInput`.

        Raises:
            TypeError: If an item is not a ``str``.
        """
        seen: Dict[str, int] = {}
        unique_texts: List[str] = []
        unique_hashes: List[str] = []
        inverse: List[int] = []
        total = 0
        for pos, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"document at position {pos} is {type(text).__name__}, expected str")
            h = text_hash(text)
            idx = seen.get(h)
            if idx is None:
                idx = len(unique_texts)
                seen[h] = idx
                unique_texts.append(text)
                unique_hashes.append(h)
                total += len(text)
            inverse.append(idx)
        return PreparedInput(unique_texts, unique_hashes, inverse, total)

    @staticmethod
    def sort_by_length(indices: Sequence[int], texts: Sequence[str], descending: bool = False) -> List[int]:
        """Sorts indices by text length (stable), to reduce intra-batch variance.

        Args:
            indices: Indices into ``texts``.
            texts: The texts.
            descending: Longest first. Used for the worker pool so the heaviest
                chunks start first (LPT scheduling) and no long chunk is left as
                a straggler at the end.

        Returns:
            The sorted indices.
        """
        return sorted(indices, key=lambda i: len(texts[i]), reverse=descending)

    @staticmethod
    def make_chunks(
        items: Sequence[int],
        batch_size: int,
        texts: Optional[Sequence[str]] = None,
        max_chars: Optional[int] = None,
    ) -> List[List[int]]:
        """Splits ``items`` into consecutive chunks, limited in documents and in characters.

        Items are sorted by length, so a limit on the number of documents alone would put
        all the longest ones in the same task, and every worker would wait for it.

        Args:
            items: Indices, in the order they must be processed.
            batch_size: Maximum items per chunk.
            texts: The texts the indices refer to (needed with ``max_chars``).
            max_chars: Maximum characters per chunk; a longer text travels alone.

        Returns:
            The chunks; joined together they give ``items`` back.
        """
        size = max(1, int(batch_size))
        if texts is None or max_chars is None:
            return [list(items[i : i + size]) for i in range(0, len(items), size)]
        chunks: List[List[int]] = []
        chars = 0
        for item in items:
            length = len(texts[item])
            if not chunks or len(chunks[-1]) >= size or chars + length > max_chars:
                chunks.append([])
                chars = 0
            chunks[-1].append(item)
            chars += length
        return chunks
