"""Worker memory estimate, projection dependencies, custom components, long texts, hung workers."""

from __future__ import annotations

import spacy

from neural_engine.adapter import SpacyAdapter


# ---------------------------------------------------------- worker memory estimate
def test_worker_memory_estimate_weighs_files_by_kind():
    """Vectors take in RAM what they take on disk, strings much more (as measured on _md/_lg)."""
    adapter = SpacyAdapter(spacy.blank("it"))
    location = adapter.resolve_model_source().location
    base = adapter.estimate_worker_memory_mb()
    assert 100 < base < 200
    try:
        with open(f"{location}/vocab/vectors", "wb") as file:
            file.truncate(500 * 1024 * 1024)  # sparse: takes no space
        assert abs(adapter.estimate_worker_memory_mb() - base - 500) < 1
        with open(f"{location}/vocab/key2row", "wb") as file:
            file.truncate(10 * 1024 * 1024)
        assert abs(adapter.estimate_worker_memory_mb() - base - 620) < 1
    finally:
        adapter.cleanup()
