"""Shared fixtures: fast, deterministic blank pipelines (no model download)."""

from __future__ import annotations

import os
from typing import Any, List

import pytest
import spacy
from spacy.language import Language


def entity_like_extractor(doc: Any) -> List[str]:
    """Top-level (picklable) extractor: capitalised tokens + sentence count."""
    return [t.text for t in doc if t.text[:1].isupper()] + [f"#sents={len(list(doc.sents))}"]


# Spawned workers inherit the environment, so they can tell they are not the test process.
os.environ.setdefault("NE_TEST_MAIN_PID", str(os.getpid()))


def crashing_extractor(doc: Any) -> int:
    """Kills the worker process (never the test process) on texts containing ``CRASH``."""
    if "CRASH" in doc.text and os.getpid() != int(os.environ["NE_TEST_MAIN_PID"]):
        os._exit(13)
    return len(doc)


def hanging_extractor(doc: Any) -> int:
    """Blocks forever in a worker (never in the test process) on texts containing ``HANG``."""
    if "HANG" in doc.text and os.getpid() != int(os.environ["NE_TEST_MAIN_PID"]):
        import time

        while True:
            time.sleep(60)
    return len(doc)


def failing_extractor(doc: Any) -> int:
    """Raises on texts containing ``BOOM`` (a bug in user code)."""
    if "BOOM" in doc.text:
        raise ValueError("boom")
    return len(doc)


@pytest.fixture(scope="session")
def nlp() -> Language:
    pipeline = spacy.blank("it")
    pipeline.add_pipe("sentencizer")
    return pipeline


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "profiles.db"


def make_texts(n: int, start: int = 0) -> List[str]:
    return [
        f"Documento numero {i}. Roma e Milano sono città italiane. "
        + "Parola " * (i % 17)
        for i in range(start, start + n)
    ]
