"""Seeded random tests of what must hold whatever the input: same output as native spaCy, in order.

Each session draws a pipeline (often with a customized tokenizer), an engine configuration and
several calls that share texts, so deduplication, cache hits, evictions and the worker pool are
mixed. ``NE_FUZZ_SESSIONS`` sets how many sessions run. A failure names its session, and
``NE_FUZZ_FIRST=<session> NE_FUZZ_SESSIONS=1`` repeats just that one.
"""

from __future__ import annotations

import os
import random
from typing import Any, List

import pytest
import spacy
from spacy.language import Language

from conftest import entity_like_extractor
from neural_engine import NeuralEngine, model_fingerprint
from neural_engine.adapter import ModelSource
from neural_engine.input_manager import InputManager
from neural_engine.verification import doc_differences

SESSIONS = int(os.environ.get("NE_FUZZ_SESSIONS", "12"))
FIRST = int(os.environ.get("NE_FUZZ_FIRST", "0"))
CALLS_PER_SESSION = 5
WORDS = ("Roma", "Milano", "università", "l'acqua", "bianco-nero", "dott.", "3,14", "perché", "e/o", "città", "«sì»", "Bari")
ODD = ("", " ", "\n\n", "\t", "\u200b", "a\x00b", "🙂🙂", "👩‍👩‍👧", "مرحبا بالعالم", "中文 e italiano", "e\u0301" * 5, "x" * 3000)


# ------------------------------------------------------------------ chunks
def test_random_chunks_keep_order_and_limits():
    rng = random.Random(1)
    for _ in range(500):
        texts = ["x" * int(rng.lognormvariate(3, 1.5)) for _ in range(rng.randint(1, 80))]
        order = InputManager.sort_by_length(range(len(texts)), texts, descending=True)
        size, max_chars = rng.randint(1, 20), rng.randint(1, 500)
        chunks = InputManager.make_chunks(order, size, texts, max_chars)
        assert [i for chunk in chunks for i in chunk] == order
        for chunk in chunks:
            assert 1 <= len(chunk) <= size
            assert len(chunk) == 1 or sum(len(texts[i]) for i in chunk) <= max_chars


def test_long_documents_do_not_share_one_task(nlp):
    """Similar texts are cut by number as before; a few long ones are spread over tasks."""
    with NeuralEngine(nlp, auto_profile=False, n_workers=2) as eng:
        def tasks(texts):
            total = sum(map(len, texts))
            batch = eng.scheduler.plan_batch(len(texts), total / len(texts), 2, 16_000, 10_000)
            order = InputManager.sort_by_length(range(len(texts)), texts, descending=True)
            limit = eng.scheduler.max_chunk_chars(total, 2)
            return InputManager.make_chunks(order, batch, texts, limit), InputManager.make_chunks(order, batch)

        by_load, by_number = tasks(["parola " * (90 + i % 20) for i in range(320)])
        assert by_load == by_number
        by_load, by_number = tasks(["breve"] * 300 + ["parola " * 2_000] * 20)
        assert len(by_number[0]) == 20
        assert all(sum(i >= 300 for i in chunk) <= 2 for chunk in by_load)  # indices from 300 on are long


# ------------------------------------------------------------------ whole engine
def _pipeline() -> Language:
    nlp = spacy.blank("it")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe("entity_ruler").add_patterns(
        [{"label": "LOC", "pattern": "Roma", "id": "rm"}, {"label": "ORG", "pattern": [{"LOWER": "università"}]}]
    )
    return nlp


def _customize_tokenizer(nlp: Language, rng: random.Random) -> str:
    kind = rng.choice(("none", "special case", "no infixes", "no suffixes"))
    if kind == "special case":
        nlp.tokenizer.add_special_case("Milano", [{"ORTH": "Mi"}, {"ORTH": "lano"}])
    elif kind == "no infixes":
        nlp.tokenizer.infix_finditer = None
    elif kind == "no suffixes":
        nlp.tokenizer.suffix_search = None
    return kind


def _text(rng: random.Random) -> str:
    draw = rng.random()
    if draw < 0.15:
        return rng.choice(ODD)
    n = rng.randint(3_000, 8_000) if draw > 0.98 else int(rng.lognormvariate(2.5, 1)) + 1
    return " ".join(rng.choice(WORDS) + rng.choice(("", "", "", ",", ".")) for _ in range(n))


def _differences(got: Any, want: Any, is_doc: bool) -> List[str]:
    if not is_doc:
        return [] if got == want else ["extractor result"]
    diffs = doc_differences(got, want)
    if got.text != want.text:
        diffs.append("text")
    if [t.norm_ for t in got] != [t.norm_ for t in want]:
        diffs.append("norms")
    if [e.ent_id_ for e in got.ents] != [e.ent_id_ for e in want.ents]:
        diffs.append("entity ids")
    return diffs


@pytest.mark.parametrize("session", range(FIRST, FIRST + SESSIONS))
def test_random_sessions_match_native_spacy(session, tmp_path):
    rng = random.Random(session)
    nlp = _pipeline()
    nlp.to_disk(tmp_path / "package")  # what the workers would find installed
    tokenizer = _customize_tokenizer(nlp, rng)
    extractor = entity_like_extractor if rng.random() < 0.4 else None
    config = {
        "extractor": extractor,
        "projection": rng.choice((None, None, ["sentencizer"])),
        "smart_cache": rng.random() < 0.7,
        "cache_max_mb": rng.choice((0.05, 1, 50)),
        "n_workers": rng.choice((1, 2, 3)),
        "bypass_policy": rng.choice(("never", "never", "auto")),
    }
    context = f"session {session}, tokenizer: {tokenizer}, {config}"
    pool_used = False
    with NeuralEngine(nlp, auto_profile=False, **config) as eng:
        # like an installed model: loaded by the workers only if its fingerprint matches
        eng.adapter._source = ModelSource("package", str(tmp_path / "package"), fingerprint=model_fingerprint(nlp))
        eng.pool.source = eng.adapter.worker_source()
        known: List[str] = []
        for call in range(CALLS_PER_SESSION):
            texts = [_text(rng) for _ in range(rng.randint(0, 60))]
            texts += rng.choices(texts + known, k=rng.randint(0, 40)) if texts + known else []
            rng.shuffle(texts)
            known += texts
            with nlp.select_pipes(enable=list(eng.components)):
                want = list(nlp.pipe(texts))
            if extractor is not None:
                want = [extractor(doc) for doc in want]
            got = eng.process(texts)
            metrics = eng.last_metrics
            assert len(got) == len(texts) == metrics.doc_count, context
            assert metrics.unique_doc_count == len(set(texts)), context
            assert not metrics.fallback_reason, f"{context}: {metrics.fallback_reason}"
            for position, (a, b) in enumerate(zip(got, want)):
                diffs = _differences(a, b, extractor is None)
                assert not diffs, f"{context}, call {call}, document {position}: {diffs}"
            assert eng.memory.cache.size_bytes <= eng.memory.cache.max_bytes, context
            pool_used = pool_used or not metrics.used_bypass
            if extractor is None:  # results belong to the caller: changing them must not reach the cache
                assert len({id(doc) for doc in got}) == len(got), context
                for doc in got:
                    for token in doc[:1]:
                        token.lemma_ = "changed by the caller"
        assert pool_used or config["bypass_policy"] == "auto", context
