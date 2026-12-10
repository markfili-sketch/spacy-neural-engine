"""Tests for the Smart Cache, the Memory Manager, deduplication and order preservation."""

from __future__ import annotations

import random

import pytest

from conftest import entity_like_extractor, make_texts
from neural_engine import NeuralEngine
from neural_engine.input_manager import InputManager, text_hash
from neural_engine.memory_manager import CacheEntry, MemoryManager, SmartCache


# ---------------------------------------------------------------- Smart Cache
def test_lru_eviction_respects_byte_budget():
    cache = SmartCache(max_bytes=300)
    for k in "abc":
        assert cache.put(k, CacheEntry("obj", k, 100))
    assert cache.get("a") is not None  # 'a' becomes most recently used
    cache.put("d", CacheEntry("obj", "d", 100))
    assert "b" not in cache and {"a", "c", "d"} <= {k for k in "acd" if k in cache}
    assert cache.size_bytes <= 300
    assert cache.stats().evictions == 1


def test_oversized_entry_is_rejected_and_resize_evicts():
    cache = SmartCache(max_bytes=100)
    assert not cache.put("big", CacheEntry("obj", "x", 101))
    for i in range(10):
        cache.put(i, CacheEntry("obj", i, 10))
    cache.resize(30)
    assert len(cache) == 3 and cache.size_bytes == 30
    assert all(i in cache for i in (7, 8, 9))


def test_memory_manager_reacts_to_ram_pressure():
    mm = MemoryManager(cache_budget_mb=1, min_free_ram_mb=1000)
    for i in range(10):
        mm.cache.put(i, CacheEntry("obj", i, 1000))
    assert mm.enforce(available_mb=5000) == "ok"
    assert mm.enforce(available_mb=800) == "shrunk"
    assert mm.cache.size_bytes <= 5000
    assert mm.enforce(available_mb=100) == "cleared"
    assert len(mm.cache) == 0
    assert mm.enforce(available_mb=5000) == "ok" and mm.cache.max_bytes == 1024 * 1024


def test_disabled_cache_stores_nothing():
    mm = MemoryManager(cache_budget_mb=0, min_free_ram_mb=0)
    assert not mm.cache.put("k", CacheEntry("obj", 1, 1))


# ------------------------------------------------------------ Input Manager
def test_dedup_and_inverse_map():
    texts = ["b", "a", "b", "c", "a", "b"]
    prep = InputManager.prepare(texts)
    assert prep.unique_texts == ["b", "a", "c"]
    assert [prep.unique_texts[u] for u in prep.inverse] == texts
    assert prep.unique_hashes[0] == text_hash("b") and len(prep.unique_hashes[0]) == 32
    assert prep.total_chars == 3


def test_length_sort_and_chunks():
    texts = ["aaaa", "a", "aaa", "aa"]
    order = InputManager.sort_by_length(range(4), texts)
    assert [len(texts[i]) for i in order] == [1, 2, 3, 4]
    assert InputManager.make_chunks(order, 3) == [order[:3], order[3:]]


def test_prepare_rejects_non_strings():
    with pytest.raises(TypeError):
        InputManager.prepare(["ok", 3])


# ------------------------------------------------------------ End-to-end
@pytest.fixture(scope="module")
def pool_engine(nlp, tmp_path_factory):
    engine = NeuralEngine(
        nlp, mode="balanced", auto_profile=False, n_workers=2, bypass_policy="never",
        db_path=tmp_path_factory.mktemp("db") / "p.db",
    )
    yield engine
    engine.close()


def test_order_preserved_with_duplicates_and_shuffle(pool_engine, nlp):
    base = make_texts(120)
    texts = base + random.Random(0).sample(base, 60)
    random.Random(1).shuffle(texts)
    docs = pool_engine.process(texts)
    assert [d.text for d in docs] == texts
    expected = [[s.text for s in d.sents] for d in nlp.pipe(texts)]
    assert [[s.text for s in d.sents] for d in docs] == expected
    m = pool_engine.last_metrics
    assert not m.used_bypass and m.unique_doc_count == 120 and m.doc_count == 180


def test_duplicates_are_independent_docs(pool_engine):
    docs = pool_engine.process(["Ciao mondo.", "Ciao mondo."])
    assert docs[0] is not docs[1]
    docs[0].user_data["x"] = 1
    assert "x" not in docs[1].user_data


def test_cache_hits_on_repeat_and_returns_copies(pool_engine):
    texts = make_texts(80, start=1000)
    first = pool_engine.process(texts)
    first[0].user_data["mutated"] = True
    second = pool_engine.process(texts)
    m = pool_engine.last_metrics
    assert m.cache_hits == 80 and m.processed_count == 0
    assert [d.text for d in second] == texts
    assert "mutated" not in second[0].user_data  # cache was not corrupted


def test_cache_key_includes_extractor(nlp, tmp_path):
    with NeuralEngine(nlp, auto_profile=False, bypass_policy="always") as e_doc, NeuralEngine(
        nlp, extractor=entity_like_extractor, auto_profile=False, bypass_policy="always"
    ) as e_ext:
        assert e_doc.extractor_id != e_ext.extractor_id
        out = e_ext.process(["Roma è bella. Milano pure."] * 3)
        assert out[0] == ["Roma", "Milano", "#sents=2"] and len(out) == 3


def test_smart_cache_disabled(nlp):
    with NeuralEngine(nlp, smart_cache=False, auto_profile=False, bypass_policy="always") as eng:
        eng.process(["uno", "due"])
        eng.process(["uno", "due"])
        assert eng.last_metrics.cache_hits == 0 and len(eng.memory.cache) == 0
