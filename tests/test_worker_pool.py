"""Worker failure handling: crashes, initialization errors, extractor errors, restarts."""

from __future__ import annotations

import logging
import time

import psutil
import pytest

from conftest import crashing_extractor, failing_extractor, make_texts
from neural_engine import ExtractorError, NeuralEngine, WorkerCrashedError
from neural_engine.worker_pool import PersistentWorkerPool


def _alive(pids):
    out = []
    for pid in pids:
        try:
            if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                out.append(pid)
        except psutil.NoSuchProcess:
            pass
    return out


def test_crash_is_detected_instead_of_hanging(nlp):
    with NeuralEngine(nlp, auto_profile=False, n_workers=1, extractor=crashing_extractor) as eng:
        pool = PersistentWorkerPool(eng.adapter.resolve_model_source(), 2, crashing_extractor)
        try:
            with pytest.raises(WorkerCrashedError):
                list(pool.map_chunks([["ok"], ["CRASH now"], ["ok again"]]))
            before = set(pool.worker_pids())
            # the dead worker is replaced on the next call; the survivor keeps running
            out = list(pool.map_chunks([["uno"], ["due tre"]]))
            assert [r.payload for r in out] == [[1], [2]]
            assert len(pool.worker_pids()) == 2 and before <= set(pool.worker_pids())
        finally:
            pool.close()


def test_engine_recovers_from_worker_crash_without_losing_documents(nlp, caplog):
    texts = make_texts(80) + ["CRASH here"] + make_texts(40, start=300)
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, extractor=crashing_extractor,
                      bypass_policy="never", smart_cache=False) as eng:
        with caplog.at_level(logging.WARNING, logger="neural_engine"):
            out = eng.process(texts)
        assert out == [len(d) for d in nlp.pipe(texts)]
        assert "died" in eng.last_metrics.fallback_reason
        assert any("re-running" in r.message for r in caplog.records)
        old_pids = set(eng.pool.worker_pids())
        # the pool restarts lazily on the next call
        assert eng.process(make_texts(60, start=900)) == [len(d) for d in nlp.pipe(make_texts(60, start=900))]
        assert eng.last_metrics.fallback_reason == "" and eng.is_pool_warm
        assert not (set(eng.pool.worker_pids()) & old_pids)


def test_worker_killed_while_idle_is_replaced_transparently(nlp):
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, bypass_policy="never", smart_cache=False) as eng:
        eng.warmup()
        victim = eng.pool.worker_pids()[0]
        psutil.Process(victim).kill()
        deadline = time.time() + 5
        while _alive([victim]) and time.time() < deadline:  # wait for death without reaping it
            time.sleep(0.01)
        texts = make_texts(60)
        docs = eng.process(texts)
        assert [d.text for d in docs] == texts
        assert eng.last_metrics.fallback_reason == ""  # pool restarted before submitting
        assert victim not in eng.pool.worker_pids() and len(eng.pool.worker_pids()) == 2


def test_init_failure_falls_back_then_disables_pool(nlp, tmp_path):
    eng = NeuralEngine(nlp, auto_profile=False, n_workers=1, bypass_policy="never", smart_cache=False)
    eng.pool.source.location = str(tmp_path / "missing_model")
    try:
        for _ in range(eng.max_pool_failures):
            texts = make_texts(10)
            assert [d.text for d in eng.process(texts)] == texts
            assert "initialization failed" in eng.last_metrics.fallback_reason
        assert not eng.pool_enabled
        eng.process(make_texts(10, start=50))
        assert eng.last_metrics.used_bypass and "disabled" in eng.last_metrics.bypass_reason
        assert eng.pool.worker_pids() == []
    finally:
        eng.close()


def test_extractor_exception_propagates_and_pool_survives(nlp):
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, extractor=failing_extractor,
                      bypass_policy="never") as eng:
        with pytest.raises(ExtractorError, match="boom"):
            eng.process(make_texts(30) + ["BOOM"])
        assert eng.pool_enabled and eng.is_pool_warm
        assert eng.process(["tutto bene"]) == [2]


def test_no_zombies_after_crash_and_close(nlp):
    eng = NeuralEngine(nlp, auto_profile=False, n_workers=2, extractor=crashing_extractor, bypass_policy="never")
    eng.process(make_texts(20))
    first = eng.pool.worker_pids()
    eng.process(["CRASH"] + make_texts(20, start=100))
    eng.process(make_texts(20, start=200))
    second = eng.pool.worker_pids()
    eng.close()
    assert _alive(first + second) == []
