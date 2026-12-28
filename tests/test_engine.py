"""Integration tests: worker pool, DocBin round-trip, persistence, profiling and clean shutdown."""

from __future__ import annotations

import psutil
import pytest
import spacy
from spacy.tokens import Doc

import neural_engine
from conftest import entity_like_extractor, make_texts
from neural_engine import NeuralEngine, WorkerError


def _alive(pids):
    alive = []
    for pid in pids:
        try:
            if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                alive.append(pid)
        except psutil.NoSuchProcess:
            pass
    return alive


def test_version_and_exports():
    assert neural_engine.__version__ == "2.2.0"
    assert neural_engine.NeuralEngine is NeuralEngine


def test_pool_returns_valid_docs_equal_to_native(nlp, db_path):
    texts = make_texts(200)
    with NeuralEngine(nlp, db_path=db_path, n_workers=2, bypass_policy="never") as eng:
        docs = eng.process(texts)
        assert all(isinstance(d, Doc) for d in docs)
        assert all(d.vocab is nlp.vocab for d in docs)
        native = list(nlp.pipe(texts))
        assert [[t.text for t in d] for d in docs] == [[t.text for t in d] for d in native]
        assert [[s.start for s in d.sents] for d in docs] == [[s.start for s in d.sents] for d in native]
        m = eng.last_metrics
        assert m.n_workers == 2 and m.batch_size >= 1 and m.peak_ram_mb > 0 and m.throughput_dps > 0


def test_workers_persist_between_calls_and_close_without_zombies(nlp):
    eng = NeuralEngine(nlp, auto_profile=False, smart_cache=False, n_workers=2, bypass_policy="never")
    eng.process(make_texts(60))
    pids = eng.pool.worker_pids()
    assert len(pids) == 2 and _alive(pids) == pids
    eng.process(make_texts(60, start=500))
    assert eng.pool.worker_pids() == pids  # same processes reused
    eng.close()
    assert _alive(pids) == []
    children = {p.pid for p in psutil.Process().children(recursive=True)}
    assert not (children & set(pids))
    eng.close()  # idempotent
    with pytest.raises(RuntimeError):
        eng.process(["x"])


def test_context_manager_closes_pool(nlp):
    with NeuralEngine(nlp, auto_profile=False, n_workers=1, bypass_policy="never") as eng:
        eng.process(make_texts(10))
        pids = eng.pool.worker_pids()
    assert pids and _alive(pids) == []


def test_extractor_runs_inside_workers(nlp):
    texts = make_texts(100)
    with NeuralEngine(nlp, extractor=entity_like_extractor, auto_profile=False, n_workers=2,
                      bypass_policy="never") as eng:
        out = eng.process(texts)
    assert out == [entity_like_extractor(d) for d in nlp.pipe(texts)]


def test_profiles_are_recorded_and_reused(nlp, db_path):
    # n_workers=1 fits every mode's core cap, so history is usable on any machine (e.g. 2-core CI runners).
    with NeuralEngine(nlp, db_path=db_path, n_workers=1, bypass_policy="never") as eng:
        for start in (0, 1000, 2000):
            eng.process(make_texts(100, start=start))
        eng.process(make_texts(100))  # pure cache hit: not recorded
    with NeuralEngine(nlp, db_path=db_path) as eng2:
        assert eng2.intelligence.count_runs() == 3
        assert eng2.plan.source == "history" and eng2.plan.n_workers == 1


def test_disabled_components_and_real_package_source(tmp_path):
    pytest.importorskip("it_core_news_sm")
    nlp = spacy.load("it_core_news_sm", disable=["ner"])
    with NeuralEngine(nlp, auto_profile=False, n_workers=1, bypass_policy="never") as eng:
        assert eng.pool.source.kind == "package" and "ner" in eng.pool.source.disable
        docs = eng.process(["Mario Rossi vive a Roma e lavora per la FIAT."] * 3)
    assert docs[0].ents == () and docs[0][0].pos_ != ""


def test_real_model_outputs_identical_to_native():
    pytest.importorskip("it_core_news_sm")
    nlp = spacy.load("it_core_news_sm")
    texts = [f"Il {i} marzo Mario Rossi ha incontrato a Milano i dirigenti della FIAT. Poi è tornato a Roma."
             for i in range(1, 80)]

    def sig(d):
        return ([(t.text, t.pos_, t.tag_, t.lemma_, t.dep_, t.head.i, str(t.morph)) for t in d],
                [(e.start, e.end, e.label_) for e in d.ents], [s.start for s in d.sents])

    with NeuralEngine(nlp, auto_profile=False, n_workers=2, bypass_policy="never") as eng:
        pooled = eng.process(texts)
    assert [sig(d) for d in pooled] == [sig(d) for d in nlp.pipe(texts)]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_tensors_are_transferred_so_docs_match_native_exactly():
    pytest.importorskip("it_core_news_sm")
    np = pytest.importorskip("numpy")
    nlp = spacy.load("it_core_news_sm")
    texts = [f"Il documento {i} parla di Roma, Milano e della FIAT." for i in range(40)] + ["Testo breve."]
    native = list(nlp.pipe(texts))
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, bypass_policy="never") as eng:
        pooled = eng.process(texts)
        again = eng.process(texts)  # from the Smart Cache
    for got in (pooled, again):
        for a, b in zip(got, native):
            assert a.tensor.shape == b.tensor.shape and np.allclose(a.tensor, b.tensor, atol=1e-5)
        assert got[0].similarity(got[1]) == pytest.approx(native[0].similarity(native[1]), abs=1e-5)
    with NeuralEngine(nlp, auto_profile=False, n_workers=1, bypass_policy="never", transfer_tensors=False) as eng:
        light = eng.process(texts[:5])
    assert light[0].tensor.size == 0 and [t.lemma_ for t in light[0]] == [t.lemma_ for t in native[0]]


@pytest.mark.parametrize("mode", ["conservative", "balanced", "performance"])
def test_every_mode_is_correct_and_within_budget(nlp, mode):
    texts = make_texts(70)
    with NeuralEngine(nlp, mode=mode, auto_profile=False, bypass_policy="never") as eng:
        assert 1 <= eng.plan.n_workers <= eng.scheduler.max_workers_by_cores()
        docs = eng.process(texts)
        assert [d.text for d in docs] == texts
        assert eng.last_metrics.n_workers == eng.plan.n_workers
        assert eng.last_metrics.avg_latency_ms > 0
    assert eng.init_overhead_sec >= 0


def test_cache_respects_memory_limit_during_processing(nlp):
    texts = make_texts(400, start=7000)
    with NeuralEngine(nlp, auto_profile=False, cache_max_mb=0.05, bypass_policy="always") as eng:
        docs = eng.process(texts)
        stats = eng.memory.cache.stats()
        assert stats.size_bytes <= stats.max_bytes == int(0.05 * 1024 * 1024)
        assert stats.evictions > 0 and 0 < stats.entries < 400
        assert [d.text for d in docs] == texts


def test_generator_input_and_empty_input(nlp):
    with NeuralEngine(nlp, auto_profile=False) as eng:
        assert eng.process([]) == []
        out = eng.process(t for t in ["a b", "c"])
        assert [d.text for d in out] == ["a b", "c"]


def test_engine_autotune_resizes_pool_and_records_fair_runs(nlp, db_path, monkeypatch):
    with NeuralEngine(nlp, db_path=db_path, n_workers=1, bypass_policy="never", smart_cache=False) as eng:
        eng.plan.candidates = [1, 2]  # as the scheduler would propose on a 2+ core machine
        # keep the hand-made candidates: the RAM refit would rebuild them from n_workers=1
        monkeypatch.setattr(eng.scheduler, "refit_worker_memory", lambda plan, rss: False)
        eng.process(make_texts(250))
        assert eng.last_metrics.n_workers == 1 and "exploring n_workers=1" in eng.last_metrics.bypass_reason
        assert eng.last_metrics.pool_startup_sec > 0  # cold pool: start-up measured separately
        eng.process(make_texts(250, start=1000))
        eng.process(make_texts(250, start=2000))
        assert eng.last_metrics.n_workers == 1 and eng.last_metrics.pool_startup_sec < 0.1
        eng.process(make_texts(250, start=3000))  # one worker was measured three times
        m = eng.last_metrics
        assert m.n_workers == 2 and "exploring n_workers=2" in m.bypass_reason and m.pool_startup_sec > 0
        assert len(eng.pool.worker_pids()) == 2
        for start in (4000, 5000, 6000):
            eng.process(make_texts(250, start=start))
        assert "best choice" in eng.last_metrics.bypass_reason
        stats = eng.intelligence.worker_stats(eng.hardware.hw_fingerprint, eng.pipeline_signature, "balanced", "doc")
        assert set(stats) == {1, 2}


def test_engine_measures_worker_memory_and_reuses_it(nlp, db_path):
    with NeuralEngine(nlp, db_path=db_path, n_workers=1, bypass_policy="never", smart_cache=False) as eng:
        assert eng.plan.worker_mem_source == "estimated"
        eng.process(make_texts(60))
        rss = eng.last_metrics.worker_rss_mb
        assert rss > 0 and eng.plan.worker_mem_source == "measured"
        assert eng.intelligence.worker_memory_mb(eng.hardware.hw_fingerprint, eng.pipeline_signature) == rss
    with NeuralEngine(nlp, db_path=db_path, n_workers=1) as eng2:
        assert eng2.plan.worker_mem_source == "measured"
        assert eng2.plan.worker_mem_mb == pytest.approx(rss * 1.15)


def test_engine_shrinks_pool_to_ram_cap(nlp, db_path):
    with NeuralEngine(nlp, db_path=db_path, n_workers=2, bypass_policy="never", smart_cache=False) as eng:
        eng.process(make_texts(40))
        assert eng.last_metrics.n_workers == 2
        eng.plan.ram_cap = 1  # as if a worker had been measured far bigger than estimated
        eng.process(make_texts(40, start=500))
        assert eng.last_metrics.n_workers == 1 and "RAM cap" in eng.last_metrics.bypass_reason
        assert len(eng.pool.worker_pids()) == 1
