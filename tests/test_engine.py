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
    assert neural_engine.__version__ == "1.0.0"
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
        eng.process(make_texts(100))
        eng.process(make_texts(100))  # pure cache hit: not recorded
    with NeuralEngine(nlp, db_path=db_path) as eng2:
        assert eng2.intelligence.count_runs() == 1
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
