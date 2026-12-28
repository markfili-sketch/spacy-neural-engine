"""v2.1 reliability: model fingerprint, worker watchdog, strict verification."""

from __future__ import annotations

import time

import psutil
import pytest
import spacy
from spacy.language import Language

from conftest import hanging_extractor, make_texts
from neural_engine import ModelMismatchError, NeuralEngine, WorkerHungError, model_fingerprint
from neural_engine.adapter import ModelSource
from neural_engine.worker_pool import PersistentWorkerPool


def _ruler_nlp(label: str) -> Language:
    nlp = spacy.blank("it")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe("entity_ruler").add_patterns([{"label": label, "pattern": "Roma"}])
    return nlp


def _ents(docs):
    return [[(e.text, e.label_) for e in d.ents] for d in docs]


# ------------------------------------------------------------------ fingerprint
def test_fingerprint_is_stable_and_sees_changes(tmp_path):
    nlp = _ruler_nlp("GPE")
    nlp.to_disk(tmp_path / "m")
    assert model_fingerprint(nlp) == model_fingerprint(spacy.load(tmp_path / "m"))
    assert model_fingerprint(nlp) == model_fingerprint(spacy.load(tmp_path / "m", disable=["entity_ruler"]))
    assert model_fingerprint(nlp) != model_fingerprint(_ruler_nlp("LOC"))
    nlp.get_pipe("entity_ruler").add_patterns([{"label": "GPE", "pattern": "Milano"}])
    assert model_fingerprint(nlp) != model_fingerprint(spacy.load(tmp_path / "m"))


def _stale_package_source(tmp_path, caller: Language) -> ModelSource:
    """An 'installed package' with the caller's name, version and components but other patterns."""
    _ruler_nlp("GPE").to_disk(tmp_path / "pkg")
    return ModelSource("package", str(tmp_path / "pkg"), fingerprint=model_fingerprint(caller))


def test_pool_rejects_a_different_installed_model(tmp_path):
    caller = _ruler_nlp("LOC")
    pool = PersistentWorkerPool(_stale_package_source(tmp_path, caller), n_workers=1)
    try:
        with pytest.raises(ModelMismatchError):
            pool.ensure_ready(timeout=120)
    finally:
        pool.close(force=True)


def test_engine_switches_to_the_callers_model(tmp_path, caplog):
    caller = _ruler_nlp("LOC")  # e.g. a fine-tuned copy of an installed model
    texts = make_texts(60)
    with NeuralEngine(caller, auto_profile=False, n_workers=2, bypass_policy="never", smart_cache=False) as eng:
        eng.adapter._source = _stale_package_source(tmp_path, caller)
        eng.pool.source = eng.adapter.worker_source()
        docs = eng.process(texts, verify=1.0)
        assert eng.pool.source.kind == "path"
        assert _ents(docs) == _ents(caller.pipe(texts)) and docs[0].ents[0].label_ == "LOC"
        m = eng.last_metrics
        assert not m.used_bypass and not m.fallback_reason and m.verify.ok and m.health == "green"
    assert "installed model differs" in caplog.text


# ------------------------------------------------------------------ watchdog
def test_watchdog_kills_a_hung_worker(nlp):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        nlp.to_disk(tmp)
        pool = PersistentWorkerPool(
            ModelSource("path", tmp), n_workers=1, extractor=hanging_extractor, task_timeout=2.0
        )
        try:
            pool.ensure_ready(timeout=120)
            pid = pool.worker_pids()[0]
            t0 = time.perf_counter()
            with pytest.raises(WorkerHungError):
                list(pool.map_chunks([["ok uno"], ["HANG qui"], ["ok due"]]))
            assert 2.0 <= time.perf_counter() - t0 < 30
            assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        finally:
            pool.close(force=True)


def test_engine_recovers_from_a_hung_worker(nlp):
    texts = make_texts(40) + ["Questo testo fa HANG nel worker"] + make_texts(40, start=100)
    with NeuralEngine(
        nlp, auto_profile=False, n_workers=2, bypass_policy="never", smart_cache=False,
        extractor=hanging_extractor, task_timeout=2.0,
    ) as eng:
        out = eng.process(texts)
        assert out == [len(d) for d in nlp.pipe(texts)]
        m = eng.last_metrics
        assert "no progress" in m.fallback_reason and m.health == "yellow"
    with pytest.raises(ValueError):
        NeuralEngine(nlp, auto_profile=False, task_timeout=0)


def test_hung_worker_can_raise_instead_of_running_in_the_main_process(nlp, monkeypatch):
    hang = "Questo testo fa HANG nel worker"
    texts = make_texts(40) + [hang] + make_texts(40, start=100) + [hang]
    with NeuralEngine(
        nlp, auto_profile=False, n_workers=2, bypass_policy="never", extractor=hanging_extractor,
        task_timeout=2.0, on_hung_worker="raise",
    ) as eng:
        monkeypatch.setattr(eng.adapter, "run_native", lambda *a, **k: pytest.fail("ran in the main process"))
        for _ in range(3):  # it never gives up on the pool, which would mean native spaCy
            with pytest.raises(WorkerHungError) as caught:
                eng.process(texts)
            suspects = caught.value.documents
            assert {40, 81} <= set(suspects) and len(suspects) <= 10
        good = [text for i, text in enumerate(texts) if i not in suspects]
        out = eng.process(good)
        assert eng.last_metrics.cache_hits > 0 and eng.health == "green"
        assert out == [len(d) for d in nlp.pipe(good)]
    with pytest.raises(ValueError, match="on_hung_worker"):
        NeuralEngine(nlp, auto_profile=False, on_hung_worker="ignore")


# ------------------------------------------------------------------ strict verification
def test_strict_verify_reruns_pool_results(nlp, monkeypatch):
    texts = make_texts(40)
    with NeuralEngine(
        nlp, auto_profile=False, n_workers=2, bypass_policy="never", smart_cache=False, strict_verify=True
    ) as eng:
        real = eng.adapter.run_native
        calls = []

        def fake_native(ts, extractor=None, **kw):
            calls.append(len(ts))
            return real(["Diverso " + t for t in ts], extractor)

        monkeypatch.setattr(eng.adapter, "run_native", fake_native)
        docs = eng.process(texts)  # verify defaults to on with strict_verify
        m = eng.last_metrics
        assert m.verify.checked == 8 and len(m.verify.mismatches) == 8
        assert m.verify_rerun == 40 and calls == [8, 40]
        assert all(d.text.startswith("Diverso ") for d in docs)  # native output replaced the pool's
        assert "strict verification" in m.fallback_reason and m.health == "yellow"
        eng.process(make_texts(40, start=200))
        assert eng.health == "red" and not eng.pool_enabled and not eng.is_pool_warm


def test_strict_verify_keeps_matching_results(nlp):
    texts = make_texts(40)
    with NeuralEngine(
        nlp, auto_profile=False, n_workers=2, bypass_policy="never", smart_cache=False, strict_verify=True
    ) as eng:
        assert [d.text for d in eng.process(texts)] == texts
        m = eng.last_metrics
        assert m.verify.ok and m.verify_rerun == 0 and not m.fallback_reason and m.health == "green"
        eng.process(make_texts(20, start=300), verify=False)
        assert eng.last_metrics.verify is None
