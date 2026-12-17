"""v2 features: projection, health, sampled verification, single-worker bypass, prestart."""

from __future__ import annotations

import pytest
import spacy
from spacy.language import Language

from conftest import entity_like_extractor, make_texts
from neural_engine import BypassManager, NeuralEngine, VerifyReport
from neural_engine.adapter import SpacyAdapter
from neural_engine.verification import doc_differences, sample_positions, value_differences

@Language.component("ne_test_noop")
def _noop(doc):
    return doc

@pytest.fixture(scope="module")
def ruler_nlp() -> Language:
    """Built-in components only, so spawned workers can rebuild it from disk."""
    pipeline = spacy.blank("it")
    pipeline.add_pipe("sentencizer")
    ruler = pipeline.add_pipe("entity_ruler")
    ruler.add_patterns([{"label": "GPE", "pattern": "Roma"}, {"label": "GPE", "pattern": "Milano"}])
    return pipeline

# ------------------------------------------------------------------ projection
def test_projection_validation_and_listeners():
    nlp = spacy.blank("it")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe("ne_test_noop")
    nlp.add_pipe("entity_ruler")
    adapter = SpacyAdapter(nlp)
    with pytest.raises(ValueError, match="unknown"):
        adapter.set_projection(["parser"])
    with pytest.raises(ValueError, match="at least one"):
        adapter.set_projection([])
    assert adapter.set_projection(["entity_ruler"]) == ("entity_ruler",)
    assert adapter.projection_disabled == ("sentencizer", "ne_test_noop")
    # an embedding layer the projected component listens to is kept automatically
    nlp.get_pipe("ne_test_noop").listening_components = ["entity_ruler"]
    try:
        assert adapter.set_projection(["entity_ruler"]) == ("ne_test_noop", "entity_ruler")
    finally:
        del nlp.get_pipe("ne_test_noop").listening_components
    assert adapter.set_projection(None) == tuple(nlp.pipe_names) and adapter.projection_disabled == ()

@pytest.mark.parametrize("policy", ["always", "never"])
def test_projection_runs_only_selected_components(ruler_nlp, policy):
    texts = make_texts(30)
    with NeuralEngine(ruler_nlp, auto_profile=False, n_workers=2, bypass_policy=policy,
                      projection=["entity_ruler"]) as eng:
        docs = eng.process(texts)
        assert eng.last_metrics.used_bypass is (policy == "always")
    assert [[(e.text, e.label_) for e in d.ents] for d in docs] == [
        [(e.text, e.label_) for e in d.ents] for d in ruler_nlp.pipe(texts)
    ]
    assert not any(d.has_annotation("SENT_START") for d in docs)  # sentencizer did not run
    assert ruler_nlp.pipe_names == ["sentencizer", "entity_ruler"]  # user pipeline untouched

def test_projection_changes_signature_and_cache_key(ruler_nlp):
    with NeuralEngine(ruler_nlp, auto_profile=False) as full, \
            NeuralEngine(ruler_nlp, auto_profile=False, projection=["sentencizer"]) as proj:
        assert full.pipeline_signature != proj.pipeline_signature
        assert proj.components == ("sentencizer",)
        assert not any(d.ents for d in proj.process(["Roma è bella."]))

# ------------------------------------------------------------------ verify
def test_sample_positions():
    assert sample_positions(0, 0.05) == []
    assert sample_positions(5, 0.05) == [0, 1, 2, 3, 4]
    picked = sample_positions(1000, 0.05)
    assert len(picked) == 50 and picked == sorted(set(picked)) and picked[0] == 0 and picked[-1] < 1000
    assert len(sample_positions(100, 0.01)) == 8  # minimum

def test_difference_helpers(nlp):
    a, b = nlp("Roma è bella."), nlp("Roma è bella.")
    assert doc_differences(a, b) == []
    assert "tokens" in doc_differences(a, nlp("Milano è bella."))
    assert value_differences([1, 2], [1, 2]) == [] and value_differences({"a": 1}, {"a": 2}) == ["extractor_result"]

def test_verify_passes_on_pool_results(nlp):
    texts = make_texts(120)
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, bypass_policy="never", smart_cache=False) as eng:
        eng.process(texts, verify=True)
        report = eng.last_metrics.verify
        assert isinstance(report, VerifyReport) and report.checked == 8 and report.ok
        assert eng.last_metrics.verify_sec > 0 and eng.last_metrics.health == "green"
        eng.process(make_texts(40, start=500), verify=1.0)
        assert eng.last_metrics.verify.checked == 40
        eng.process(make_texts(20, start=900))
        assert eng.last_metrics.verify is None

def test_verify_with_extractor_and_bypass(nlp):
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, bypass_policy="never",
                      extractor=entity_like_extractor) as eng:
        eng.process(make_texts(30), verify=0.5)
        assert eng.last_metrics.verify.checked == 15 and eng.last_metrics.verify.ok
    with NeuralEngine(nlp, auto_profile=False, bypass_policy="always") as eng:
        eng.process(make_texts(30), verify=True)
        assert eng.last_metrics.verify.checked == 0  # nothing went through the pool
    with NeuralEngine(nlp, auto_profile=False) as eng, pytest.raises(ValueError):
        eng.process(["x"], verify=1.5)

def test_verify_mismatch_turns_health_yellow(nlp, monkeypatch, caplog):
    texts = make_texts(40)
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, bypass_policy="never", smart_cache=False) as eng:
        real = eng.adapter.run_native
        monkeypatch.setattr(eng.adapter, "run_native",
                            lambda ts, extractor=None, **kw: real(["Diverso " + t for t in ts], extractor))
        docs = eng.process(texts, verify=True)
        report = eng.last_metrics.verify
        assert report.checked == 8 and len(report.mismatches) == 8
        positions = [m.position for m in report.mismatches]
        assert positions == sorted(positions) and all(0 <= p < len(texts) for p in positions)
        assert "tokens" in report.mismatches[0].fields
        assert report.mismatches[0].text == texts[positions[0]][:60]
        assert eng.last_metrics.health == "yellow" and "verification" in eng.last_metrics.health_reason
        assert [d.text for d in docs] == texts  # results are still the pool's, never replaced

# ------------------------------------------------------------------ health
def test_health_states(nlp, tmp_path):
    with NeuralEngine(nlp, auto_profile=False) as eng:
        eng.process(["a b"])
        assert eng.health == eng.last_metrics.health == "green"
    with pytest.warns(UserWarning):
        eng = NeuralEngine(nlp, auto_profile=False, extractor=lambda d: len(d))
    with eng:
        eng.process(["a b"])
        assert eng.last_metrics.health == "yellow" and "picklable" in eng.last_metrics.health_reason
    eng = NeuralEngine(nlp, auto_profile=False, n_workers=1, bypass_policy="never", smart_cache=False)
    eng.pool.source.location = str(tmp_path / "missing_model")
    try:
        eng.process(make_texts(10))
        assert eng.last_metrics.health == "yellow" and eng.last_metrics.fallback_reason
        eng.process(make_texts(10, start=50))
        assert eng.last_metrics.health == "red" and eng.health == "red"
    finally:
        eng.close()

# ------------------------------------------------------------------ single worker
def test_single_worker_bypass_rule():
    mgr = BypassManager("auto")
    assert mgr.decide(5000, 500_000, pool_warm=False, max_workers=1).reason.startswith("single worker")
    assert mgr.decide(5000, 500_000, pool_warm=True, max_workers=1).bypass
    assert not mgr.decide(5000, 500_000, pool_warm=False, max_workers=2).bypass
    assert not BypassManager("never").decide(5000, 500_000, pool_warm=False, max_workers=1).bypass

def test_engine_with_one_worker_uses_native(nlp):
    texts = make_texts(400)
    with NeuralEngine(nlp, auto_profile=False, n_workers=1) as eng:
        assert [d.text for d in eng.process(texts)] == texts
        assert eng.last_metrics.used_bypass and "single worker" in eng.last_metrics.bypass_reason
        assert not eng.is_pool_warm

# ------------------------------------------------------------------ prestart
def test_prestart_and_background_warmup(nlp):
    with NeuralEngine(nlp, auto_profile=False, n_workers=2, prestart=True, bypass_policy="never") as eng:
        assert eng.is_pool_warm  # processes started by the constructor
        texts = make_texts(60)
        assert [d.text for d in eng.process(texts)] == texts and not eng.last_metrics.used_bypass
    with NeuralEngine(nlp, auto_profile=False, n_workers=1, prestart=True) as eng:
        assert not eng.is_pool_warm  # one worker: the pool would never be used
    with NeuralEngine(nlp, auto_profile=False, n_workers=2) as eng:
        assert eng.warmup(wait=False) < 1.0 and eng.is_pool_warm
        assert len(eng.pool.worker_pids()) == 2
    with pytest.raises(ValueError):
        NeuralEngine(nlp, auto_profile=False, verify_fraction=0)
