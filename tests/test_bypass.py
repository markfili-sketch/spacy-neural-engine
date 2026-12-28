"""Tests for the intelligent bypass (cold-start heuristic + history) and the extractor fallback."""

from __future__ import annotations

import warnings

import pytest

from conftest import entity_like_extractor, make_texts
from neural_engine import ExtractorNotPicklableWarning, NeuralEngine
from neural_engine.bypass_manager import BYPASS_MIN_CHARS, BYPASS_MIN_DOCS, BypassManager
from neural_engine.intelligence import PerformanceIntelligence, RunRecord


def test_cold_start_small_workload_bypasses():
    bm = BypassManager()
    assert bm.decide(BYPASS_MIN_DOCS - 1, 10**6, pool_warm=False).bypass
    assert bm.decide(1000, BYPASS_MIN_CHARS - 1, pool_warm=False).bypass
    assert not bm.decide(1000, BYPASS_MIN_CHARS * 4, pool_warm=False).bypass


def test_few_very_long_documents_start_the_pool():
    decide = BypassManager().decide
    decision = decide(20, 400_000, pool_warm=False, longest=30_000)
    assert not decision.bypass and "very long" in decision.reason
    assert decide(20, 399_999, pool_warm=False, longest=30_000).bypass  # start-up would cost more
    assert decide(20, 400_000, pool_warm=False, longest=100_001).bypass  # one text holds the others up
    assert decide(20, 400_000, pool_warm=False, longest=30_000, max_workers=1).bypass


def test_warm_pool_disables_small_workload_bypass():
    decision = BypassManager().decide(10, 100, pool_warm=True)
    assert not decision.bypass and "warm" in decision.reason


@pytest.mark.parametrize(
    "policy, picklable, n_docs, expected",
    [("always", True, 10_000, True), ("never", True, 1, False), ("never", False, 10_000, True),
     ("auto", True, 0, True), ("never", True, 0, True)],
)
def test_policy_precedence(policy, picklable, n_docs, expected):
    d = BypassManager(policy).decide(n_docs, n_docs * 1000, pool_warm=False, extractor_picklable=picklable)
    assert d.bypass is expected


def test_invalid_policy():
    with pytest.raises(ValueError):
        BypassManager("sometimes")


def test_history_overrides_heuristic(db_path):
    intel = PerformanceIntelligence(db_path)
    common = dict(engine_version="1.0.0", spacy_version="x", model_name="m", pipeline_signature="sig",
                  hw_fingerprint="fp", mode="balanced", batch_size=8, doc_count=1000,
                  unique_doc_count=1000, avg_doc_len=30.0, duration_sec=1.0, peak_ram_mb=1.0)
    intel.record_run(RunRecord(used_bypass=True, n_workers=0, throughput_dps=5000.0, **common))
    intel.record_run(RunRecord(used_bypass=False, n_workers=2, throughput_dps=1000.0, **common))
    # Heuristic alone would use the pool (1000 docs, 30k chars); history says native is faster.
    d = BypassManager("auto", intel, "fp", "sig").decide(1000, 30_000, pool_warm=False)
    assert d.bypass and d.reason == "history"


def test_engine_small_input_uses_native_and_never_starts_pool(nlp, db_path):
    with NeuralEngine(nlp, db_path=db_path) as eng:
        docs = eng.process(make_texts(30))
        assert eng.last_metrics.used_bypass
        assert "cold-start" in eng.last_metrics.bypass_reason
        assert not eng.is_pool_warm and eng.pool.worker_pids() == []
        assert [d.text for d in docs] == make_texts(30)
        assert eng.intelligence.count_runs() == 1


def test_lambda_extractor_falls_back_with_warning(nlp):
    with pytest.warns(ExtractorNotPicklableWarning):
        eng = NeuralEngine(nlp, extractor=lambda d: len(d), auto_profile=False, bypass_policy="never")
    with eng:
        texts = make_texts(60)
        out = eng.process(texts)
        assert out == [len(d) for d in nlp.pipe(texts)]
        assert eng.last_metrics.used_bypass and "picklable" in eng.last_metrics.bypass_reason
        assert not eng.is_pool_warm


def test_picklable_extractor_emits_no_warning(nlp):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExtractorNotPicklableWarning)
        with NeuralEngine(nlp, extractor=entity_like_extractor, auto_profile=False):
            pass


def test_invalid_arguments(nlp):
    with pytest.raises(ValueError):
        NeuralEngine(nlp, mode="turbo")
    with pytest.raises(TypeError):
        NeuralEngine(nlp, extractor=42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NeuralEngine("not a pipeline")  # type: ignore[arg-type]
