"""Tests for the Resource Profiler, Performance Intelligence (SQLite) and Smart Scheduler."""

from __future__ import annotations

import random
import sqlite3

import pytest
import spacy

from neural_engine.intelligence import PerformanceIntelligence, RunRecord
from neural_engine.profiler import ENGINE_VERSION, HardwareProfile, ResourceProfiler, pipeline_signature
from neural_engine.scheduler import MIN_BATCH, SmartScheduler


def _hw(physical: int = 8, free_mb: float = 16_000.0) -> HardwareProfile:
    return HardwareProfile(physical, physical * 2, 32_000.0, free_mb, "x86_64", "fp-test")


def _record(**overrides) -> RunRecord:
    base = dict(
        engine_version=ENGINE_VERSION, spacy_version=spacy.__version__, model_name="it_pipeline",
        pipeline_signature="sig", hw_fingerprint="fp-test", mode="balanced", used_bypass=False,
        n_workers=4, batch_size=64, doc_count=1000, unique_doc_count=1000, avg_doc_len=200.0,
        duration_sec=2.0, throughput_dps=500.0, peak_ram_mb=900.0,
    )
    base.update(overrides)
    return RunRecord(**base)


def _runs(intel: PerformanceIntelligence, *speeds: float, **overrides) -> None:
    """Records one run per speed (docs/s)."""
    for dps in speeds:
        intel.record_run(_record(throughput_dps=dps, **overrides))


def test_profiler_detects_hardware():
    hw = ResourceProfiler.detect()
    assert hw.physical_cores >= 1 and hw.logical_cores >= hw.physical_cores
    assert hw.total_ram_mb > 0 and 0 < hw.available_ram_mb <= hw.total_ram_mb
    assert hw.hw_fingerprint == ResourceProfiler.detect().hw_fingerprint


def test_fingerprint_is_deterministic_and_rounds_ram():
    gb = 1024**3
    a = ResourceProfiler.hw_fingerprint(4, 16 * gb, "x86_64")
    assert a == ResourceProfiler.hw_fingerprint(4, int(16.2 * gb), "x86_64")
    assert a != ResourceProfiler.hw_fingerprint(8, 16 * gb, "x86_64")
    assert a != ResourceProfiler.hw_fingerprint(4, 16 * gb, "arm64")


def test_pipeline_signature_changes_with_pipeline():
    a = spacy.blank("it")
    b = spacy.blank("it")
    assert pipeline_signature(a) == pipeline_signature(b)
    b.add_pipe("sentencizer")
    assert pipeline_signature(a) != pipeline_signature(b)
    assert pipeline_signature(a) != pipeline_signature(a, engine_version="9.9.9")


def test_schema_and_record_run(db_path):
    intel = PerformanceIntelligence(db_path)
    intel.record_run(_record())
    assert intel.count_runs() == 1
    cols = {row[1] for row in sqlite3.connect(db_path).execute("PRAGMA table_info(runs)")}
    expected = {
        "id", "timestamp", "engine_version", "spacy_version", "model_name", "pipeline_signature",
        "hw_fingerprint", "mode", "used_bypass", "n_workers", "batch_size", "doc_count",
        "unique_doc_count", "avg_doc_len", "duration_sec", "throughput_dps", "peak_ram_mb",
    }
    assert expected <= cols


def test_get_best_config_picks_highest_throughput(db_path):
    intel = PerformanceIntelligence(db_path)
    assert intel.get_best_config("fp-test", "sig", "balanced") is None
    _runs(intel, 300.0, 300.0, 300.0, n_workers=2, batch_size=32)
    _runs(intel, 800.0, 100.0, 800.0, n_workers=4, batch_size=64)  # one slow run does not matter
    assert intel.get_best_config("fp-test", "sig", "balanced") == (4, 64)
    _runs(intel, 900.0, 900.0, 900.0, n_workers=6, batch_size=128)
    _runs(intel, 9000.0, 9000.0, n_workers=5, batch_size=64)  # too few runs to compare
    _runs(intel, *[5000.0] * 3, n_workers=8, batch_size=64, used_bypass=True)
    assert intel.get_best_config("fp-test", "sig", "balanced") == (6, 128)
    assert intel.get_best_config("fp-test", "sig", "balanced", max_workers=4) == (4, 64)
    assert intel.get_best_config("fp-test", "sig", "performance") is None


def test_should_bypass_uses_similar_runs_only(db_path):
    intel = PerformanceIntelligence(db_path)
    assert intel.should_bypass("fp-test", "sig", 1000, 200.0) is None
    intel.record_run(_record(used_bypass=True, n_workers=0, throughput_dps=400.0))
    assert intel.should_bypass("fp-test", "sig", 1000, 200.0) is None  # only one path known
    intel.record_run(_record(used_bypass=False, throughput_dps=1200.0))
    assert intel.should_bypass("fp-test", "sig", 1000, 200.0) is False
    # dissimilar workload (10x smaller): no comparable history
    assert intel.should_bypass("fp-test", "sig", 100, 200.0) is None
    intel.record_run(_record(used_bypass=True, doc_count=40, unique_doc_count=40, throughput_dps=900.0))
    intel.record_run(_record(used_bypass=False, doc_count=40, unique_doc_count=40, throughput_dps=100.0))
    assert intel.should_bypass("fp-test", "sig", 40, 200.0) is True


@pytest.mark.parametrize(
    "mode, cores, expected",
    [("conservative", 8, 4), ("balanced", 8, 6), ("performance", 8, 7),
     ("conservative", 1, 1), ("balanced", 1, 1), ("performance", 1, 1)],
)
def test_level1_core_budgets(mode, cores, expected):
    sched = SmartScheduler(_hw(physical=cores), mode, None, "sig")
    assert sched.plan_pool(worker_mem_mb=100.0).n_workers == expected


def test_level1_ram_budget_caps_workers():
    # balanced: 65% of 2000 MB free = 1300 MB; minus 10% cache -> 1170 MB -> 2 workers of 500 MB
    sched = SmartScheduler(_hw(physical=16, free_mb=2000.0), "balanced", None, "sig")
    plan = sched.plan_pool(worker_mem_mb=500.0)
    assert plan.n_workers == 2
    assert plan.ram_budget_mb == pytest.approx(1300.0)


def test_level1_uses_history_within_constraints(db_path):
    intel = PerformanceIntelligence(db_path)
    _runs(intel, *[999.0] * 3, n_workers=3, batch_size=48)
    _runs(intel, *[5000.0] * 3, n_workers=12, batch_size=48)
    sched = SmartScheduler(_hw(physical=8), "balanced", intel, "sig")
    plan = sched.plan_pool(worker_mem_mb=100.0)
    assert plan.source == "history"
    assert plan.n_workers == 3  # 12 workers exceeds the balanced cap (6)
    assert plan.preferred_batch_size == 48


def test_level2_batch_adapts_to_size_length_and_ram():
    sched = SmartScheduler(_hw(physical=8), "balanced", None, "sig")
    short = sched.plan_batch(10_000, 50, 4, 16_000, 10_000)
    long = sched.plan_batch(10_000, 5_000, 4, 16_000, 10_000)
    assert short > long >= 1
    few = sched.plan_batch(40, 50, 4, 16_000, 10_000)
    assert few <= max(MIN_BATCH, -(-40 // (4 * 4)))  # load balancing across workers
    low_ram = sched.plan_batch(10_000, 5_000, 4, 50, 10_000)
    assert 1 <= low_ram < long


def test_autotune_candidates_by_mode():
    hw = _hw(physical=4)
    assert SmartScheduler(hw, "balanced", None, "sig", autotune=True).worker_candidates(3, 10) == [3]  # no history store
    intel_free = PerformanceIntelligence.__new__(PerformanceIntelligence)  # never queried here
    assert SmartScheduler(hw, "balanced", intel_free, "sig", autotune=True).worker_candidates(3, 10) == [3, 4]
    assert SmartScheduler(hw, "balanced", intel_free, "sig", autotune=True).worker_candidates(3, 3) == [3]  # RAM cap
    assert SmartScheduler(hw, "conservative", intel_free, "sig", autotune=True).worker_candidates(2, 10) == [2]
    assert SmartScheduler(hw, "balanced", intel_free, "sig", autotune=False).worker_candidates(3, 10) == [3]


def test_autotune_explores_then_exploits(db_path):
    intel = PerformanceIntelligence(db_path)
    sched = SmartScheduler(_hw(physical=4), "balanced", intel, "sig", autotune=True)
    plan = sched.plan_pool(worker_mem_mb=100.0)
    assert plan.n_workers == 3 and plan.candidates == [3, 4]
    assert sched.choose_workers(plan.candidates, 3)[0] == 3  # current one is untried: measure it first
    _runs(intel, 450.0, 450.0, n_workers=3)
    assert sched.choose_workers(plan.candidates, 3)[0] == 3  # two runs are not enough
    _runs(intel, 450.0, n_workers=3)
    n, why = sched.choose_workers(plan.candidates, 3)
    assert n == 4 and "exploring" in why
    _runs(intel, *[600.0] * 3, n_workers=4)
    n, why = sched.choose_workers(plan.candidates, 4)
    assert n == 4 and "best choice" in why
    # fairness: compares characters/s, not docs/s
    _runs(intel, *[300.0] * 4, n_workers=3, avg_doc_len=2000.0)
    n, why = sched.choose_workers(plan.candidates, 4)
    assert n == 2 and "next to best 3" in why  # hill climb: 3 is now best, its free neighbour is tried
    _runs(intel, *[100.0] * 3, n_workers=2)
    assert sched.choose_workers(plan.candidates, 2)[0] == 3
    # a new engine starts directly from the best historical configuration
    assert SmartScheduler(_hw(physical=4), "balanced", intel, "sig", autotune=True).plan_pool(100.0).source == "history"


@pytest.mark.parametrize("gain, expected", [(1.0, 3), (1.08, 3), (1.12, 4), (0.8, 3)])
def test_autotune_needs_a_clear_gain(db_path, gain, expected):
    intel = PerformanceIntelligence(db_path)
    sched = SmartScheduler(_hw(physical=4), "balanced", intel, "sig", autotune=True)
    for n, speed in ((2, 300.0), (3, 450.0), (4, 450.0 * gain)):
        _runs(intel, speed, speed * 0.3, speed * 1.01, n_workers=n)  # one disturbed run each
    assert sched.choose_workers([3, 4], 3)[0] == expected
    assert sched.choose_workers([3, 4], 4)[0] == (4 if gain >= 1 else 3)  # no reason to leave the fastest
    assert sched.plan_pool(100.0).n_workers == expected  # a new engine starts there


def test_autotune_settles_despite_noise(db_path):
    """4 workers are 25% faster than 3; every run is off by up to 15%."""
    rng = random.Random(3)
    speed = {2: 300.0, 3: 400.0, 4: 500.0}
    settled = 0
    for history in range(20):
        intel = PerformanceIntelligence(db_path.with_name(f"{history}.db"))
        sched = SmartScheduler(_hw(physical=4), "balanced", intel, "sig", autotune=True)
        chosen = [3]
        for _ in range(25):
            chosen.append(sched.choose_workers([3, 4], chosen[-1])[0])
            _runs(intel, speed[chosen[-1]] * rng.uniform(0.85, 1.15), n_workers=chosen[-1])
        settled += set(chosen[-10:]) == {4}
    assert settled >= 18


def test_worker_stats(db_path):
    intel = PerformanceIntelligence(db_path)
    _runs(intel, 100.0, 300.0, n_workers=2, avg_doc_len=10.0)
    _runs(intel, *[999.0] * 3, n_workers=0, used_bypass=True)
    assert intel.worker_stats("fp-test", "sig", "balanced") == {}
    _runs(intel, 200.0, n_workers=2, avg_doc_len=10.0)
    assert intel.worker_stats("fp-test", "sig", "balanced") == {2: 2000.0}
    _runs(intel, *[900.0] * 9, n_workers=2, avg_doc_len=10.0, unique_doc_count=60)
    assert intel.worker_stats("fp-test", "sig", "balanced", min_docs=200) == {2: 2000.0}
    _runs(intel, *[500.0] * 15, n_workers=2, avg_doc_len=10.0)  # old runs leave the window
    assert intel.worker_stats("fp-test", "sig", "balanced", min_docs=200) == {2: 5000.0}


def test_v10_database_is_migrated(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL, engine_version TEXT, "
        "spacy_version TEXT, model_name TEXT, pipeline_signature TEXT, hw_fingerprint TEXT, mode TEXT, "
        "used_bypass INTEGER, n_workers INTEGER, batch_size INTEGER, doc_count INTEGER, unique_doc_count INTEGER, "
        "avg_doc_len REAL, duration_sec REAL, throughput_dps REAL, peak_ram_mb REAL)"
    )
    for _ in range(3):
        conn.execute("INSERT INTO runs (timestamp, engine_version, spacy_version, model_name, pipeline_signature, "
                     "hw_fingerprint, mode, used_bypass, n_workers, batch_size, doc_count, unique_doc_count, "
                     "avg_doc_len, duration_sec, throughput_dps, peak_ram_mb) "
                     "VALUES (0, '1.0.0', 'x', 'm', 'sig', 'fp-test', 'balanced', 0, 2, 8, 10, 10, 10, 1, 10, 1)")
    conn.commit()
    conn.close()
    intel = PerformanceIntelligence(db_path)
    _runs(intel, *[500.0] * 3, workload="extractor", pool_startup_sec=1.5)
    assert intel.count_runs() == 6
    assert intel.worker_stats("fp-test", "sig", "balanced", workload="doc") == {2: 100.0}
    assert set(intel.worker_stats("fp-test", "sig", "balanced", workload="extractor")) == {4}


def test_autotune_hill_climbs_from_the_best_candidate(db_path):
    intel = PerformanceIntelligence(db_path)
    sched = SmartScheduler(_hw(physical=16), "balanced", intel, "sig", autotune=True)
    plan = sched.plan_pool(worker_mem_mb=100.0)
    assert plan.candidates == [12, 16] and sched.explore_range(plan.candidates) == (6, 16)
    _runs(intel, *[10.0] * 3, n_workers=12, avg_doc_len=100.0)  # 1000 chars/s
    _runs(intel, *[8.0] * 3, n_workers=16, avg_doc_len=100.0)
    assert sched.choose_workers(plan.candidates, 16)[0] == 13
    _runs(intel, *[9.0] * 3, n_workers=13, avg_doc_len=100.0)
    assert sched.choose_workers(plan.candidates, 13)[0] == 11
    _runs(intel, *[9.5] * 3, n_workers=11, avg_doc_len=100.0)
    n, why = sched.choose_workers(plan.candidates, 11)
    assert n == 12 and "best choice" in why
    # runs outside the explore range are ignored
    _runs(intel, *[999.0] * 3, n_workers=2, avg_doc_len=100.0)
    assert sched.choose_workers(plan.candidates, 12)[0] == 12


def test_refit_with_measured_worker_memory():
    sched = SmartScheduler(_hw(physical=8, free_mb=16_000.0), "balanced", None, "sig")
    plan = sched.plan_pool(worker_mem_mb=100.0)
    assert plan.worker_mem_source == "estimated" and plan.n_workers == 6 and plan.ram_cap > 6
    assert sched.refit_worker_memory(plan, 4_000.0)
    assert plan.worker_mem_source == "measured" and plan.worker_mem_mb == pytest.approx(4_600.0)
    assert plan.ram_cap == 2 and plan.n_workers == 2 and plan.candidates == [2]
    fixed = sched.plan_pool(worker_mem_mb=100.0, n_workers_override=5)
    sched.refit_worker_memory(fixed, 4_000.0)
    assert fixed.n_workers == 2 and fixed.candidates == [2]


def test_worker_memory_history(db_path):
    intel = PerformanceIntelligence(db_path)
    assert intel.worker_memory_mb("fp", "sig") is None
    for mb in (300.0, 500.0, 320.0):
        intel.record_worker_memory("fp", "sig", mb)
    intel.record_worker_memory("fp", "other", 900.0)
    intel.record_worker_memory("fp", "sig", 0.0)  # ignored
    assert intel.worker_memory_mb("fp", "sig") == 500.0
    for _ in range(5):  # only the most recent measurements count
        intel.record_worker_memory("fp", "sig", 310.0)
    assert intel.worker_memory_mb("fp", "sig") == 310.0
