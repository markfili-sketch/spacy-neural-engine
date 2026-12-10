# spaCy Neural Engine

[![tests](https://github.com/markfili-sketch/spacy-neural-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/markfili-sketch/spacy-neural-engine/actions/workflows/tests.yml)

An optimization layer on top of spaCy's `nlp.pipe()`: persistent workers (`spawn`), adaptive
batching, CPU- and RAM-aware worker sizing, deduplication, a byte-bounded LRU Smart Cache, an
intelligent bypass to native spaCy for small workloads, and persistent performance profiles in
SQLite. CPU only, single machine.

Design goal: **never compromise correctness** (outputs are verified identical to native spaCy in
the tests and in the benchmarks) and never pay the pool overhead when it does not pay off.

## Installation

```bash
pip install spacy-neural-engine
python -m spacy download it_core_news_sm   # optional: any spaCy model works
```

From source (with test dependencies):

```bash
git clone https://github.com/markfili-sketch/spacy-neural-engine && cd spacy-neural-engine
python -m pip install -e ".[test]"
```

Requirements: Python ≥ 3.10, `spacy>=3.5,<4`, `psutil`. `pytest` for the tests only.

## Usage

```python
import spacy
from neural_engine import NeuralEngine

def entities(doc):                     # top-level => picklable => runs inside the workers
    return [(e.text, e.label_) for e in doc.ents]

nlp = spacy.load("it_core_news_sm")

if __name__ == "__main__":             # required by the "spawn" start method
    with NeuralEngine(nlp, mode="balanced") as engine:
        docs = engine.process(texts)   # List[Doc], same order as `texts`
        print(engine.last_metrics)     # bypass, workers, batch, throughput, latency, peak RAM, fallback

    with NeuralEngine(nlp, extractor=entities) as engine:
        ents = engine.process(texts)   # List of extractor results
```

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | `"balanced"` | `conservative` (50% of physical cores, 40% of free RAM), `balanced` (75%, 65%), `performance` (cores−1, 80%) |
| `extractor` | `None` | `Callable[[Doc], Any]`; with `None` you get spaCy `Doc` objects |
| `smart_cache` | `True` | in-memory LRU cache across calls |
| `auto_profile` | `True` | read/write the SQLite history |
| `db_path` | `~/.cache/spacy_neural_engine/profiles.db` | SQLite file |
| `n_workers` (keyword) | `None` | worker-count override (still capped by the RAM budget) |
| `cache_max_mb` (keyword) | mode budget | cache limit in MB |
| `bypass_policy` (keyword) | `"auto"` | `always` (native only) / `never` (pool only) |

`engine.warmup()` starts the pool ahead of time and returns the seconds spent;
`engine.init_overhead_sec` is the cost of the constructor.

Complete examples: [`examples/basic_usage.py`](examples/basic_usage.py),
[`examples/extractor_usage.py`](examples/extractor_usage.py).

## Architecture

| Module | Component | Responsibility |
|---|---|---|
| `profiler.py` | ResourceProfiler | physical/logical cores, total/free RAM, CPU architecture, `hw_fingerprint`, `pipeline_signature` (spaCy, engine, model name/version, active pipes) |
| `scheduler.py` | IntelligentScheduler | level 1: workers within the mode's CPU/RAM budget and the estimated RAM per worker, optionally from history; level 2: batch from target characters / mean length, ≥8 tasks per worker, reduced when in-flight memory would not fit in free RAM |
| `worker_pool.py` | PersistentWorkerPool | `spawn`-based `multiprocessing.Pool`; each worker runs `spacy.load` once (package name or path, never a pickled `nlp`); returns `DocBin` bytes or extractor results; crash detection, zombie-free shutdown |
| `memory_manager.py` | MemoryManager | monitors free RAM and halves/clears the cache under pressure |
| `smart_cache.py` | SmartCache | byte-bounded LRU, key `(text_hash, pipeline_signature, extractor_id)` |
| `intelligence.py` | PerformanceIntelligence | `runs` table (hardware, versions, model, pipeline, mode, bypass, workers, batch, doc counts, mean length, duration, throughput, peak RAM); `get_best_config`, `should_bypass` |
| `bypass_manager.py` | BypassManager | native vs pool: explicit policy → history (estimated latency on similar runs) → cold-start heuristic (`<50` docs or `<25,000` chars while the pool is cold) |
| `input_manager.py` | — | validation, blake2b dedup with inverse map, length sorting, chunking |
| `adapter.py` | SpacyAdapter | native `nlp.pipe()`, `Doc` reconstruction from `DocBin` with `nlp.vocab`, model source for the workers (installed package when identical, otherwise `nlp.to_disk` into a temp dir), cache codec |
| `engine.py` | NeuralEngine | public API, orchestration, context manager, idempotent `close()` + `weakref.finalize` |

The history requires no benchmark at start-up: every `process()` adds a single INSERT with the
real metrics, and later runs use them to size the pool and decide the bypass.

### Error handling

| Event | Behaviour |
|---|---|
| A worker dies during a task (segfault, OOM kill, `os._exit`) | the pool is torn down and the unfinished documents are re-run with native spaCy: no document is lost, `last_metrics.fallback_reason` is set, a warning is logged |
| A worker dies while idle | the pool is restarted before new tasks are submitted (a worker killed while waiting can leave the task-queue lock held, which would also block `Pool.terminate()`) |
| Worker initialization error (model cannot be loaded) | native fallback; after 2 failures the pool is disabled for that engine |
| The extractor raises | `ExtractorError` is raised to the caller with the offending text; the pool stays up |
| Non-picklable extractor (e.g. a `lambda`) | `ExtractorNotPicklableWarning` and in-process execution |

## Tests

```bash
pytest     # 59 tests, ~25 s
```

They cover every module: profiler and fingerprint, SQLite schema and queries, all mode budgets,
batching, LRU and memory limits (also during `process()`), RAM pressure, dedup and ordering,
independence of duplicated `Doc`s and of the cache, bypass decisions (heuristic, history,
policies), worker crashes (during a task, while idle, at initialization), extractor errors, no
zombie processes, and outputs identical to native spaCy (all `it_core_news_sm` annotations when
installed). CI (`.github/workflows/tests.yml`) runs the suite on Python 3.10–3.13 (Linux) and
3.12 (macOS, Windows), plus a job with the real model and a reduced benchmark.

## Benchmarks

```bash
python benchmarks/run_benchmarks.py --output benchmarks/RESULTS.md
```

Compares native spaCy, `nlp.pipe(n_process=4)` and NeuralEngine (Doc, extractor and
`n_workers=4`) on reproducible synthetic datasets (small 30, medium 1,000, large 5,000,
duplicated 3,000 at 50%). It measures wall time, throughput, mean latency per document, peak RAM
(process + children), system CPU %, initialization overhead, and checks that the output is
identical to native spaCy. Measured results: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

Throughput (doc/s) from that run, 4 physical cores, `it_core_news_sm`:

| Scenario | Native | `n_process=4` | Engine, 3 workers (`balanced`) | Engine, `n_workers=4` |
|---|---:|---:|---:|---:|
| Medium (1,000) | 193 | 445 | 439 | 557 |
| Large (5,000) | 191 | 570 | 459 | 599 |
| Duplicated (3,000, 50%) | 173 | 488 | 938 | 1,147 |

## Known limitations

- **Modes and core count.** `balanced` and `performance` leave at least one core to the main
  process: on 4 cores they use 3 workers and, without duplicates, are slower than `n_process=4`
  (large: 459 vs 570 doc/s in the reference run). With `n_workers=4` the engine beats
  `n_process=4` (599 doc/s). The clear win comes with repeated/duplicated inputs and repeated
  calls, thanks to dedup, the cache and the persistent pool.
- **Overhead on small batches.** In bypass mode the engine adds hashing, dedup and cache copies:
  about +5% over native `nlp.pipe()` on the median of 15 batches of 30 documents.
- **Pool start-up.** About 1 s once per engine (spawn + `spacy.load` in every worker); the bypass
  avoids it for small workloads while the pool is cold. With `spawn`, the main script must use
  `if __name__ == "__main__":`.
- **`doc.tensor` is not transferred.** `DocBin` does not serialize the tensor: `Doc`s produced by
  the pool have an empty `doc.tensor`, so `similarity()`/`.vector` of models without static
  vectors (e.g. `*_sm`) differ from native spaCy. All annotations (tokens, POS, tags, lemmas,
  morphology, dependencies, entities, sentences, `user_data`) are identical.
- **Cache.** Cached `Doc`s are copies (`Doc.copy()`): this costs memory and some main-process
  time; for one-shot workloads without repetition use `smart_cache=False`. The size of cached
  `Doc`s is estimated, not measured exactly. Extractor results for duplicated texts are the same
  object, not copies.
- **History.** The native/pool comparison uses the mean throughput of similar runs and does not
  model pool start-up cost; while only one path exists in the history for a given size, the
  cold-start heuristic is used.
- **`multiprocessing` internals.** Crash detection and the task-queue lock recovery rely on
  internal attributes of CPython's `multiprocessing.Pool` (`_pool`, `_inqueue._rlock`).
- **Scope.** No GPU support, no distributed computing, no ML-based scheduling.

## License

[MIT](LICENSE)
