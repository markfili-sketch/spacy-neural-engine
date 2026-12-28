# spaCy Neural Engine

[![tests](https://github.com/markfili-sketch/spacy-neural-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/markfili-sketch/spacy-neural-engine/actions/workflows/tests.yml)

An optimization layer on top of spaCy's `nlp.pipe()`: persistent workers (`spawn`), adaptive
batching, CPU- and RAM-aware worker sizing, deduplication, a byte-bounded LRU Smart Cache, an
intelligent bypass to native spaCy for small workloads, and persistent performance profiles in
SQLite. CPU only, single machine.

Design goal: **never compromise correctness** (outputs are verified identical to native spaCy in
the tests and in the benchmarks) and never pay the pool overhead when it does not pay off.

**When it helps, and when it does not** ([tests on public data](https://github.com/markfili-sketch/spacy-neural-engine/blob/main/benchmarks/external/RESULTS.md), 4 cores, English, Italian and
Chinese): it is 2.5–3.4× faster than plain `nlp.pipe()`, but on distinct texts it is on par with
`nlp.pipe(texts, n_process=4, batch_size=max(1, len(texts) // 32))`. It pays off in a long-lived process that
runs only some components (`projection`) or sees the same texts again. For a single run in a
new process, `n_process` with a suitable batch size is faster (1.5–2.8× in those tests).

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

**New in 2.2.0:** tasks limited in characters (3× faster with a few very long texts among short ones),
autotune on medians, projection dependencies, `on_hung_worker`, `CustomComponentWarning` and
`ProjectionWarning`, a better first estimate of the workers' memory.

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

    # v2: run only what the extractor needs, and spot-check the pool against native spaCy
    with NeuralEngine(nlp, extractor=entities, projection=["ner"], prestart=True) as engine:
        ents = engine.process(texts, verify=True)
        print(engine.last_metrics.verify, engine.health)   # VerifyReport(...), "green"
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
| `transfer_tensors` (keyword) | `True` | send `doc.tensor` back from the workers, so `Doc`s are identical to native spaCy; `False` saves IPC when only annotations are needed |
| `autotune` (keyword) | `True` | on large workloads, measure other worker counts (three runs each, compared by their median) and move to one only if it is over 10% faster (needs `auto_profile`) |
| `projection` (keyword) | `None` | run only these components, e.g. `["ner"]`, in the workers and on the native path; what they cannot work without is kept automatically (`engine.components` lists what runs), and a `ProjectionWarning` names what can still influence them; attributes of the excluded components stay empty |
| `prestart` (keyword) | `False` | start the worker processes in the background when the engine is created |
| `verify_fraction` (keyword) | `0.05` | share of pool-processed documents re-checked by `process(..., verify=True)` (at least 8) |
| `strict_verify` (keyword) | `False` | verify every call and, if a sampled document differs, re-run all pool results of that call with native spaCy before returning them |
| `task_timeout` (keyword) | `300.0` | watchdog: a worker that has work and returns nothing for this many seconds is killed and `on_hung_worker` applies; `None` disables it |
| `on_hung_worker` (keyword) | `"native"` | `"native"` re-runs the unfinished documents in the main process, which can hang too if a text is the cause; `"raise"` raises `WorkerHungError`, whose `documents` are the positions of the suspect texts, and keeps the results already received in the cache |

`engine.process(texts, verify=True)` (or `verify=0.2`) re-processes a sample of the documents
that went through the pool with native spaCy and compares tokens, tags, morphology, lemmas,
dependencies, entities, sentences and `doc.tensor` (or the extractor result). The report is in
`last_metrics.verify`. By default the results returned are the pool's. With
`strict_verify=True` every call is verified (unless `process` gets `verify=False`) and a single
mismatch makes the engine re-run all the pool results of that call with native spaCy, so the
caller gets native output (`last_metrics.verify_rerun` counts them). The mismatch counts as a
pool failure: after two, the pool is disabled and the health turns red.

`engine.health` / `last_metrics.health` is `"green"`, `"yellow"` (degraded: a pool failure with
native re-run, a verification mismatch, or a non-picklable extractor running in-process; see
`health_reason`) or `"red"` (pool disabled, native spaCy only), so a service can monitor it
without parsing logs.

`engine.warmup()` starts the pool ahead of time and returns the seconds spent
(`warmup(wait=False)` returns at once and lets the workers load in the background);
`engine.init_overhead_sec` is the cost of the constructor.

Complete examples: [`examples/basic_usage.py`](examples/basic_usage.py),
[`examples/extractor_usage.py`](examples/extractor_usage.py).

## Architecture

| Module | Component | Responsibility |
|---|---|---|
| `profiler.py` | ResourceProfiler | physical/logical cores, total/free RAM, CPU architecture, `hw_fingerprint`, `pipeline_signature` (spaCy, engine, model name/version, active pipes) |
| `scheduler.py` | IntelligentScheduler | level 1: workers within the mode's CPU/RAM budget and the RAM per worker (measured on this machine when available, otherwise estimated from the model size), or the historically fastest; autotune: on workloads of 200+ docs, measures the mode's count and the physical core count, then hill-climbs (best ± 1, down to half the mode's count) by median characters/s over at least 3 runs (pool start-up excluded), and leaves the mode's count only for a gain over 10%; level 2: batch from target characters / mean length, ≥8 tasks per worker, at most twice the average characters in a task ([measured](benchmarks/batching/RESULTS.md)), reduced when in-flight memory would not fit in free RAM |
| `worker_pool.py` | PersistentWorkerPool | own `spawn` worker processes, each with a private duplex pipe (no shared queue lock, no `multiprocessing.Pool` internals); each worker runs `spacy.load` once (package name or path, never a pickled `nlp`); returns `DocBin` bytes + `doc.tensor` arrays, or extractor results; at most 2 tasks in flight per worker; crash detection via process sentinels; zombie-free shutdown |
| `memory_manager.py` | MemoryManager | monitors free RAM and halves/clears the cache under pressure |
| `smart_cache.py` | SmartCache | byte-bounded LRU, key `(text_hash, pipeline_signature, extractor_id)` |
| `intelligence.py` | PerformanceIntelligence | `runs` table (hardware, versions, model, pipeline, mode, workload type, bypass, workers, batch, doc counts, mean length, duration, pool start-up, throughput, peak RAM); `worker_memory` table (largest worker RSS after each pool run); `get_best_config`, `worker_stats`, `should_bypass`, `worker_memory_mb`; v1.0/v1.1 databases are migrated automatically |
| `bypass_manager.py` | BypassManager | native vs pool: explicit policy → history (estimated latency on similar runs) → single worker (a pool of 1 adds IPC without parallelism: native) → cold-start heuristic (`<50` docs or `<25,000` chars while the pool is cold, unless the few documents hold ≥400,000 chars and none holds over a quarter of them) |
| `dependencies.py` | — | which annotations each component reads and writes (spaCy's metadata, plus a table for what it does not declare, lemmatizer modes and ruler patterns); which components are custom |
| `verification.py` | — | sampled comparison of pool results with native spaCy (`verify=True`), structured `VerifyReport` |
| `input_manager.py` | — | validation, blake2b dedup with inverse map, length sorting, chunking |
| `adapter.py` | SpacyAdapter | native `nlp.pipe()`, `Doc` reconstruction from `DocBin` with `nlp.vocab` (tensors restored), model source for the workers (installed package when name, version, components and `model_fingerprint` match, otherwise `nlp.to_disk` into a temp dir), cache codec |
| `engine.py` | NeuralEngine | public API, orchestration, projection, health, context manager, idempotent `close()` + `weakref.finalize` |

The history requires no benchmark at start-up: every `process()` adds a single INSERT with the
real metrics, and later runs use them to size the pool and decide the bypass.

### Error handling

| Event | Behaviour |
|---|---|
| A worker dies during a task (segfault, OOM kill, `os._exit`) | detected through its process sentinel (no hang); the unfinished documents are re-run with native spaCy, so no document is lost; `last_metrics.fallback_reason` is set and a warning is logged |
| A worker dies while idle | it is replaced before new tasks are sent; nothing is lost and the other workers are untouched |
| Worker initialization error (model cannot be loaded) | native fallback; after 2 failures the pool is disabled for that engine |
| The installed package differs from your `nlp` (fine-tuned or edited weights with the same name and version) | each worker compares the `model_fingerprint` of what it loaded with yours and refuses to start; the engine then serializes your `nlp` and restarts the workers from it (a warning is logged, no document is affected) |
| A worker stays alive but stops answering (deadlock, endless loop) | after `task_timeout` seconds without a result it is killed and its documents are re-run natively (`WorkerHungError` in `fallback_reason`), or the error is raised with `on_hung_worker="raise"` |
| Strict verification finds a mismatch | all pool results of the call are replaced by native output; counts as a pool failure |
| The extractor raises | `ExtractorError` is raised to the caller with the offending text; the pool stays up |
| Custom components in the pipeline | `CustomComponentWarning` when the engine is created: the workers rebuild them from their configuration, and the fingerprint does not cover their code or unserialized state |
| Non-picklable extractor (e.g. a `lambda`) | `ExtractorNotPicklableWarning` and in-process execution |

## Tests

```bash
pytest     # 119 tests, ~90 s
```

They cover every module: profiler and fingerprint, SQLite schema and queries, all mode budgets,
batching, LRU and memory limits (also during `process()`), RAM pressure, dedup and ordering,
independence of duplicated `Doc`s and of the cache, bypass decisions (heuristic, history,
policies), worker crashes (during a task, while idle, at initialization), extractor errors, no
zombie processes, autotuning and hill climbing, measured worker memory, projection, health states, sampled and strict verification, model fingerprints, projection dependencies, custom components, the hung-worker watchdog, the single-worker bypass, background start-up, v1.0 database migration, and outputs identical to native spaCy
(all `it_core_news_sm` annotations and `doc.tensor`/`similarity()` when the model is installed). `tests/test_invariants.py` compares random sessions (texts,
tokenizers, projections, cache sizes, repeated calls) with native spaCy; set `NE_FUZZ_SESSIONS` to run more. CI (`.github/workflows/tests.yml`) runs the suite on Python 3.10–3.13 (Linux) and
3.12 (macOS, Windows), and again with the real model on Python 3.10, 3.12 and 3.13 (Linux) and 3.12
(macOS, Windows), plus a reduced benchmark.

## Benchmarks

```bash
python benchmarks/run_benchmarks.py --models it_core_news_sm,it_core_news_md,it_core_news_lg \
    --repeats 3 --output benchmarks/RESULTS.md
```

Compares native spaCy, `nlp.pipe(n_process=4)` and NeuralEngine (Doc output and extractor) on
reproducible synthetic datasets (small 30, medium 1,000, large 5,000, duplicated 3,000 at 50%).
Each scenario runs several times on different datasets of the same shape; the report gives the
median and min–max throughput, mean latency per document, peak RAM (process + children), system
CPU %, initialization overhead, and checks that every output is identical to native spaCy.

Median throughput (doc/s) over 3 repetitions, v2.2.0, 4 physical cores, `balanced` mode with
autotune (it settled on 4 workers for every model). Every engine output is verified identical to native
spaCy, `doc.tensor` included. "Projection" is the extractor engine with
`projection=["ner", "lemmatizer"]` (the extractor reads entities and lemmas; `tok2vec` is kept automatically):

| Model | Scenario | Native | `n_process=4` | Engine (Doc) | Engine (extractor) | Engine (extractor + projection) |
|---|---|---:|---:|---:|---:|---:|
| `it_core_news_sm` | 5,000 docs | 249 | 739 | 829 | 934 | 1,099 |
| `it_core_news_sm` | 3,000 docs, 50% duplicates | 270 | 728 | 1,584 | 1,851 | 2,231 |
| `it_core_news_md` | 5,000 docs | 236 | 691 | 683 | 803 | 945 |
| `it_core_news_md` | 3,000 docs, 50% duplicates | 235 | 626 | 1,340 | 1,584 | 1,842 |
| `it_core_news_lg` | 5,000 docs | 221 | 602 | 660 | 773 | not run¹ |
| `it_core_news_lg` | 3,000 docs, 50% duplicates | 235 | 582 | 1,374 | 1,346 | not run¹ |

Peak memory in MB for the 5,000 documents, main process and children. RSS counts the pages shared by
forked processes once per process; **PSS divides them among the processes, so it is the memory really used**:

| Model | `n_process=4` RSS | `n_process=4` PSS | Engine (Doc) RSS | Engine (Doc) PSS |
|---|---:|---:|---:|---:|
| `it_core_news_sm` | 8,507 | 3,810 | 3,276 | 3,089 |
| `it_core_news_md` | 9,418 | 4,134 | 4,299 | 4,112 |
| `it_core_news_lg` | 11,595 | 4,363 | 6,878 | 6,698 |

By PSS the engine uses 19% less with the small model, the same with the medium one and **54% more with
the large one**: each of its workers has its own copy of the vectors, which forked processes share.

**How to read this table.** The `n_process=4` column uses spaCy's default batch size of 1,000, which
splits these datasets unevenly among the processes and slows that baseline down. In the
[tests on public data](https://github.com/markfili-sketch/spacy-neural-engine/blob/main/benchmarks/external/RESULTS.md), with one batch per 1/32 of the documents, `n_process=4` ties with the
engine on distinct texts (ratio 1.02–1.09 for `Doc` output). The gain on duplicates comes from
processing each text once: `dict.fromkeys(texts)` gives `n_process=4` most of the same advantage (the
engine is then 1.13–1.24× faster, and joblib workers are as fast or faster).

What holds in every run: **duplicates** (2.1–2.4× `n_process=4` without deduplication, `Doc` output),
**projection** (+13–21% over the same extractor engine without it) and the **cache** (a second pass over
the same input: over 31,000 doc/s). On **unique documents** the engine went from −1% to +12% against
`n_process=4` with `Doc` output, and from +16% to +28% with an extractor. Treat differences under ~15% on
unique documents as noise: throughput between runs of the same benchmark varies by 10–20%.

¹ Three engines with four `_lg` workers each, plus `n_process=4`, do not fit in 15.7 GB of RAM.

All tables, including min–max spread, latency, peak RAM, CPU and init overhead:
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

## Known limitations

- **Memory with large vectors.** Every worker loads its own copy of the static vectors (393–573 MB for
  `_lg`), so with these models the engine uses more memory than `n_process=4`, whose forked processes share
  them on Linux (see the PSS table above).
- **Few, very long documents.** Below 50 documents a cold engine uses the pool only from 400,000
  characters on, when no text holds more than a quarter of them. Measured on 4 cores with `_sm` models,
  start-up included: 4 texts of 100,000 characters +11–12%, 20 of 20,000 characters +20–34%; at 200,000
  characters in all, or with only two texts, native spaCy is faster. One very long text is never split.
- **Defects of 2.1.0, fixed in 2.1.1.** Workers ignored a customized tokenizer (special cases, infix
  rules, a Chinese user dictionary) and returned results of the standard one without an error; and
  the pool could freeze on long documents. With 2.1.0, use `bypass_policy="always"` in these cases.
- **Autotune needs a few large runs.** The worker count is learned from real workloads (200+
  documents): the first runs explore (two starting points, then one neighbour at a time, three
  runs each), and each pool resize costs one start-up (about 1 s). In the
  benchmark this shows as a low minimum of the 5,000-document scenario (712 doc/s vs an 829 median
  for `it_core_news_sm`, still on 3 workers). `conservative` never explores beyond its budget.
- **Overhead on small batches.** In bypass mode the engine adds hashing, dedup and cache copies:
  +5–10% over native `nlp.pipe()` on the median of 15 batches of 30 documents.
- **Single benchmark machine, noisy numbers.** All numbers come from one 4-core Linux machine with
  Italian pipelines and synthetic news-like text; between runs, even native spaCy varies by about
  ±10%. Results on other hardware, languages and text distributions may differ. An independent
  run on 2 cores / 4 GB confirmed identical outputs and the gains on duplicates and extractors.
  Contributions of benchmark runs are welcome.
- **Autotune on noisy machines.** Medians over three runs or more ignore a single disturbed run, and
  differences up to 10% do not move the pool, so a worker count up to 10% faster than the mode's own can be
  missed. If two of the first three runs of a count are disturbed, the engine can still settle on
  another one. Pass `n_workers` when you know the best value.
- **Pool start-up.** About 1 s once per engine (spawn + `spacy.load` in every worker); the bypass
  avoids it for small workloads while the pool is cold. With `spawn`, the main script must use
  `if __name__ == "__main__":`.
- **Cache.** Cached `Doc`s are copies (`Doc.copy()`): this costs memory and some main-process
  time; for one-shot workloads without repetition use `smart_cache=False`. The size of cached
  `Doc`s is estimated, not measured exactly. Extractor results for duplicated texts are the same
  object, not copies.
- **Worker memory before the first run.** Until a worker has been measured on this machine, its RAM is
  estimated from the files of the model ([`benchmarks/worker_memory.py`](benchmarks/worker_memory.py)).
  Fitted on the first seven models, then checked on the last two:

  | Model | Up to 2.1.1 (MB) | Now (MB) | Measured (MB) |
  |---|---:|---:|---:|
  | `en_core_web_sm` | 186 | 179 | 180 |
  | `it_core_news_sm` | 189 | 191 | 156 |
  | `zh_core_web_sm` | 338 | 483 | 483 |
  | `en_core_web_md` | 285 | 396 | 389 |
  | `it_core_news_md` | 279 | 367 | 363 |
  | `en_core_web_lg` | 1,211 | 778 | 760 |
  | `it_core_news_lg` | 1,654 | 927 | 914 |
  | `de_core_news_md` | 300 | 461 | 460 |
  | `fr_core_news_lg` | 1,680 | 986 | 1,120 |

  Transformer models were not checked. After the first pool run the real RSS (+15% margin) replaces the
  estimate, is stored in the history and is used by every later engine; if it lowers the RAM cap, the
  pool shrinks before the next call.
- **History.** The native/pool bypass comparison uses the median throughput of similar runs; while
  only one path exists in the history for a given size, the cold-start heuristic is used.
- **Tensor transfer cost.** Sending `doc.tensor` back costs extra IPC (about 4 bytes × width per
  token); pass `transfer_tensors=False` if you only need annotations.
- **Projection.** The engine does not guess which components an *extractor* needs. It does keep what the
  listed *components* cannot work without: English `["lemmatizer"]` also runs `tagger`, `parser` and
  `attribute_ruler` (alone it gave a different lemma for 29% of the tokens), Italian `["lemmatizer"]` only
  `tok2vec`. Weaker influences give a `ProjectionWarning` instead, because including them would cost the
  speed the projection is for: `ner` does not cross the sentence boundaries set by `parser`, and without it
  2 to 9 texts in 400 had different entities (Chinese, English and Italian `_sm`). List `parser` too for
  the entities of the full pipeline. Custom components should declare what they read with
  `requires=[...]`. `verify=True` compares against native spaCy *with the same projection*, so it checks
  the pool, not your choice of components.
- **Small machines.** A pool of one worker only adds IPC, so with `bypass_policy="auto"` the
  engine runs native spaCy whenever the scheduler would use a single worker (for example
  `balanced` on 2 physical cores). Deduplication and the cache still apply.
- **Verification cost.** `verify=True` re-runs the sample in the main process (about 5% more
  work by default); its time is excluded from the history. Verification is a sample: with
  `strict_verify` a systematic error is caught and corrected, but a rare error on a document
  outside the sample is not.
- **Model fingerprint.** It covers the tokenizer, weights, component settings, patterns, lookup
  tables and static vectors (CRC32 of the vector table), not the code of custom components, nor state
  they do not serialize (a `CustomComponentWarning` says so; check them with `verify=True`). It costs
  about 0.1 s (`_sm`/`_md`) to 0.35 s (`_lg`), or about 1 s for Chinese pipelines, when the engine is created and again in each worker at
  start-up, and only when the workers would load an installed package.
- **Watchdog.** A hung worker is detected only after `task_timeout` seconds (default 300) without
  any result. If the hang is caused by the text itself, the native re-run in the main process
  can hang too: use `on_hung_worker="raise"` with `bypass_policy="never"` for texts you do not trust. A very slow but legitimate task (huge documents on a large model) needs a
  larger `task_timeout`.
- **Scope.** No GPU support, no distributed computing, no ML-based scheduling.

## License

[MIT](LICENSE)
