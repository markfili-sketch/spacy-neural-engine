# External tests: results

Engine v2.1.0 (`e519788`), 22 December 2026, one Linux machine with 4 cores and 16 GB, Python 3.13,
spaCy 3.8.21. The questions, data, licenses and decision rule are in [PROTOCOL.md](PROTOCOL.md), fixed
before the results; what was added later is marked. Raw numbers: `results/`; tables: `summarize.py`.

## Summary

1. With standard models the engine returned exactly what spaCy returns: 0 differing documents out of
   3,200 in each of English, Italian and Chinese.
2. **Two defects.** With a customized tokenizer it returned wrong results (up to 296 documents of 300).
   With long documents it froze and never returned. Both are fixed on the branch
   `fix-tokenizer-and-deadlock`, not merged.
3. It is 2.5 to 3.4 times faster than plain spaCy, but on distinct texts it is **not faster than
   `nlp.pipe(n_process=4)` once that is given a sensible batch size**. The README's comparison leaves
   the default of 1,000, which slows the baseline down.
4. On repeated texts almost all of the gain comes from removing repetitions. One line of Python gives
   the baseline the same advantage.
5. Running only the entity component (`projection`) is a real gain: about 2 times in English and
   Italian. In Chinese the planned test is a tie.
6. For a single run in a new process it is slower than `n_process=4`, by 1.5 to 2.8 times.

## Speed

Ratio = baseline time / engine time, so above 1 the engine is faster. Median (min-max) of slices 4-8,
after the three learning slices. Rule: >= 1.15 better, <= 0.87 worse, otherwise tie.

| Test | Baseline | en | it | zh |
|---|---|---|---|---|
| Distinct, `Doc` | native | **2.65** (2.42-3.53) | **2.52** (2.41-3.02) | **3.40** (2.76-3.71) |
| Distinct, `Doc` | `n_process=4`, default batch | **2.53** (1.66-2.69) | **2.01** (1.98-2.91) | **2.64** (2.02-2.91) |
| Distinct, `Doc` | `n_process=4`, batch = n/32 | 1.04 (0.94-1.07) tie | 1.02 (0.97-1.13) tie | 1.09 (1.02-1.18) tie |
| Distinct, extractor | `n_process=4`, batch = n/32 | 1.04 (0.99-1.12) tie | **1.16** (1.05-1.26) | 1.11 (1.01-1.23) tie |
| Distinct, extractor | joblib | 0.95 (0.90-0.99) tie | 1.00 (0.85-1.07) tie | 0.94 (0.78-1.07) tie |
| Repeated, extractor | `n_process=4` | **3.81** (1.44-5.29) | **2.85** (2.14-3.33) | **4.14** (3.78-4.49) |
| Repeated, extractor | same + `dict.fromkeys` | 1.13 (0.32-1.45) tie | **1.21** (0.92-1.29) | **1.24** (1.16-1.39) |
| Repeated, extractor | joblib + `dict.fromkeys` | 0.80 (0.26-1.00) worse | 0.73 (0.53-0.79) worse | 0.88 (0.72-0.92) tie |
| Entities only | `n_process=4` + `select_pipes` | **2.10** (1.94-2.45) | **2.23** (1.73-2.46) | 1.04 (0.62-1.77) tie |

- **Batch size.** Slices have 400 documents, so with spaCy's default of 1,000 one process gets them all.
  The README's 5,000-document scenario suffers less, but its five batches are still uneven.
- **Learning.** In slices 1-3 the engine is about half as fast as the tuned `n_process=4` on distinct
  texts (0.47 to 0.69): each change of worker count restarts the pool. In the English repeated test it
  was still restarting at slices 4 and 5.
- **Entities only, added later.** joblib workers with the same two components are a stronger baseline.
  With 4 fixed workers the engine still wins, about 1.7 times in English and 1.3 in Chinese
  (`results/extra-checks.txt`). The Chinese tie above comes from slices spent trying 2 and 3 workers.

One run in a new process, start-up included (T5, median seconds of 3):

| Documents | Runner | en | it | zh |
|---|---|---:|---:|---:|
| 200 | native | 2.8 | 2.4 | 6.7 |
| 200 | `n_process=4`, batch = n/32 | 1.3 | 1.1 | 2.5 |
| 200 | engine | 3.6 | 2.9 | 5.7 |
| 1,000 | native | 16.0 | 13.3 | 28.8 |
| 1,000 | `n_process=4`, batch = n/32 | 5.2 | 4.1 | 9.6 |
| 1,000 | engine | 7.6 | 6.2 | 14.8 |

With 200 documents in English and Italian the engine is slower even than plain spaCy.

**Small batches** (30 questions): within 1% of native in English and Italian, +5% in Chinese, so the
overhead is as small as the README says or smaller.

**Memory.** The README adds up RSS, which counts pages shared between forked processes once per
process. Counting them once (PSS), the advantage disappears:

| Peak MB, 4 workers | en RSS | en PSS | it RSS | it PSS | zh RSS | zh PSS |
|---|---:|---:|---:|---:|---:|---:|
| `n_process=4` | 5,003 | 1,902 | 5,378 | 2,165 | 11,366 | 4,956 |
| engine | 2,331 | 1,997 | 2,485 | 2,149 | 5,942 | 5,606 |

## Identity and labels

Standard models: 0 differing documents of 3,200 per language, for `Doc` output (all fields and the
tensor) and for the extractor. The control (native, batch 32) also gives 0.

Against human labels the engine scores exactly as spaCy, as it must. These scores describe the models:

| Treebank | Words F1 | UPOS F1 |
|---|---:|---:|
| English PUD | 98.79 | 94.51 |
| Italian PUD | 99.71 | 93.45 |
| Chinese PUD (traditional script) | 78.92 | 56.04 |
| Chinese GSDSimp | 78.99 | 58.54 |

Only the first three went through the workers; GSDSimp (500 sentences) was small enough for the
engine's native path. Chinese UPOS is low partly because segmentation errors count as tag errors.

Chinese word segmentation on GSDSimp, one process:

| Tool | Words F1 | Characters/s |
|---|---:|---:|
| jieba | 79.89 | 377,883 |
| spaCy tokenizer (pkuseg) | 78.99 | 48,365 |
| SnowNLP | 78.60 | 10,537 |
| THULAC | 78.32 | 61,989 |
| spaCy full pipeline | 78.99 | 7,239 |

If only word boundaries are needed, jieba is about 50 times faster than the full spaCy pipeline at the
same quality. No tool follows this treebank's segmentation standard, so the F1 values are close to each
other and none is high. Baidu LAC could not be tested: it does not build on Python 3.13.

## Stress cases

| Case | v2.1.0 | With the fixes |
|---|---|---|
| Tokenizer special case (common word) | **296 of 300 documents wrong** | 0 wrong |
| Tokenizer infix rule removed | **169 of 300 wrong** | 0 wrong |
| Chinese user dictionary (5 words) | **32 of 200 wrong** | 0 wrong |
| 60 whole articles (3.8 million characters), `Doc` | **frozen, stopped after 150 s** | 41.7 s |
| Same, extractor | 59.5 s | not repeated |
| Same, `nlp.pipe(n_process=4)` | 28.4 s | - |
| 24 longest articles | native path: 32.8 s against 31.6 s | not repeated |
| Entity ruler ids, span ruler | 0 wrong | 0 wrong |
| Custom component with an extension | 0 wrong, but the pool cannot load it: native only | same |
| 100 odd strings (empty, control characters, emoji, right-to-left) | 0 wrong | 0 wrong |

- **Tokenizer (H1 confirmed).** The workers' model check covered the components, not the tokenizer, so
  they loaded the plain package. No error is raised. `verify=True` does notice (health yellow) but is
  off by default, and without `strict_verify` the wrong results are still returned.
- **Freeze (H2 confirmed).** The main process was blocked sending a task to a busy worker, so it could
  no longer read results, and the watchdog runs in that same loop. The planned case used 24 articles
  and did not reach the pool; the 60-article cases were added for this.
- **Missed parallelism.** Below 50 documents a cold engine always uses native spaCy, however long the
  texts are: 24 articles are 1.8 million characters and use one core. Not changed.

H3 and H4 are also confirmed (rows "same + `dict.fromkeys`" and "default batch").

## The fixes

Branch `fix-tokenizer-and-deadlock`: the fingerprint includes the tokenizer, and each worker reads its
tasks in a background thread. Two regression tests fail on v2.1.0 and pass there; all 92 tests pass on
the test machine. Speed is unchanged within noise. Cost: about 1 s more at start-up for Chinese
pipelines, whose dictionaries are 65 MB, in the main process and in each worker.

## Limits

One 4-core machine, small (`_sm`) models only, slices of 400 documents, encyclopedic text; the Italian
is machine-translated. The README's 5,000-document scenario was not repeated. The repeated texts are
one paragraph per question: real repetition, but 2.9 to 4.7 copies each on average is favourable to
deduplication. The memory test and the stress cases ran once.

## Reproduce

```bash
pip install -e . joblib jieba thulac snownlp spacy-pkuseg   # plus the three _sm models
cd benchmarks/external
python get_data.py DATA && python run_external.py DATA en results/en.json   # also it, zh
python run_labels.py DATA results/labels.json
python run_stress.py DATA results/stress.json    # keeps finished cases; delete the file to repeat
python summarize.py
```
