# spaCy Neural Engine v2.0.0 – benchmark

- spaCy 3.8.21, Python 3.13.18
- Hardware: 4 physical / 4 logical cores, 15.7 GB RAM
- NeuralEngine mode=`balanced` (autotune on); baseline multiprocessing n_process=4
- Each scenario runs 3 times on different reproducible synthetic datasets of the same shape (fixed seeds); tables show the median and the min–max throughput
- The engines keep their pool and SQLite history across repetitions and scenarios, as in real use: autotune explores worker counts in the first large runs
- CPU % = average system-wide utilization (100% = all cores) during the measurement
- Identical output = same tokens, POS, tags, lemmas, dependencies, morphology, entities, sentences and `doc.tensor` (atol 1e-5), or the same extractor result, as native spaCy
- The projection runners (`--projection ner,lemmatizer`) were run for `it_core_news_sm` and `it_core_news_md`. `it_core_news_lg` was run in a separate invocation without them: three engines with 4 `_lg` workers each plus `n_process=4` do not fit in 15.7 GB of RAM
- This machine was noticeably noisier than on 2026-12-10 (native spaCy itself varies by ±10% between runs); compare runners within the same table, not across reports

## Model `it_core_news_sm` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 0.379 | it_core_news_sm |
| spaCy n_process=4: process start-up on every call | 0.038 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.011 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.003 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor, projection=ner+lemmatizer): constructor | 0.002 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 1.046 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 1.054 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor, projection=ner+lemmatizer): persistent pool start-up (one-off) | 1.100 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.053 | 569 | - | 1.757 | 0 | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.054 | 553 | - | 1.809 | 0 | 0 | yes | - | median of 15 different batches; +3.0% vs native |
| NeuralEngine (extractor) | 0.055 | 544 | - | 1.839 | 0 | 0 | yes | - | median of 15 different batches; +4.7% vs native |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.048 | 624 | - | 1.603 | 0 | 0 | yes | - | median of 15 different batches; -8.7% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.048 | 630 | 508–643 | 1.588 | 172 | 29 | n/a | ref. |  |
| spaCy n_process=4 | 0.100 | 299 | 260–307 | 3.349 | 733 | 32 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 0.047 | 639 | 590–673 | 1.566 | 172 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 0.056 | 538 | 337–577 | 1.858 | 172 | 27 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.055 | 542 | 482–565 | 1.844 | 172 | 26 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.045 | 674 | 467–692 | 1.485 | 172 | 26 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 5.276 | 190 | 182–211 | 5.276 | 666 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 2.255 | 444 | 382–445 | 2.255 | 3,273 | 78 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 4.346 | 230 | 215–249 | 4.346 | 728 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 2.368 | 422 | 283–551 | 2.368 | 1,746 | 89 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (207,668 chars/s) |
| NeuralEngine (extractor) | 3.324 | 301 | 273–531 | 3.324 | 2,372 | 73 | no | yes | pool warm, workers=2, batch=62, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: exploring n_workers=2 (next to best 3) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.698 | 589 | 313–819 | 1.698 | 3,107 | 89 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=7; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (279,989 chars/s) |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 25.470 | 196 | 178–205 | 5.094 | 1,597 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 10.390 | 481 | 455–512 | 2.078 | 8,377 | 92 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 22.623 | 221 | 216–227 | 4.525 | 1,822 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 11.741 | 426 | 385–449 | 2.348 | 3,767 | 72 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (196,919 chars/s) |
| NeuralEngine (extractor) | 9.020 | 554 | 402–587 | 1.804 | 3,714 | 81 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (252,824 chars/s) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 7.620 | 656 | 649–698 | 1.524 | 4,331 | 82 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=108; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (298,072 chars/s) |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 14.597 | 206 | 180–214 | 4.866 | 1,876 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 5.562 | 539 | 404–584 | 1.854 | 9,342 | 90 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 12.522 | 240 | 220–243 | 4.174 | 1,992 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 2.795 | 1,073 | 1,042–1,124 | 0.932 | 3,299 | 87 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (202,517 chars/s) |
| NeuralEngine (extractor) | 2.364 | 1,269 | 1,260–1,439 | 0.788 | 3,110 | 96 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (259,930 chars/s) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.925 | 1,559 | 1,431–1,661 | 0.642 | 3,103 | 93 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=46; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (305,219 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.103 | 29,057 | 25,531–29,421 | 0.034 | 2,984 | 27 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |

## Model `it_core_news_md` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 1.043 | it_core_news_md |
| spaCy n_process=4: process start-up on every call | 0.071 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.008 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.003 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor, projection=ner+lemmatizer): constructor | 0.003 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 1.766 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 1.754 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor, projection=ner+lemmatizer): persistent pool start-up (one-off) | 1.707 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.055 | 544 | - | 1.837 | 0 | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.062 | 481 | - | 2.079 | 0 | 0 | yes | - | median of 15 different batches; +13.1% vs native |
| NeuralEngine (extractor) | 0.060 | 499 | - | 2.005 | 0 | 0 | yes | - | median of 15 different batches; +9.1% vs native |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.054 | 560 | - | 1.787 | 0 | 0 | yes | - | median of 15 different batches; -2.7% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.059 | 508 | 423–547 | 1.970 | 1,598 | 27 | n/a | ref. |  |
| spaCy n_process=4 | 0.162 | 185 | 180–222 | 5.407 | 7,802 | 42 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 0.052 | 576 | 528–603 | 1.735 | 1,598 | 29 | n/a | yes |  |
| NeuralEngine (Doc) | 0.066 | 454 | 352–549 | 2.202 | 1,598 | 30 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.064 | 466 | 447–502 | 2.145 | 1,598 | 27 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.052 | 577 | 552–658 | 1.733 | 1,598 | 26 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 5.480 | 182 | 172–196 | 5.480 | 1,597 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 2.669 | 375 | 350–390 | 2.669 | 7,837 | 84 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 4.658 | 215 | 212–217 | 4.658 | 1,597 | 27 | n/a | yes |  |
| NeuralEngine (Doc) | 2.296 | 436 | 246–510 | 2.296 | 3,349 | 89 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (208,817 chars/s) |
| NeuralEngine (extractor) | 2.043 | 489 | 262–654 | 2.043 | 4,749 | 94 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (234,040 chars/s) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.836 | 545 | 284–661 | 1.836 | 6,273 | 94 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=7; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (272,992 chars/s) |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 26.587 | 188 | 181–188 | 5.317 | 1,871 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 10.001 | 500 | 473–508 | 2.000 | 9,229 | 93 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 24.883 | 201 | 194–221 | 4.977 | 1,977 | 27 | n/a | yes |  |
| NeuralEngine (Doc) | 13.502 | 370 | 362–450 | 2.700 | 4,776 | 62 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (191,574 chars/s) |
| NeuralEngine (extractor) | 12.134 | 412 | 403–502 | 2.427 | 4,588 | 64 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (221,857 chars/s) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 9.655 | 518 | 460–672 | 1.931 | 4,644 | 72 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=108; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (256,384 chars/s) |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 15.489 | 194 | 173–206 | 5.163 | 2,171 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 6.073 | 494 | 434–579 | 2.024 | 10,605 | 92 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 14.158 | 212 | 191–233 | 4.719 | 2,201 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 5.249 | 572 | 402–612 | 1.750 | 4,031 | 71 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (183,199 chars/s) |
| NeuralEngine (extractor) | 2.291 | 1,309 | 1,238–1,379 | 0.764 | 5,546 | 94 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (229,381 chars/s) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.849 | 1,622 | 1,496–1,668 | 0.616 | 5,512 | 94 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=46; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (271,768 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.100 | 29,891 | 21,574–33,395 | 0.033 | 3,621 | 28 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |

## Model `it_core_news_lg` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 1.568 | it_core_news_lg |
| spaCy n_process=4: process start-up on every call | 0.051 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.008 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.002 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 2.442 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 2.988 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.053 | 569 | - | 1.757 | 0 | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.058 | 521 | - | 1.919 | 0 | 0 | yes | - | median of 15 different batches; +9.2% vs native |
| NeuralEngine (extractor) | 0.055 | 544 | - | 1.839 | 0 | 0 | yes | - | median of 15 different batches; +4.7% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.050 | 594 | 481–616 | 1.683 | 914 | 27 | n/a | ref. |  |
| spaCy n_process=4 | 0.112 | 268 | 264–291 | 3.730 | 4,444 | 37 | n/a | yes |  |
| NeuralEngine (Doc) | 0.057 | 524 | 379–549 | 1.908 | 914 | 25 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.053 | 570 | 388–577 | 1.753 | 914 | 23 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 5.400 | 185 | 182–202 | 5.400 | 1,413 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 2.396 | 417 | 361–428 | 2.396 | 7,039 | 84 | n/a | yes |  |
| NeuralEngine (Doc) | 2.172 | 460 | 221–593 | 2.172 | 5,394 | 92 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (219,300 chars/s) |
| NeuralEngine (extractor) | 1.925 | 519 | 212–659 | 1.925 | 9,063 | 89 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (238,337 chars/s) |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 26.278 | 190 | 188–191 | 5.256 | 2,284 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 9.224 | 542 | 532–592 | 1.845 | 11,737 | 94 | n/a | yes |  |
| NeuralEngine (Doc) | 9.406 | 532 | 452–548 | 1.881 | 7,470 | 77 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (230,183 chars/s) |
| NeuralEngine (extractor) | 8.995 | 556 | 531–571 | 1.799 | 7,357 | 79 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (242,464 chars/s) |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 14.922 | 201 | 188–213 | 4.974 | 2,527 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 5.041 | 595 | 466–601 | 1.680 | 12,616 | 93 | n/a | yes |  |
| NeuralEngine (Doc) | 2.664 | 1,126 | 1,071–1,235 | 0.888 | 6,719 | 89 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (227,123 chars/s) |
| NeuralEngine (extractor) | 2.175 | 1,379 | 1,278–1,408 | 0.725 | 6,726 | 95 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (251,802 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.108 | 27,800 | 23,482–28,675 | 0.036 | 6,240 | 28 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |
