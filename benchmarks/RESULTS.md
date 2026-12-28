# spaCy Neural Engine v2.2.0 – benchmark

- spaCy 3.8.21, Python 3.13.18
- Hardware: 4 physical / 4 logical cores, 15.7 GB RAM
- NeuralEngine mode=`balanced` (autotune on); baseline multiprocessing n_process=4
- Each scenario runs 3 times on different reproducible synthetic datasets of the same shape (fixed seeds); tables show the median and the min–max throughput
- The engines keep their pool and SQLite history across repetitions and scenarios, as in real use: autotune explores worker counts in the first large runs
- Peak memory = this process and its children: RSS counts a page shared by several processes once per process, PSS divides it among them, so PSS is the memory really used (not sampled in calls under about one second)
- CPU % = average system-wide utilization (100% = all cores) during the measurement
- Identical output = same tokens, POS, tags, lemmas, dependencies, morphology, entities, sentences and `doc.tensor` (atol 1e-5), or the same extractor result, as native spaCy
- The projection runners (`--projection ner,lemmatizer`) were run for `it_core_news_sm` and `it_core_news_md`. `it_core_news_lg` was run in a separate invocation without them, to fit in the RAM
- The texts are synthetic and `n_process=4` uses spaCy's default batch size; see [`external/RESULTS.md`](external/RESULTS.md) for public data and a tuned batch size

## Model `it_core_news_sm` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 0.243 | it_core_news_sm |
| spaCy n_process=4: process start-up on every call | 0.032 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.103 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.086 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor, projection=ner+lemmatizer): constructor | 0.082 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 0.975 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 0.901 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor, projection=ner+lemmatizer): persistent pool start-up (one-off) | 0.813 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.035 | 865 | - | 1.157 | 0 | - | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.038 | 785 | - | 1.274 | 0 | - | 0 | yes | - | median of 15 different batches; +10.1% vs native |
| NeuralEngine (extractor) | 0.037 | 809 | - | 1.236 | 0 | - | 0 | yes | - | median of 15 different batches; +6.9% vs native |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.033 | 917 | - | 1.091 | 0 | - | 0 | yes | - | median of 15 different batches; -5.7% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.036 | 840 | 811–867 | 1.191 | 181 | - | 25 | n/a | ref. |  |
| spaCy n_process=4 | 0.079 | 378 | 378–416 | 2.642 | 776 | - | 29 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 0.036 | 836 | 772–945 | 1.196 | 181 | - | 24 | n/a | yes |  |
| NeuralEngine (Doc) | 0.041 | 728 | 684–761 | 1.373 | 181 | - | 25 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.044 | 689 | 660–769 | 1.451 | 181 | - | 25 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.035 | 850 | 809–903 | 1.176 | 181 | - | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 4.036 | 248 | 233–267 | 4.036 | 671 | 628 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 1.667 | 600 | 587–635 | 1.667 | 3,315 | 2,097 | 83 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 3.391 | 295 | 286–301 | 3.391 | 734 | 691 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 1.581 | 633 | 620–649 | 1.581 | 1,516 | 1,368 | 75 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: exploring n_workers=3 |
| NeuralEngine (extractor) | 1.486 | 673 | 627–722 | 1.486 | 1,498 | 1,350 | 75 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: exploring n_workers=3 |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.313 | 762 | 723–797 | 1.313 | 1,499 | 1,351 | 74 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=7; cold-start heuristic: large workload; autotune: exploring n_workers=3 |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 20.061 | 249 | 248–255 | 4.012 | 1,629 | 1,536 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 6.767 | 739 | 697–756 | 1.353 | 8,507 | 3,810 | 91 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 16.813 | 297 | 287–303 | 3.363 | 1,822 | 1,734 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 6.035 | 829 | 712–847 | 1.207 | 3,276 | 3,089 | 94 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: exploring n_workers=4 |
| NeuralEngine (extractor) | 5.352 | 934 | 773–950 | 1.070 | 3,245 | 3,058 | 98 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: exploring n_workers=4 |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 4.549 | 1,099 | 884–1,120 | 0.910 | 3,243 | 3,034 | 97 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=108; cold-start heuristic: large workload; autotune: exploring n_workers=4 |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 11.093 | 270 | 257–278 | 3.698 | 1,902 | 1,810 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 4.123 | 728 | 667–761 | 1.374 | 9,456 | 3,962 | 89 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 10.143 | 296 | 292–333 | 3.381 | 2,002 | 1,949 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 1.894 | 1,584 | 1,523–1,674 | 0.631 | 3,007 | 2,819 | 92 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (349,271 chars/s) |
| NeuralEngine (extractor) | 1.621 | 1,851 | 1,677–1,854 | 0.540 | 2,994 | 2,796 | 96 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (381,626 chars/s) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.345 | 2,231 | 2,028–2,256 | 0.448 | 2,990 | 2,802 | 96 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=46; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (451,471 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.095 | 31,559 | 31,341–33,754 | 0.032 | 2,806 | - | 26 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |

## Model `it_core_news_md` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 0.699 | it_core_news_md |
| spaCy n_process=4: process start-up on every call | 0.057 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.118 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.098 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor, projection=ner+lemmatizer): constructor | 0.098 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 1.549 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 1.528 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor, projection=ner+lemmatizer): persistent pool start-up (one-off) | 1.455 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.049 | 609 | - | 1.642 | 0 | - | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.053 | 567 | - | 1.763 | 0 | - | 0 | yes | - | median of 15 different batches; +7.4% vs native |
| NeuralEngine (extractor) | 0.052 | 578 | - | 1.731 | 0 | - | 0 | yes | - | median of 15 different batches; +5.4% vs native |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.046 | 647 | - | 1.545 | 0 | - | 0 | yes | - | median of 15 different batches; -5.9% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.050 | 606 | 434–705 | 1.651 | 1,542 | - | 25 | n/a | ref. |  |
| spaCy n_process=4 | 0.116 | 258 | 227–283 | 3.869 | 7,516 | - | 39 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 0.044 | 681 | 539–753 | 1.467 | 1,542 | - | 28 | n/a | yes |  |
| NeuralEngine (Doc) | 0.048 | 622 | 599–654 | 1.607 | 1,542 | - | 26 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.051 | 592 | 542–666 | 1.689 | 1,542 | - | 28 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 0.043 | 699 | 635–746 | 1.431 | 1,542 | - | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 4.279 | 234 | 224–235 | 4.279 | 1,541 | 1,498 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 1.931 | 518 | 457–557 | 1.931 | 6,554 | 3,215 | 80 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 3.936 | 254 | 252–265 | 3.936 | 1,340 | 1,297 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 1.786 | 560 | 552–562 | 1.786 | 2,695 | 2,547 | 75 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: exploring n_workers=3 |
| NeuralEngine (extractor) | 1.628 | 614 | 577–615 | 1.628 | 2,676 | 2,464 | 75 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: exploring n_workers=3 |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.402 | 713 | 697–736 | 1.402 | 2,678 | 2,521 | 74 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=7; cold-start heuristic: large workload; autotune: exploring n_workers=3 |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 21.226 | 236 | 230–239 | 4.245 | 1,869 | 1,825 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 7.235 | 691 | 641–693 | 1.447 | 9,418 | 4,134 | 92 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 18.708 | 267 | 247–277 | 3.742 | 2,011 | 1,935 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 7.318 | 683 | 595–758 | 1.464 | 4,299 | 4,112 | 94 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: exploring n_workers=4 |
| NeuralEngine (extractor) | 6.230 | 803 | 664–823 | 1.246 | 4,118 | 3,925 | 98 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: exploring n_workers=4 |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 5.294 | 945 | 765–977 | 1.059 | 4,151 | 3,921 | 97 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=108; cold-start heuristic: large workload; autotune: exploring n_workers=4 |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 12.767 | 235 | 221–235 | 4.256 | 2,158 | 2,114 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 4.789 | 626 | 573–671 | 1.596 | 10,677 | 4,571 | 90 | n/a | yes |  |
| native spaCy, extractor, projection=ner+lemmatizer | 11.219 | 267 | 253–273 | 3.740 | 2,248 | 2,161 | 26 | n/a | yes |  |
| NeuralEngine (Doc) | 2.240 | 1,340 | 1,290–1,491 | 0.747 | 4,059 | 3,871 | 91 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (282,648 chars/s) |
| NeuralEngine (extractor) | 1.894 | 1,584 | 1,560–1,774 | 0.631 | 4,056 | 3,774 | 95 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (344,212 chars/s) |
| NeuralEngine (extractor, projection=ner+lemmatizer) | 1.629 | 1,842 | 1,577–1,948 | 0.543 | 4,053 | 3,785 | 96 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=46; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (400,559 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.092 | 32,649 | 30,030–34,137 | 0.031 | 3,779 | - | 26 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |

## Model `it_core_news_lg` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 1.288 | it_core_news_lg |
| spaCy n_process=4: process start-up on every call | 0.065 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.430 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.341 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 2.031 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 1.923 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.045 | 668 | - | 1.498 | 0 | - | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.049 | 609 | - | 1.641 | 0 | - | 0 | yes | - | median of 15 different batches; +9.6% vs native |
| NeuralEngine (extractor) | 0.049 | 613 | - | 1.630 | 0 | - | 0 | yes | - | median of 15 different batches; +8.8% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.047 | 644 | 588–652 | 1.552 | 912 | - | 29 | n/a | ref. |  |
| spaCy n_process=4 | 0.101 | 297 | 257–302 | 3.366 | 4,435 | - | 35 | n/a | yes |  |
| NeuralEngine (Doc) | 0.052 | 579 | 550–689 | 1.726 | 912 | - | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.052 | 575 | 566–649 | 1.738 | 912 | - | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 4.193 | 238 | 227–243 | 4.193 | 1,428 | 1,387 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 1.850 | 541 | 475–554 | 1.850 | 7,095 | 3,005 | 78 | n/a | yes |  |
| NeuralEngine (Doc) | 1.634 | 612 | 596–614 | 1.634 | 4,433 | 4,289 | 75 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: exploring n_workers=3 |
| NeuralEngine (extractor) | 1.545 | 647 | 569–666 | 1.545 | 4,428 | 4,251 | 74 | no | yes | pool warm, workers=3, batch=42, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: exploring n_workers=3 |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 22.585 | 221 | 206–234 | 4.517 | 2,258 | 2,195 | 27 | n/a | ref. |  |
| spaCy n_process=4 | 8.309 | 602 | 592–641 | 1.662 | 11,595 | 4,363 | 91 | n/a | yes |  |
| NeuralEngine (Doc) | 7.577 | 660 | 536–690 | 1.515 | 6,878 | 6,698 | 94 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: exploring n_workers=4 |
| NeuralEngine (extractor) | 6.467 | 773 | 563–817 | 1.293 | 6,735 | 6,524 | 98 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: exploring n_workers=4 |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 12.791 | 235 | 226–244 | 4.264 | 2,533 | 2,486 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 5.153 | 582 | 536–611 | 1.718 | 12,642 | 4,860 | 86 | n/a | yes |  |
| NeuralEngine (Doc) | 2.184 | 1,374 | 1,181–1,392 | 0.728 | 6,607 | 6,428 | 92 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (277,647 chars/s) |
| NeuralEngine (extractor) | 2.230 | 1,346 | 1,342–1,509 | 0.743 | 6,600 | 6,312 | 95 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is the best choice (325,443 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.093 | 32,391 | 27,844–43,754 | 0.031 | 6,352 | - | 27 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |
