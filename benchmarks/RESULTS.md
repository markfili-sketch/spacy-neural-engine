# spaCy Neural Engine v1.1.0 – benchmark

- spaCy 3.8.21, Python 3.13.18
- Hardware: 4 physical / 4 logical cores, 15.7 GB RAM
- NeuralEngine mode=`balanced` (autotune on); baseline multiprocessing n_process=4
- Each scenario runs 3 times on different reproducible synthetic datasets of the same shape (fixed seeds); tables show the median and the min–max throughput
- The engines keep their pool and SQLite history across repetitions and scenarios, as in real use: autotune explores worker counts in the first large runs
- CPU % = average system-wide utilization (100% = all cores) during the measurement
- Identical output = same tokens, POS, tags, lemmas, dependencies, morphology, entities, sentences and `doc.tensor` (atol 1e-5), or the same extractor result, as native spaCy

## Model `it_core_news_sm` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 0.246 | it_core_news_sm |
| spaCy n_process=4: process start-up on every call | 0.034 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.004 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.002 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 0.888 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 0.946 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.037 | 821 | - | 1.219 | 0 | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.040 | 751 | - | 1.331 | 0 | 0 | yes | - | median of 15 different batches; +9.2% vs native |
| NeuralEngine (extractor) | 0.040 | 754 | - | 1.326 | 0 | 0 | yes | - | median of 15 different batches; +8.8% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.041 | 736 | 722–737 | 1.358 | 173 | 24 | n/a | ref. |  |
| spaCy n_process=4 | 0.082 | 364 | 223–367 | 2.750 | 735 | 33 | n/a | yes |  |
| NeuralEngine (Doc) | 0.051 | 593 | 545–652 | 1.685 | 173 | 29 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.048 | 628 | 593–690 | 1.592 | 173 | 26 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 3.707 | 270 | 244–273 | 3.707 | 653 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 1.706 | 586 | 557–603 | 1.706 | 3,260 | 81 | n/a | yes |  |
| NeuralEngine (Doc) | 1.643 | 609 | 405–775 | 1.643 | 1,677 | 87 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (286,515 chars/s) |
| NeuralEngine (extractor) | 1.406 | 711 | 458–897 | 1.406 | 2,333 | 93 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (328,610 chars/s) |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 19.505 | 256 | 253–261 | 3.901 | 1,473 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 6.746 | 741 | 685–778 | 1.349 | 7,907 | 92 | n/a | yes |  |
| NeuralEngine (Doc) | 6.327 | 790 | 743–880 | 1.265 | 3,658 | 91 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (323,345 chars/s) |
| NeuralEngine (extractor) | 5.800 | 862 | 860–1,011 | 1.160 | 3,453 | 88 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (372,434 chars/s) |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 10.410 | 288 | 236–298 | 3.470 | 1,759 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 3.980 | 754 | 667–832 | 1.327 | 8,757 | 92 | n/a | yes |  |
| NeuralEngine (Doc) | 1.803 | 1,664 | 1,550–1,664 | 0.601 | 3,001 | 88 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (327,592 chars/s) |
| NeuralEngine (extractor) | 1.506 | 1,992 | 1,718–2,096 | 0.502 | 2,982 | 94 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (377,645 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.068 | 43,901 | 40,293–47,286 | 0.023 | 2,541 | 25 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |

## Model `it_core_news_md` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 0.625 | it_core_news_md |
| spaCy n_process=4: process start-up on every call | 0.054 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.020 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.002 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 1.422 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 1.356 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.041 | 739 | - | 1.353 | 0 | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.044 | 683 | - | 1.464 | 0 | 0 | yes | - | median of 15 different batches; +8.2% vs native |
| NeuralEngine (extractor) | 0.043 | 696 | - | 1.437 | 0 | 0 | yes | - | median of 15 different batches; +6.2% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.043 | 697 | 567–729 | 1.434 | 1,638 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 0.110 | 273 | 253–290 | 3.666 | 8,003 | 40 | n/a | yes |  |
| NeuralEngine (Doc) | 0.049 | 613 | 600–642 | 1.630 | 1,638 | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.046 | 659 | 567–667 | 1.518 | 1,638 | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 4.321 | 231 | 226–255 | 4.321 | 1,638 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 1.938 | 516 | 514–620 | 1.938 | 8,045 | 83 | n/a | yes |  |
| NeuralEngine (Doc) | 1.703 | 587 | 319–713 | 1.703 | 3,392 | 90 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (263,611 chars/s) |
| NeuralEngine (extractor) | 1.518 | 659 | 373–871 | 1.518 | 4,817 | 96 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (337,747 chars/s) |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 20.790 | 240 | 219–246 | 4.158 | 1,773 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 7.304 | 685 | 648–715 | 1.461 | 8,910 | 94 | n/a | yes |  |
| NeuralEngine (Doc) | 6.876 | 727 | 708–760 | 1.375 | 4,738 | 91 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (291,247 chars/s) |
| NeuralEngine (extractor) | 6.216 | 804 | 777–811 | 1.243 | 4,391 | 93 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (341,503 chars/s) |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 13.099 | 229 | 227–250 | 4.366 | 2,029 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 4.542 | 660 | 632–711 | 1.514 | 10,026 | 90 | n/a | yes |  |
| NeuralEngine (Doc) | 2.040 | 1,470 | 1,375–1,581 | 0.680 | 4,061 | 88 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (296,471 chars/s) |
| NeuralEngine (extractor) | 1.812 | 1,656 | 1,524–1,751 | 0.604 | 4,066 | 95 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (338,144 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.071 | 42,500 | 38,793–46,946 | 0.024 | 3,709 | 26 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |

## Model `it_core_news_lg` 3.8.0

Pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 1.088 | it_core_news_lg |
| spaCy n_process=4: process start-up on every call | 0.091 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.005 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.002 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 1.580 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 1.545 | 3 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.042 | 723 | - | 1.384 | 0 | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.045 | 664 | - | 1.505 | 0 | 0 | yes | - | median of 15 different batches; +8.7% vs native |
| NeuralEngine (extractor) | 0.043 | 691 | - | 1.448 | 0 | 0 | yes | - | median of 15 different batches; +4.6% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.048 | 625 | 623–710 | 1.599 | 2,317 | 25 | n/a | ref. |  |
| spaCy n_process=4 | 0.118 | 255 | 251–269 | 3.921 | 4,594 | 47 | n/a | yes |  |
| NeuralEngine (Doc) | 0.060 | 499 | 431–536 | 2.005 | 2,317 | 25 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.079 | 378 | 371–461 | 2.648 | 2,317 | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 4.139 | 242 | 221–262 | 4.139 | 2,315 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 1.969 | 508 | 475–551 | 1.969 | 10,694 | 81 | n/a | yes |  |
| NeuralEngine (Doc) | 1.873 | 534 | 296–717 | 1.873 | 6,129 | 88 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (270,182 chars/s) |
| NeuralEngine (extractor) | 1.446 | 691 | 320–792 | 1.446 | 9,801 | 92 | no | yes | pool warm, workers=4, batch=31, unique=998, cache hits=8; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (297,185 chars/s) |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 19.392 | 258 | 255–260 | 3.878 | 2,407 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 7.065 | 708 | 699–711 | 1.413 | 11,833 | 92 | n/a | yes |  |
| NeuralEngine (Doc) | 6.723 | 744 | 714–785 | 1.345 | 7,501 | 92 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=105; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (303,154 chars/s) |
| NeuralEngine (extractor) | 5.962 | 839 | 828–845 | 1.192 | 7,156 | 94 | no | yes | pool warm, workers=4, batch=92, unique=4979, cache hits=111; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (332,806 chars/s) |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 12.371 | 243 | 229–243 | 4.124 | 2,616 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 4.508 | 665 | 620–671 | 1.503 | 12,750 | 89 | n/a | yes |  |
| NeuralEngine (Doc) | 2.177 | 1,378 | 1,238–1,413 | 0.726 | 6,763 | 89 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (293,950 chars/s) |
| NeuralEngine (extractor) | 1.751 | 1,713 | 1,587–1,723 | 0.584 | 6,730 | 96 | no | yes | pool warm, workers=4, batch=46, unique=1495, cache hits=45; cold-start heuristic: large workload; autotune: n_workers=4 is fastest (338,782 chars/s) |
| NeuralEngine (Doc), 2nd pass same input | 0.066 | 45,557 | 34,685–48,463 | 0.022 | 6,276 | 25 | yes | yes | pool warm, workers=0, batch=0, unique=1495, cache hits=1495; all results served by cache |
