# spaCy Neural Engine v1.0 – benchmark

- Model: `it_core_news_sm` 3.8.0 (pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner)
- spaCy 3.8.21, Python 3.13.18
- Hardware: 4 physical / 4 logical cores, 15.7 GB RAM
- NeuralEngine mode=`balanced`; baseline multiprocessing n_process=4
- Reproducible synthetic datasets (fixed seeds); one measurement per row, no averaging over repetitions
- CPU % = average system-wide utilization (100% = all cores) during the measurement
- Identical output = same tokens, POS, tags, lemmas, dependencies, morphology, entities and sentences (or same extractor result) as native spaCy

### Initialization overhead

| Component | Time (s) | Notes |
|---|---:|---|
| spacy.load of the model (shared by all) | 0.344 | it_core_news_sm |
| spaCy n_process=4: process start-up on every call | 0.041 | 8 short sentences; paid on every nlp.pipe(n_process=...) |
| NeuralEngine (Doc): constructor | 0.008 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (extractor): constructor | 0.003 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc, n_workers=4): constructor | 0.002 | hardware profiling, SQLite, planning, model source |
| NeuralEngine (Doc): persistent pool start-up (one-off) | 1.060 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): persistent pool start-up (one-off) | 1.087 | 3 worker spawn + spacy.load |
| NeuralEngine (Doc, n_workers=4): persistent pool start-up (one-off) | 1.102 | 4 worker spawn + spacy.load |

### Scenario: small, bypass overhead (median, RAM/CPU not measured)

| Runner | Total time (s) | Throughput (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.054 | 555 | 1.802 | 0 | 0 | n/a | - | median of 15 different batches; +0.0% vs native |
| NeuralEngine (Doc) | 0.057 | 523 | 1.913 | 0 | 0 | yes | - | median of 15 different batches; +6.2% vs native |
| NeuralEngine (extractor) | 0.057 | 530 | 1.888 | 0 | 0 | yes | - | median of 15 different batches; +4.7% vs native |
| NeuralEngine (Doc, n_workers=4) | 0.061 | 495 | 2.021 | 0 | 0 | yes | - | median of 15 different batches; +12.1% vs native |

### Scenario: small (30 documents)

| Runner | Total time (s) | Throughput (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 0.048 | 620 | 1.612 | 180 | 29 | n/a | ref. |  |
| spaCy n_process=4 | 0.121 | 248 | 4.030 | 771 | 29 | n/a | yes |  |
| NeuralEngine (Doc) | 0.064 | 470 | 2.129 | 180 | 23 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.058 | 520 | 1.923 | 180 | 28 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |
| NeuralEngine (Doc, n_workers=4) | 0.064 | 469 | 2.131 | 180 | 24 | yes | yes | pool cold, workers=0, batch=0, unique=30, cache hits=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 5.184 | 193 | 5.184 | 544 | 27 | n/a | ref. |  |
| spaCy n_process=4 | 2.247 | 445 | 2.247 | 2,715 | 86 | n/a | yes |  |
| NeuralEngine (Doc) | 2.277 | 439 | 2.277 | 1,502 | 76 | no | yes | pool warm, workers=3, batch=42, unique=999, cache hits=5; cold-start heuristic: large workload |
| NeuralEngine (extractor) | 1.983 | 504 | 1.983 | 1,499 | 76 | no | yes | pool warm, workers=3, batch=42, unique=999, cache hits=5; cold-start heuristic: large workload |
| NeuralEngine (Doc, n_workers=4) | 1.796 | 557 | 1.796 | 1,678 | 95 | no | yes | pool warm, workers=4, batch=32, unique=999, cache hits=2; cold-start heuristic: large workload |

### Scenario: large (5000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 26.145 | 191 | 5.229 | 850 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 8.771 | 570 | 1.754 | 4,388 | 95 | n/a | yes |  |
| NeuralEngine (Doc) | 10.890 | 459 | 2.178 | 2,614 | 78 | no | yes | pool warm, workers=3, batch=93, unique=4979, cache hits=30; cold-start heuristic: large workload |
| NeuralEngine (extractor) | 9.938 | 503 | 1.988 | 2,727 | 76 | no | yes | pool warm, workers=3, batch=93, unique=4979, cache hits=24; cold-start heuristic: large workload |
| NeuralEngine (Doc, n_workers=4) | 8.350 | 599 | 1.670 | 3,075 | 96 | no | yes | pool warm, workers=4, batch=93, unique=4979, cache hits=23; cold-start heuristic: large workload |

### Scenario: duplicated (3000 documents)

| Runner | Total time (s) | Throughput (doc/s) | Avg latency (ms/doc) | Peak RAM (MB) | CPU % | Bypass | Identical output | Notes |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| native spaCy | 17.297 | 173 | 5.766 | 1,179 | 26 | n/a | ref. |  |
| spaCy n_process=4 | 6.148 | 488 | 2.049 | 5,460 | 86 | n/a | yes |  |
| NeuralEngine (Doc) | 3.197 | 938 | 1.066 | 2,338 | 77 | no | yes | pool warm, workers=3, batch=62, unique=1500, cache hits=18; cold-start heuristic: large workload |
| NeuralEngine (extractor) | 2.966 | 1,011 | 0.989 | 2,204 | 75 | no | yes | pool warm, workers=3, batch=62, unique=1500, cache hits=17; cold-start heuristic: large workload |
| NeuralEngine (Doc, n_workers=4) | 2.616 | 1,147 | 0.872 | 2,426 | 95 | no | yes | pool warm, workers=4, batch=47, unique=1500, cache hits=18; cold-start heuristic: large workload |
| NeuralEngine (Doc), 2nd pass same input | 0.052 | 57,764 | 0.017 | 1,585 | 25 | yes | yes | pool warm, workers=0, batch=0, unique=1500, cache hits=1500; all results served by cache |
