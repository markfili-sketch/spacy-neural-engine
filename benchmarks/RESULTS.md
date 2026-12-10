# spaCy Neural Engine v1.0 – benchmark

- Modello: `it_core_news_sm` 3.8.0 (pipeline: tok2vec, morphologizer, tagger, parser, lemmatizer, attribute_ruler, ner)
- spaCy 3.8.21, Python 3.13.18
- Hardware: 4 core fisici / 4 logici, 15.7 GB RAM
- NeuralEngine mode=`balanced`; baseline multiprocessing n_process=4
- Dataset sintetici riproducibili (seed fissi); una misura per riga, nessuna media su ripetizioni
- CPU % = utilizzo medio di sistema (100% = tutti i core) durante la misura
- Output identico = stessi token, POS, tag, lemmi, dipendenze, morfologia, entità e frasi (o stesso risultato dell'extractor) rispetto a spaCy nativo

### Overhead di inizializzazione

| Componente | Tempo (s) | Note |
|---|---:|---|
| spacy.load del modello (comune a tutti) | 0.344 | it_core_news_sm |
| spaCy n_process=4: avvio processi a ogni chiamata | 0.041 | 8 frasi brevi; costo pagato a ogni nlp.pipe(n_process=...) |
| NeuralEngine (Doc): costruttore | 0.008 | profilazione hardware, SQLite, piano, sorgente modello |
| NeuralEngine (extractor): costruttore | 0.003 | profilazione hardware, SQLite, piano, sorgente modello |
| NeuralEngine (Doc, n_workers=4): costruttore | 0.002 | profilazione hardware, SQLite, piano, sorgente modello |
| NeuralEngine (Doc): avvio pool persistente (una tantum) | 1.060 | 3 worker spawn + spacy.load |
| NeuralEngine (extractor): avvio pool persistente (una tantum) | 1.087 | 3 worker spawn + spacy.load |
| NeuralEngine (Doc, n_workers=4): avvio pool persistente (una tantum) | 1.102 | 4 worker spawn + spacy.load |

### Scenario: small, overhead del bypass (mediana, RAM/CPU non misurate)

| Runner | Tempo totale (s) | Throughput (doc/s) | Latenza media (ms/doc) | Picco RAM (MB) | CPU % | Bypass | Output identico | Note |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| spaCy nativo | 0.054 | 555 | 1.802 | 0 | 0 | n/a | - | mediana di 15 lotti diversi; +0.0% vs nativo |
| NeuralEngine (Doc) | 0.057 | 523 | 1.913 | 0 | 0 | sì | - | mediana di 15 lotti diversi; +6.2% vs nativo |
| NeuralEngine (extractor) | 0.057 | 530 | 1.888 | 0 | 0 | sì | - | mediana di 15 lotti diversi; +4.7% vs nativo |
| NeuralEngine (Doc, n_workers=4) | 0.061 | 495 | 2.021 | 0 | 0 | sì | - | mediana di 15 lotti diversi; +12.1% vs nativo |

### Scenario: small (30 documenti)

| Runner | Tempo totale (s) | Throughput (doc/s) | Latenza media (ms/doc) | Picco RAM (MB) | CPU % | Bypass | Output identico | Note |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| spaCy nativo | 0.048 | 620 | 1.612 | 180 | 29 | n/a | rif. |  |
| spaCy n_process=4 | 0.121 | 248 | 4.030 | 771 | 29 | n/a | sì |  |
| NeuralEngine (Doc) | 0.064 | 470 | 2.129 | 180 | 23 | sì | sì | pool freddo, workers=0, batch=0, unici=30, cache hit=0; cold-start heuristic: small workload |
| NeuralEngine (extractor) | 0.058 | 520 | 1.923 | 180 | 28 | sì | sì | pool freddo, workers=0, batch=0, unici=30, cache hit=0; cold-start heuristic: small workload |
| NeuralEngine (Doc, n_workers=4) | 0.064 | 469 | 2.131 | 180 | 24 | sì | sì | pool freddo, workers=0, batch=0, unici=30, cache hit=0; cold-start heuristic: small workload |

### Scenario: medium (1000 documenti)

| Runner | Tempo totale (s) | Throughput (doc/s) | Latenza media (ms/doc) | Picco RAM (MB) | CPU % | Bypass | Output identico | Note |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| spaCy nativo | 5.184 | 193 | 5.184 | 544 | 27 | n/a | rif. |  |
| spaCy n_process=4 | 2.247 | 445 | 2.247 | 2,715 | 86 | n/a | sì |  |
| NeuralEngine (Doc) | 2.277 | 439 | 2.277 | 1,502 | 76 | no | sì | pool caldo, workers=3, batch=42, unici=999, cache hit=5; cold-start heuristic: large workload |
| NeuralEngine (extractor) | 1.983 | 504 | 1.983 | 1,499 | 76 | no | sì | pool caldo, workers=3, batch=42, unici=999, cache hit=5; cold-start heuristic: large workload |
| NeuralEngine (Doc, n_workers=4) | 1.796 | 557 | 1.796 | 1,678 | 95 | no | sì | pool caldo, workers=4, batch=32, unici=999, cache hit=2; cold-start heuristic: large workload |

### Scenario: large (5000 documenti)

| Runner | Tempo totale (s) | Throughput (doc/s) | Latenza media (ms/doc) | Picco RAM (MB) | CPU % | Bypass | Output identico | Note |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| spaCy nativo | 26.145 | 191 | 5.229 | 850 | 26 | n/a | rif. |  |
| spaCy n_process=4 | 8.771 | 570 | 1.754 | 4,388 | 95 | n/a | sì |  |
| NeuralEngine (Doc) | 10.890 | 459 | 2.178 | 2,614 | 78 | no | sì | pool caldo, workers=3, batch=93, unici=4979, cache hit=30; cold-start heuristic: large workload |
| NeuralEngine (extractor) | 9.938 | 503 | 1.988 | 2,727 | 76 | no | sì | pool caldo, workers=3, batch=93, unici=4979, cache hit=24; cold-start heuristic: large workload |
| NeuralEngine (Doc, n_workers=4) | 8.350 | 599 | 1.670 | 3,075 | 96 | no | sì | pool caldo, workers=4, batch=93, unici=4979, cache hit=23; cold-start heuristic: large workload |

### Scenario: duplicated (3000 documenti)

| Runner | Tempo totale (s) | Throughput (doc/s) | Latenza media (ms/doc) | Picco RAM (MB) | CPU % | Bypass | Output identico | Note |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| spaCy nativo | 17.297 | 173 | 5.766 | 1,179 | 26 | n/a | rif. |  |
| spaCy n_process=4 | 6.148 | 488 | 2.049 | 5,460 | 86 | n/a | sì |  |
| NeuralEngine (Doc) | 3.197 | 938 | 1.066 | 2,338 | 77 | no | sì | pool caldo, workers=3, batch=62, unici=1500, cache hit=18; cold-start heuristic: large workload |
| NeuralEngine (extractor) | 2.966 | 1,011 | 0.989 | 2,204 | 75 | no | sì | pool caldo, workers=3, batch=62, unici=1500, cache hit=17; cold-start heuristic: large workload |
| NeuralEngine (Doc, n_workers=4) | 2.616 | 1,147 | 0.872 | 2,426 | 95 | no | sì | pool caldo, workers=4, batch=47, unici=1500, cache hit=18; cold-start heuristic: large workload |
| NeuralEngine (Doc), 2ª passata stesso input | 0.052 | 57,764 | 0.017 | 1,585 | 25 | sì | sì | pool caldo, workers=0, batch=0, unici=1500, cache hit=1500; all results served by cache |
