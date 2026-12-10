# spaCy Neural Engine

Strato di ottimizzazione sopra `nlp.pipe()` di spaCy: worker persistenti (`spawn`), batching
adattivo, configurazione dei worker in base a CPU e RAM, deduplicazione, Smart Cache LRU
limitata in MB, bypass intelligente su spaCy nativo per i carichi piccoli e profili di
prestazione persistenti su SQLite. Solo CPU, singola macchina.

Obiettivo di progetto: **mai compromettere la correttezza** (gli output sono verificati identici a
spaCy nativo nei test e nei benchmark) e non pagare l'overhead del pool quando non conviene.

## Installazione

```bash
git clone https://github.com/markfili-sketch/spacy-neural-engine && cd spacy-neural-engine
python -m pip install -e ".[test]"
python -m spacy download it_core_news_sm   # opzionale: test sul modello reale e benchmark realistici
```

Requisiti: Python ≥ 3.10, `spacy>=3.5,<4`, `psutil`. `pytest` solo per i test.

## Uso

```python
import spacy
from neural_engine import NeuralEngine

def entita(doc):                       # top-level => picklable => gira dentro i worker
    return [(e.text, e.label_) for e in doc.ents]

nlp = spacy.load("it_core_news_sm")

if __name__ == "__main__":             # obbligatorio con il metodo "spawn"
    with NeuralEngine(nlp, mode="balanced") as engine:
        docs = engine.process(testi)   # List[Doc], stesso ordine di `testi`
        print(engine.last_metrics)     # bypass, workers, batch, throughput, latenza, picco RAM, fallback

    with NeuralEngine(nlp, extractor=entita) as engine:
        ents = engine.process(testi)   # List[risultato dell'extractor]
```

| Parametro | Default | Significato |
|---|---|---|
| `mode` | `"balanced"` | `conservative` (50% core fisici, 40% RAM libera), `balanced` (75%, 65%), `performance` (core−1, 80%) |
| `extractor` | `None` | `Callable[[Doc], Any]`; se `None` si ottengono `Doc` spaCy |
| `smart_cache` | `True` | cache LRU in memoria tra chiamate |
| `auto_profile` | `True` | lettura/scrittura dello storico SQLite |
| `db_path` | `~/.cache/spacy_neural_engine/profiles.db` | file SQLite |
| `n_workers` (keyword) | `None` | override del numero di worker (sempre limitato dal budget RAM) |
| `cache_max_mb` (keyword) | budget del mode | limite della cache in MB |
| `bypass_policy` (keyword) | `"auto"` | `always` (solo nativo) / `never` (solo pool) |

`engine.warmup()` avvia il pool in anticipo e restituisce i secondi impiegati;
`engine.init_overhead_sec` è il costo del costruttore.

Esempi completi: [`examples/basic_usage.py`](examples/basic_usage.py),
[`examples/extractor_usage.py`](examples/extractor_usage.py).

## Architettura

| Modulo | Componente | Responsabilità |
|---|---|---|
| `profiler.py` | ResourceProfiler | core fisici/logici, RAM totale/libera, architettura, `hw_fingerprint`, `pipeline_signature` (spaCy, engine, nome/versione modello, pipe attive) |
| `scheduler.py` | IntelligentScheduler | livello 1: worker entro budget CPU/RAM del mode e RAM stimata per worker, eventualmente dallo storico; livello 2: batch da caratteri target / lunghezza media, ≥8 task per worker, ridotto se la RAM in volo non sta nella RAM libera |
| `worker_pool.py` | PersistentWorkerPool | `multiprocessing.Pool` `spawn`; ogni worker fa `spacy.load` una volta (nome pacchetto o path, mai `nlp` pickled); output `DocBin` o risultato dell'extractor; rilevamento crash, chiusura senza zombie |
| `memory_manager.py` | MemoryManager | monitora la RAM libera e dimezza/svuota la cache sotto pressione |
| `smart_cache.py` | SmartCache | LRU con limite in byte, chiave `(text_hash, pipeline_signature, extractor_id)` |
| `intelligence.py` | PerformanceIntelligence | tabella `runs` (hardware, versioni, modello, pipeline, mode, bypass, worker, batch, n. doc, lunghezza media, durata, throughput, picco RAM); `get_best_config`, `should_bypass` |
| `bypass_manager.py` | BypassManager | nativo vs pool: politica esplicita → storico (latenza stimata su run simili) → euristica cold-start (`<50` doc o `<25 000` caratteri, se il pool non è caldo) |
| `input_manager.py` | — | validazione, dedup blake2b con mappa inversa, ordinamento per lunghezza, chunking |
| `adapter.py` | SpacyAdapter | `nlp.pipe()` nativo, ricostruzione `Doc` da `DocBin` con `nlp.vocab`, sorgente del modello per i worker (pacchetto installato se identico, altrimenti `nlp.to_disk` in una cartella temporanea), codec della cache |
| `engine.py` | NeuralEngine | API pubblica, orchestrazione, context manager, `close()` idempotente + `weakref.finalize` |

Lo storico non richiede benchmark all'avvio: ogni `process()` aggiunge una sola INSERT con le
metriche reali, e le esecuzioni successive le usano per dimensionare il pool e decidere il bypass.

### Gestione degli errori

| Evento | Comportamento |
|---|---|
| Worker muore durante un task (segfault, OOM kill, `os._exit`) | `WorkerCrashedError` interno, pool terminato, i documenti non completati vengono rielaborati con spaCy nativo: nessun documento perso, `last_metrics.fallback_reason` valorizzato, warning nel log |
| Worker muore mentre è inattivo | il pool viene riavviato prima di inviare nuovi task (un worker ucciso mentre attende può lasciare bloccato il lock della coda, che bloccherebbe anche `Pool.terminate()`) |
| Errore di inizializzazione dei worker (modello non caricabile) | fallback nativo; dopo 2 errori il pool viene disabilitato per quell'engine |
| Eccezione nell'extractor | `ExtractorError` propagata all'utente con il testo incriminato; il pool resta attivo |
| Extractor non picklable (es. `lambda`) | `ExtractorNotPicklableWarning` ed esecuzione nel processo principale |

## Test

```bash
pytest     # 59 test, ~25 s
```

Coprono ogni modulo: profiler e fingerprint, schema e query SQLite, budget di tutti i mode,
batching, LRU e limiti di memoria (anche durante `process()`), pressione RAM, dedup e ordine,
indipendenza dei `Doc` duplicati e della cache, decisioni di bypass (euristica, storico,
politiche), crash dei worker (durante un task, da inattivo, in inizializzazione), errori
dell'extractor, assenza di processi zombie, e output identici a spaCy nativo (tutte le annotazioni
di `it_core_news_sm` se installato). La CI (`.github/workflows/tests.yml`) esegue la suite su
Python 3.10–3.13 (Linux) e 3.12 (macOS, Windows), più un job con il modello reale e un benchmark ridotto.

## Benchmark

```bash
python benchmarks/run_benchmarks.py --output benchmarks/RESULTS.md
```

Confronta spaCy nativo, `nlp.pipe(n_process=4)` e NeuralEngine (Doc, extractor e
`n_workers=4`) su dataset sintetici riproducibili (small 30, medium 1 000, large 5 000,
duplicated 3 000 al 50%). Misura tempo, throughput, latenza media per documento, picco RAM
(processo + figli), CPU % di sistema, overhead di inizializzazione e verifica che l'output sia
identico a spaCy nativo. Risultati misurati: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

## Limiti noti

- **Mode e numero di core.** `balanced` e `performance` lasciano almeno un core al processo
  principale: su 4 core usano 3 worker e, senza duplicati, sono più lenti di `n_process=4`
  (large: 459 contro 570 doc/s nella misura di riferimento). Con `n_workers=4` l'engine supera
  `n_process=4` (599 doc/s). Il vantaggio netto c'è con input ripetuti/duplicati e chiamate
  ripetute, grazie a dedup, cache e pool persistente.
- **Overhead sui lotti piccoli.** In bypass l'engine aggiunge hashing, dedup e copia in cache:
  circa +5% rispetto a `nlp.pipe()` nativo sulla mediana di 15 lotti da 30 documenti.
- **Avvio del pool.** Circa 1 s una tantum per engine (spawn + `spacy.load` in ogni worker); il
  bypass lo evita per i carichi piccoli finché il pool è freddo. Con `spawn` lo script principale
  deve usare `if __name__ == "__main__":`.
- **`doc.tensor` non viene trasferito.** `DocBin` non serializza il tensore: i `Doc` prodotti dal
  pool hanno `doc.tensor` vuoto, quindi `similarity()`/`.vector` di modelli senza vettori statici
  (es. `*_sm`) differiscono da spaCy nativo. Tutte le annotazioni (token, POS, tag, lemmi,
  morfologia, dipendenze, entità, frasi, `user_data`) sono identiche.
- **Cache.** I `Doc` in cache sono copie (`Doc.copy()`): costa memoria e un po' di tempo nel
  processo principale; per carichi one-shot senza ripetizioni conviene `smart_cache=False`. La
  dimensione dei `Doc` in cache è stimata, non misurata esattamente. I risultati dell'extractor per
  testi duplicati sono lo stesso oggetto, non copie.
- **Storico.** Il confronto nativo/pool usa il throughput medio di run simili e non modella il
  costo di avvio del pool; finché per una dimensione esiste un solo percorso nello storico si usa
  l'euristica cold-start.
- **Internals di `multiprocessing`.** Il rilevamento dei crash e lo sblocco del lock della coda
  usano attributi interni di `multiprocessing.Pool` (`_pool`, `_inqueue._rlock`) di CPython.
- **Verifica di piattaforma.** In locale la suite è stata eseguita solo su Linux con Python 3.13;
  la matrice CI (3.10–3.13, macOS, Windows) è configurata ma non ancora eseguita.
- **Scope.** Nessun supporto GPU, nessun calcolo distribuito, nessuno scheduling basato su ML.
