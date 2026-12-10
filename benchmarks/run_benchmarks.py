#!/usr/bin/env python
"""Comparative benchmark: native spaCy vs spaCy multiprocessing vs NeuralEngine.

Usage:
    python benchmarks/run_benchmarks.py [--model it_core_news_sm] [--mode balanced]
        [--n-process 4] [--scenarios small,medium,large,duplicated] [--output results.md]

The model falls back to ``en_core_web_sm`` and finally ``spacy.blank("it")`` if
the requested one is not installed.
"""

from __future__ import annotations

import argparse
import gc
import logging
import random
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import psutil
import spacy
from spacy.language import Language

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neural_engine import NeuralEngine  # noqa: E402

# --------------------------------------------------------------------- data
_NAMES = ["Mario Rossi", "Giulia Bianchi", "Luca Verdi", "Anna Ferrari", "Paolo Esposito",
          "Francesca Romano", "Marco Colombo", "Sara Ricci", "Giorgio Marino", "Elena Greco"]
_PLACES = ["Roma", "Milano", "Napoli", "Torino", "Palermo", "Bologna", "Firenze", "Venezia",
           "Genova", "Bari", "Verona", "Trieste"]
_ORGS = ["Comune", "Regione Lazio", "Banca d'Italia", "Ministero della Salute", "FIAT",
         "Università di Bologna", "Agenzia delle Entrate", "ENI", "Ferrovie dello Stato"]
_TOPICS = ["il bilancio", "la sanità pubblica", "i trasporti", "l'istruzione", "il turismo",
           "l'energia rinnovabile", "la ricerca scientifica", "il mercato del lavoro"]
_TEMPLATES = [
    "{name} ha incontrato i rappresentanti di {org} a {place} per discutere {topic}.",
    "Secondo {org}, {topic} a {place} è cresciuto del {num} per cento nell'ultimo anno.",
    "Il {day} {month} {name} presenterà a {place} un nuovo piano su {topic}.",
    "A {place} oltre {num} persone hanno partecipato all'incontro organizzato da {org}.",
    "{name}, intervistato a {place}, ha dichiarato che {topic} resta una priorità.",
    "La commissione di {org} ha approvato {num} emendamenti riguardanti {topic}.",
]
_MONTHS = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "settembre"]


def _sentence(rng: random.Random) -> str:
    return rng.choice(_TEMPLATES).format(
        name=rng.choice(_NAMES), org=rng.choice(_ORGS), place=rng.choice(_PLACES),
        topic=rng.choice(_TOPICS), num=rng.randint(2, 9_999), day=rng.randint(1, 28),
        month=rng.choice(_MONTHS),
    )


def make_doc(rng: random.Random, kind: str) -> str:
    """Builds one synthetic Italian news-like document."""
    n = {"short": rng.randint(1, 2), "medium": rng.randint(3, 6), "long": rng.randint(10, 20)}[kind]
    return " ".join(_sentence(rng) for _ in range(n))


def make_dataset(n: int, seed: int, mix: str = "mixed", dup_ratio: float = 0.0) -> List[str]:
    """Generates ``n`` documents; ``dup_ratio`` of them are duplicates of others."""
    rng = random.Random(seed)
    n_unique = max(1, int(round(n * (1.0 - dup_ratio))))
    kinds = ["short"] * n_unique if mix == "short" else rng.choices(["short", "medium", "long"], [0.5, 0.35, 0.15], k=n_unique)
    unique = [make_doc(rng, k) for k in kinds]
    docs = unique + [rng.choice(unique) for _ in range(n - n_unique)]
    rng.shuffle(docs)
    return docs


SCENARIOS: Dict[str, Callable[[int], List[str]]] = {
    "small": lambda seed: make_dataset(30, seed, mix="short"),
    "medium": lambda seed: make_dataset(1_000, seed),
    "large": lambda seed: make_dataset(5_000, seed),
    "duplicated": lambda seed: make_dataset(3_000, seed, dup_ratio=0.5),
}


# ------------------------------------------------------------------ extractor
def extract_entities_lemmas(doc: Any) -> Dict[str, Any]:
    """Top-level (picklable) extractor: entities and lemmas."""
    return {
        "ents": [(e.text, e.label_) for e in doc.ents],
        "lemmas": [t.lemma_ for t in doc if not t.is_punct],
    }


# ------------------------------------------------------------------ measuring
class PeakRamSampler:
    """Samples RSS of this process and all its children in a background thread."""

    def __init__(self, interval: float = 0.05, exclude: Optional[set] = None) -> None:
        self.interval = interval
        self.exclude = exclude or set()
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._me = psutil.Process()

    def _sample(self) -> float:
        total = 0
        procs = [self._me]
        try:
            procs += self._me.children(recursive=True)
        except psutil.Error:
            pass
        for p in procs:
            if p.pid in self.exclude:
                continue
            try:
                total += p.memory_info().rss
            except psutil.Error:
                continue
        return total / (1024 * 1024)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self._sample())
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakRamSampler":
        self.peak_mb = self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, self._sample())


@dataclass
class Row:
    scenario: str
    runner: str
    n_docs: int
    seconds: float
    throughput: float
    latency_ms: float
    peak_ram_mb: float
    cpu_pct: float
    bypass: str
    identical: str = "rif."
    notes: str = ""


def doc_signature(doc: Any) -> tuple:
    """Everything the pipeline annotates, used to check that outputs are identical."""
    return (
        tuple((t.text, t.whitespace_, t.pos_, t.tag_, t.lemma_, t.dep_, t.head.i, str(t.morph),
               t.ent_iob_, t.ent_type_) for t in doc),
        tuple(s.start for s in doc.sents) if doc.has_annotation("SENT_START") else (),
    )


def measure(scenario: str, runner: str, texts: List[str], fn: Callable[[], Any],
            exclude: Optional[set] = None) -> tuple[Row, List[Any]]:
    """Runs ``fn`` once and collects wall time, latency, peak RAM and system CPU %.

    ``exclude`` lists idle worker pids of engines *not* under test, so their RSS
    is not charged to the runner being measured.
    """
    gc.collect()
    psutil.cpu_percent(interval=None)
    with PeakRamSampler(exclude=exclude) as ram:
        t0 = time.perf_counter()
        out = fn()
        elapsed = time.perf_counter() - t0
    cpu = psutil.cpu_percent(interval=None)
    assert len(out) == len(texts), f"{runner}: wrong result count"
    row = Row(scenario, runner, len(texts), elapsed, len(texts) / elapsed, 1000 * elapsed / len(texts),
              ram.peak_mb, cpu, "n/a")
    return row, out


def engine_notes(engine: NeuralEngine, warm_before: bool) -> tuple[str, str]:
    m = engine.last_metrics
    assert m is not None
    notes = (f"pool {'caldo' if warm_before else 'freddo'}, workers={m.n_workers}, batch={m.batch_size}, "
             f"unici={m.unique_doc_count}, cache hit={m.cache_hits}; {m.bypass_reason}")
    if m.fallback_reason:
        notes += f"; FALLBACK: {m.fallback_reason}"
    return ("sì" if m.used_bypass else "no"), notes


def bypass_overhead_rows(nlp: Language, engines: Dict[str, NeuralEngine], repeats: int) -> List[Row]:
    """Median wall time on many *different* small batches (30 short docs each).

    Single 50 ms measurements are noisy; this isolates the bypass overhead
    (hashing, dedup, cache bookkeeping) on top of native ``nlp.pipe()``.
    Every batch is new, so the Smart Cache never hits.
    """
    import statistics

    timings: Dict[str, List[float]] = {"spaCy nativo": []}
    timings.update({label: [] for label in engines})
    for r in range(repeats):
        for k, label in enumerate(timings):
            texts = make_dataset(30, 10_000 + 100 * r + k, mix="short")
            fn = (lambda: list(nlp.pipe(texts))) if label == "spaCy nativo" else (lambda: engines[label].process(texts))
            t0 = time.perf_counter()
            fn()
            timings[label].append(time.perf_counter() - t0)
    base = statistics.median(timings["spaCy nativo"])
    rows = []
    for label, ts in timings.items():
        med = statistics.median(ts)
        bypass = "n/a" if label == "spaCy nativo" else engine_notes(engines[label], False)[0]
        rows.append(Row("small: mediana", label, 30, med, 30 / med, 1000 * med / 30, 0, 0, bypass,
                        identical="-", notes=f"mediana di {repeats} lotti diversi; {100 * (med / base - 1):+.1f}% vs nativo"))
    return rows


# ------------------------------------------------------------------ main
def load_model(name: str) -> Language:
    """Loads the requested model, falling back to lighter options."""
    for candidate in (name, "it_core_news_sm", "en_core_web_sm"):
        try:
            return spacy.load(candidate)
        except OSError:
            logging.warning("Model %s not available", candidate)
    logging.warning("Falling back to spacy.blank('it') + sentencizer")
    nlp = spacy.blank("it")
    nlp.add_pipe("sentencizer")
    return nlp


def to_markdown(rows: List[Row]) -> str:
    lines = []
    for scenario in dict.fromkeys(r.scenario for r in rows):
        sub = [r for r in rows if r.scenario == scenario]
        if scenario == "init":
            lines.append("\n### Overhead di inizializzazione\n")
            lines.append("| Componente | Tempo (s) | Note |")
            lines.append("|---|---:|---|")
            lines.extend(f"| {r.runner} | {r.seconds:.3f} | {r.notes} |" for r in sub)
            continue
        title = ("Scenario: small, overhead del bypass (mediana, RAM/CPU non misurate)" if scenario == "small: mediana"
                 else f"Scenario: {scenario} ({sub[0].n_docs} documenti)")
        lines.append(f"\n### {title}\n")
        lines.append("| Runner | Tempo totale (s) | Throughput (doc/s) | Latenza media (ms/doc) | Picco RAM (MB) "
                     "| CPU % | Bypass | Output identico | Note |")
        lines.append("|---|---:|---:|---:|---:|---:|:---:|:---:|---|")
        for r in sub:
            lines.append(f"| {r.runner} | {r.seconds:.3f} | {r.throughput:,.0f} | {r.latency_ms:.3f} | "
                         f"{r.peak_ram_mb:,.0f} | {r.cpu_pct:.0f} | {r.bypass} | {r.identical} | {r.notes} |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="it_core_news_sm")
    parser.add_argument("--mode", default="balanced", choices=["conservative", "balanced", "performance"])
    parser.add_argument("--n-process", type=int, default=4, help="n_process for the spaCy multiprocessing baseline")
    parser.add_argument("--scenarios", default="small,medium,large,duplicated")
    parser.add_argument("--db-path", default=None, help="SQLite history (default: fresh temp file)")
    parser.add_argument("--extra-workers", type=int, default=4,
                        help="Also run NeuralEngine with this explicit n_workers (0 = skip)")
    parser.add_argument("--small-repeats", type=int, default=15,
                        help="Repetitions for the median small-batch (bypass overhead) table (0 = skip)")
    parser.add_argument("--output", default=None, help="Also write the Markdown report here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    t0 = time.perf_counter()
    nlp = load_model(args.model)
    model_load = time.perf_counter() - t0
    hw = psutil.cpu_count(logical=False), psutil.cpu_count(), psutil.virtual_memory().total / 1024**3
    header = (f"# spaCy Neural Engine v1.0 – benchmark\n\n"
              f"- Modello: `{nlp.meta.get('lang')}_{nlp.meta.get('name')}` {nlp.meta.get('version')} "
              f"(pipeline: {', '.join(nlp.pipe_names) or 'vuota'})\n"
              f"- spaCy {spacy.__version__}, Python {sys.version.split()[0]}\n"
              f"- Hardware: {hw[0]} core fisici / {hw[1]} logici, {hw[2]:.1f} GB RAM\n"
              f"- NeuralEngine mode=`{args.mode}`; baseline multiprocessing n_process={args.n_process}\n"
              f"- Dataset sintetici riproducibili (seed fissi); una misura per riga, nessuna media su ripetizioni\n"
              f"- CPU % = utilizzo medio di sistema (100% = tutti i core) durante la misura\n"
              f"- Output identico = stessi token, POS, tag, lemmi, dipendenze, morfologia, entità e frasi "
              f"(o stesso risultato dell'extractor) rispetto a spaCy nativo\n")
    print(header, flush=True)

    tmpdir = tempfile.TemporaryDirectory(prefix="ne_bench_")
    db_path = args.db_path or str(Path(tmpdir.name) / "profiles.db")
    rows: List[Row] = [Row("init", "spacy.load del modello (comune a tutti)", 0, model_load, 0, 0, 0, 0, "-",
                           notes=args.model)]
    probe = ["Ciao a tutti."] * (args.n_process * 2)
    t0 = time.perf_counter()
    list(nlp.pipe(probe, n_process=args.n_process))
    rows.append(Row("init", f"spaCy n_process={args.n_process}: avvio processi a ogni chiamata", 0,
                    time.perf_counter() - t0, 0, 0, 0, 0, "-",
                    notes=f"{len(probe)} frasi brevi; costo pagato a ogni nlp.pipe(n_process=...)"))
    engines: Dict[str, NeuralEngine] = {
        "NeuralEngine (Doc)": NeuralEngine(nlp, mode=args.mode, db_path=db_path),
        "NeuralEngine (extractor)": NeuralEngine(nlp, mode=args.mode, extractor=extract_entities_lemmas,
                                                 db_path=db_path),
    }
    if args.extra_workers:
        engines[f"NeuralEngine (Doc, n_workers={args.extra_workers})"] = NeuralEngine(
            nlp, mode=args.mode, db_path=db_path, n_workers=args.extra_workers)
    for label, eng in engines.items():
        rows.append(Row("init", f"{label}: costruttore", 0, eng.init_overhead_sec, 0, 0, 0, 0, "-",
                        notes="profilazione hardware, SQLite, piano, sorgente modello"))
    try:
        for seed, scenario in enumerate(s.strip() for s in args.scenarios.split(",")):
            texts = SCENARIOS[scenario](seed + 1)
            if scenario != "small" and not any(e.is_pool_warm for e in engines.values()):
                for label, eng in engines.items():
                    startup = eng.warmup()
                    rows.append(Row("init", f"{label}: avvio pool persistente (una tantum)", 0, startup,
                                    0, 0, 0, 0, "-", notes=f"{eng.pool.n_workers} worker spawn + spacy.load"))
                print(to_markdown([r for r in rows if r.scenario == "init"]), flush=True)
            if scenario == "small" and args.small_repeats > 0:
                rows.extend(bypass_overhead_rows(nlp, engines, args.small_repeats))
            print(f"-> {scenario}: {len(texts)} documenti, {len(set(texts))} unici", flush=True)
            pools = {label: set(e.pool.worker_pids()) for label, e in engines.items()}
            all_pool_pids = set().union(*pools.values())

            row, out = measure(scenario, "spaCy nativo", texts, lambda: list(nlp.pipe(texts)), all_pool_pids)
            ref_docs = [doc_signature(d) for d in out]
            ref_ext = [extract_entities_lemmas(d) for d in out]
            del out
            rows.append(row)

            row, out = measure(scenario, f"spaCy n_process={args.n_process}", texts,
                               lambda: list(nlp.pipe(texts, n_process=args.n_process)), all_pool_pids)
            row.identical = "sì" if [doc_signature(d) for d in out] == ref_docs else "NO"
            del out
            rows.append(row)

            runs = list(engines.items())
            if scenario == "duplicated":
                runs.append(("NeuralEngine (Doc), 2ª passata stesso input", engines["NeuralEngine (Doc)"]))
            for label, eng in runs:
                warm = eng.is_pool_warm
                own = next(k for k, v in engines.items() if v is eng)
                row, out = measure(scenario, label, texts, lambda: eng.process(texts), all_pool_pids - pools[own])
                row.bypass, row.notes = engine_notes(eng, warm)
                got = out if eng.extractor is not None else [doc_signature(d) for d in out]
                row.identical = "sì" if got == (ref_ext if eng.extractor is not None else ref_docs) else "NO"
                del out
                rows.append(row)
            print(to_markdown([r for r in rows if r.scenario == scenario]), flush=True)
    finally:
        for eng in engines.values():
            eng.close()
        tmpdir.cleanup()

    report = header + to_markdown(rows) + "\n"
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nReport scritto in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
