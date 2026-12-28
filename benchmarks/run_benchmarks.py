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
    """Samples the memory of this process and all its children in a background thread.

    ``peak_mb`` sums the RSS, which counts a page shared by several processes once per
    process. ``peak_pss_mb`` sums the PSS, which divides it among them, so its total is the
    memory really used. PSS exists on Linux only (0 elsewhere) and is slower to read, so it
    is sampled less often; it is not reported for calls too short to be sampled while they run.
    """

    def __init__(self, interval: float = 0.05, pss_interval: float = 0.5, exclude: Optional[set] = None) -> None:
        self.interval = interval
        self.pss_interval = pss_interval
        self.exclude = exclude or set()
        self.peak_mb = 0.0
        self.peak_pss_mb = 0.0
        self._last_pss = 0.0
        self._pss_samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._me = psutil.Process()

    def _sum(self, read: Callable[[psutil.Process], int]) -> float:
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
                total += read(p)
            except psutil.Error:
                continue
        return total / (1024 * 1024)

    def _sample(self) -> None:
        self.peak_mb = max(self.peak_mb, self._sum(lambda p: p.memory_info().rss))
        if psutil.LINUX and time.perf_counter() - self._last_pss >= self.pss_interval:
            self.peak_pss_mb = max(self.peak_pss_mb, self._sum(lambda p: p.memory_full_info().pss))
            self._last_pss = time.perf_counter()
            self._pss_samples += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakRamSampler":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()
        self._last_pss = 0.0  # the results are complete now: always read both once more
        self._sample()
        if self._pss_samples < 4:  # start, end and at most one in between
            self.peak_pss_mb = 0.0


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
    identical: str = "ref."
    notes: str = ""
    spread: str = ""
    peak_pss_mb: float = 0.0


def doc_signature(doc: Any) -> tuple:
    """Everything the pipeline annotates, used to check that outputs are identical."""
    return (
        tuple((t.text, t.whitespace_, t.pos_, t.tag_, t.lemma_, t.dep_, t.head.i, str(t.morph),
               t.ent_iob_, t.ent_type_) for t in doc),
        tuple(s.start for s in doc.sents) if doc.has_annotation("SENT_START") else (),
    )


def same_docs(out: List[Any], ref_sigs: List[tuple], ref_tensors: List[Any]) -> bool:
    """Annotations identical and tensors numerically equal (atol 1e-5) to native spaCy."""
    import numpy as np

    if [doc_signature(d) for d in out] != ref_sigs:
        return False
    return all(a.tensor.shape == b.shape and np.allclose(a.tensor, b, atol=1e-5) for a, b in zip(out, ref_tensors))


def aggregate(rows: List[Row]) -> Row:
    """Median over repetitions; throughput spread as min–max."""
    import statistics

    if len(rows) == 1:
        return rows[0]
    tps = [r.throughput for r in rows]
    last = rows[-1]
    return Row(
        last.scenario, last.runner, last.n_docs,
        statistics.median(r.seconds for r in rows), statistics.median(tps),
        statistics.median(r.latency_ms for r in rows), max(r.peak_ram_mb for r in rows),
        statistics.median(r.cpu_pct for r in rows), last.bypass,
        "yes" if all(r.identical in ("yes", "ref.") for r in rows) and last.identical != "ref." else last.identical,
        last.notes, spread=f"{min(tps):,.0f}–{max(tps):,.0f}", peak_pss_mb=max(r.peak_pss_mb for r in rows),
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
              ram.peak_mb, cpu, "n/a", peak_pss_mb=ram.peak_pss_mb)
    return row, out


def engine_notes(engine: NeuralEngine, warm_before: bool) -> tuple[str, str]:
    m = engine.last_metrics
    assert m is not None
    notes = (f"pool {'warm' if warm_before else 'cold'}, workers={m.n_workers}, batch={m.batch_size}, "
             f"unique={m.unique_doc_count}, cache hits={m.cache_hits}; {m.bypass_reason}")
    if m.fallback_reason:
        notes += f"; FALLBACK: {m.fallback_reason}"
    return ("yes" if m.used_bypass else "no"), notes


def bypass_overhead_rows(nlp: Language, engines: Dict[str, NeuralEngine], repeats: int) -> List[Row]:
    """Median wall time on many *different* small batches (30 short docs each).

    Single 50 ms measurements are noisy; this isolates the bypass overhead
    (hashing, dedup, cache bookkeeping) on top of native ``nlp.pipe()``.
    Every batch is new, so the Smart Cache never hits.
    """
    import statistics

    timings: Dict[str, List[float]] = {"native spaCy": []}
    timings.update({label: [] for label in engines})
    for r in range(repeats):
        for k, label in enumerate(timings):
            texts = make_dataset(30, 10_000 + 100 * r + k, mix="short")
            fn = (lambda: list(nlp.pipe(texts))) if label == "native spaCy" else (lambda: engines[label].process(texts))
            t0 = time.perf_counter()
            fn()
            timings[label].append(time.perf_counter() - t0)
    base = statistics.median(timings["native spaCy"])
    rows = []
    for label, ts in timings.items():
        med = statistics.median(ts)
        bypass = "n/a" if label == "native spaCy" else engine_notes(engines[label], False)[0]
        rows.append(Row("small: mediana", label, 30, med, 30 / med, 1000 * med / 30, 0, 0, bypass,
                        identical="-", notes=f"median of {repeats} different batches; {100 * (med / base - 1):+.1f}% vs native"))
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
            lines.append("\n### Initialization overhead\n")
            lines.append("| Component | Time (s) | Notes |")
            lines.append("|---|---:|---|")
            lines.extend(f"| {r.runner} | {r.seconds:.3f} | {r.notes} |" for r in sub)
            continue
        title = ("Scenario: small, bypass overhead (median, RAM/CPU not measured)" if scenario == "small: mediana"
                 else f"Scenario: {scenario} ({sub[0].n_docs} documents)")
        lines.append(f"\n### {title}\n")
        lines.append("| Runner | Total time (s) | Throughput (doc/s) | Min–max (doc/s) | Avg latency (ms/doc) "
                     "| Peak RSS (MB) | Peak PSS (MB) | CPU % | Bypass | Identical output | Notes |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|")
        for r in sub:
            lines.append(f"| {r.runner} | {r.seconds:.3f} | {r.throughput:,.0f} | {r.spread or '-'} | "
                         f"{r.latency_ms:.3f} | {r.peak_ram_mb:,.0f} | {f'{r.peak_pss_mb:,.0f}' if r.peak_pss_mb else '-'} | {r.cpu_pct:.0f} | {r.bypass} | "
                         f"{r.identical} | {r.notes} |")
    return "\n".join(lines)


def run_model(model: str, args: argparse.Namespace) -> str:
    """Runs every scenario for one model and returns its Markdown section."""
    t0 = time.perf_counter()
    nlp = load_model(model)
    model_load = time.perf_counter() - t0
    name = f"{nlp.meta.get('lang')}_{nlp.meta.get('name')}"
    section = (f"\n## Model `{name}` {nlp.meta.get('version')}\n\n"
               f"Pipeline: {', '.join(nlp.pipe_names) or 'empty'}\n")
    print(section, flush=True)

    tmpdir = tempfile.TemporaryDirectory(prefix="ne_bench_")
    db_path = args.db_path or str(Path(tmpdir.name) / "profiles.db")
    rows: List[Row] = [Row("init", "spacy.load of the model (shared by all)", 0, model_load, 0, 0, 0, 0, "-",
                           notes=name)]
    probe = ["Ciao a tutti."] * (args.n_process * 2)
    t0 = time.perf_counter()
    list(nlp.pipe(probe, n_process=args.n_process))
    rows.append(Row("init", f"spaCy n_process={args.n_process}: process start-up on every call", 0,
                    time.perf_counter() - t0, 0, 0, 0, 0, "-",
                    notes=f"{len(probe)} short sentences; paid on every nlp.pipe(n_process=...)"))
    engines: Dict[str, NeuralEngine] = {
        "NeuralEngine (Doc)": NeuralEngine(nlp, mode=args.mode, db_path=db_path),
        "NeuralEngine (extractor)": NeuralEngine(nlp, mode=args.mode, extractor=extract_entities_lemmas,
                                                 db_path=db_path),
    }
    projection = [c.strip() for c in args.projection.split(",") if c.strip()]
    if projection:
        engines[f"NeuralEngine (extractor, projection={'+'.join(projection)})"] = NeuralEngine(
            nlp, mode=args.mode, extractor=extract_entities_lemmas, db_path=db_path, projection=projection)
    if args.extra_workers:
        engines[f"NeuralEngine (Doc, n_workers={args.extra_workers})"] = NeuralEngine(
            nlp, mode=args.mode, db_path=db_path, n_workers=args.extra_workers, autotune=False)
    for label, eng in engines.items():
        rows.append(Row("init", f"{label}: constructor", 0, eng.init_overhead_sec, 0, 0, 0, 0, "-",
                        notes="hardware profiling, SQLite, planning, model source"))
    try:
        for seed, scenario in enumerate(s.strip() for s in args.scenarios.split(",")):
            if scenario != "small" and not any(e.is_pool_warm for e in engines.values()):
                for label, eng in engines.items():
                    startup = eng.warmup()
                    rows.append(Row("init", f"{label}: persistent pool start-up (one-off)", 0, startup,
                                    0, 0, 0, 0, "-", notes=f"{eng.pool.n_workers} worker spawn + spacy.load"))
            if scenario == "small" and args.small_repeats > 0:
                rows.extend(bypass_overhead_rows(nlp, engines, args.small_repeats))
            per_runner: Dict[str, List[Row]] = {}
            for rep in range(args.repeats):
                texts = SCENARIOS[scenario](seed + 1 + 100 * rep)
                print(f"-> {name} / {scenario} / repeat {rep + 1}/{args.repeats}: {len(texts)} documents, "
                      f"{len(set(texts))} unique", flush=True)

                def other_pools(tested: Optional[NeuralEngine] = None) -> set:
                    """Workers of the engines not under test (read just before each run: pools are resized)."""
                    return {pid for e in engines.values() if e is not tested for pid in e.pool.worker_pids()}

                row, out = measure(scenario, "native spaCy", texts, lambda: list(nlp.pipe(texts)), other_pools())
                ref_sigs = [doc_signature(d) for d in out]
                ref_tensors = [d.tensor for d in out]
                ref_ext = [extract_entities_lemmas(d) for d in out]
                del out
                per_runner.setdefault(row.runner, []).append(row)

                row, out = measure(scenario, f"spaCy n_process={args.n_process}", texts,
                                   lambda: list(nlp.pipe(texts, n_process=args.n_process)), other_pools())
                row.identical = "yes" if same_docs(out, ref_sigs, ref_tensors) else "NO"
                del out
                per_runner.setdefault(row.runner, []).append(row)

                if projection:
                    proj_eng = next(e for e in engines.values() if e.adapter.projection_disabled)
                    disabled = list(proj_eng.adapter.projection_disabled)

                    def native_projected() -> List[Any]:
                        with nlp.select_pipes(disable=disabled):
                            return [extract_entities_lemmas(d) for d in nlp.pipe(texts)]

                    row, out = measure(scenario, f"native spaCy, extractor, projection={'+'.join(projection)}",
                                       texts, native_projected, other_pools())
                    row.identical = "yes" if out == ref_ext else "NO"
                    del out
                    per_runner.setdefault(row.runner, []).append(row)

                runs = list(engines.items())
                if scenario == "duplicated":
                    runs.append(("NeuralEngine (Doc), 2nd pass same input", engines["NeuralEngine (Doc)"]))
                for label, eng in runs:
                    warm = eng.is_pool_warm
                    row, out = measure(scenario, label, texts, lambda: eng.process(texts), other_pools(eng))
                    row.bypass, row.notes = engine_notes(eng, warm)
                    if eng.extractor is not None:
                        ok = out == ref_ext
                    else:
                        ok = same_docs(out, ref_sigs, ref_tensors)
                    row.identical = "yes" if ok else "NO"
                    del out
                    per_runner.setdefault(label, []).append(row)
                del ref_sigs, ref_tensors, ref_ext
            rows.extend(aggregate(rs) for rs in per_runner.values())
            print(to_markdown([r for r in rows if r.scenario == scenario]), flush=True)
    finally:
        for eng in engines.values():
            eng.close()
        tmpdir.cleanup()
    return section + to_markdown(rows) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="it_core_news_sm",
                        help="Comma-separated models; missing ones are skipped (blank pipeline if none)")
    parser.add_argument("--mode", default="balanced", choices=["conservative", "balanced", "performance"])
    parser.add_argument("--n-process", type=int, default=4, help="n_process for the spaCy multiprocessing baseline")
    parser.add_argument("--scenarios", default="small,medium,large,duplicated")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Repetitions per scenario, each on a different dataset of the same shape")
    parser.add_argument("--db-path", default=None, help="SQLite history (default: fresh temp file per model)")
    parser.add_argument("--extra-workers", type=int, default=0,
                        help="Also run NeuralEngine with this explicit n_workers (0 = skip)")
    parser.add_argument("--small-repeats", type=int, default=15,
                        help="Repetitions for the median small-batch (bypass overhead) table (0 = skip)")
    parser.add_argument("--projection", default="",
                        help="comma-separated components for extra projection runners (e.g. ner,lemmatizer)")
    parser.add_argument("--output", default=None, help="Also write the Markdown report here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    import neural_engine

    hw = psutil.cpu_count(logical=False), psutil.cpu_count(), psutil.virtual_memory().total / 1024**3
    header = (f"# spaCy Neural Engine v{neural_engine.__version__} – benchmark\n\n"
              f"- spaCy {spacy.__version__}, Python {sys.version.split()[0]}\n"
              f"- Hardware: {hw[0]} physical / {hw[1]} logical cores, {hw[2]:.1f} GB RAM\n"
              f"- NeuralEngine mode=`{args.mode}` (autotune on); baseline multiprocessing n_process={args.n_process}\n"
              f"- Each scenario runs {args.repeats} times on different reproducible synthetic datasets of the same "
              f"shape (fixed seeds); tables show the median and the min–max throughput\n"
              f"- The engines keep their pool and SQLite history across repetitions and scenarios, as in real use: "
              f"autotune explores worker counts in the first large runs\n"
              f"- Peak memory = this process and its children: RSS counts a page shared by several processes once "
              f"per process, PSS divides it among them, so PSS is the memory really used (not sampled in calls under about one second)\n"
              f"- CPU % = average system-wide utilization (100% = all cores) during the measurement\n"
              f"- Identical output = same tokens, POS, tags, lemmas, dependencies, morphology, entities, sentences "
              f"and `doc.tensor` (atol 1e-5), or the same extractor result, as native spaCy\n")
    print(header, flush=True)
    sections = []
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for model in models:
        if model != models[0] and not spacy.util.is_package(model):
            logging.warning("Skipping %s: not installed", model)
            continue
        sections.append(run_model(model, args))
    report = header + "".join(sections)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"\nReport written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
