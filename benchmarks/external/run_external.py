"""T1-T7: identity, speed and memory on public data (see PROTOCOL.md).

    python run_external.py DATA_DIR LANG OUT.json
"""

import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import spacy

import common as c
from neural_engine import NeuralEngine

SLICES, LEARNING = 8, 3
SLICE_SIZE = {"en": 800, "it": 800, "zh": 400}


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def oneshot(data, lang, runner, n):
    """T5, run in its own process: prints the seconds after spacy.load."""
    nlp = spacy.load(c.MODELS[lang])
    texts = [r[0] for r in c.shuffled_rows(data, lang, seed=1)[:n]]
    t0 = time.perf_counter()
    if runner == "native":
        [c.annotations(d) for d in nlp.pipe(texts)]
    elif runner == "np4_tuned":
        [c.annotations(d) for d in nlp.pipe(texts, n_process=c.N_PROCESS, batch_size=c.tuned_batch(n))]
    else:
        with tempfile.TemporaryDirectory() as tmp:
            with NeuralEngine(nlp, extractor=c.annotations, db_path=Path(tmp) / "p.db") as engine:
                engine.process(texts)
    print(time.perf_counter() - t0)


def main(data, lang, out_path):
    model = c.MODELS[lang]
    nlp = spacy.load(model)
    size = SLICE_SIZE[lang]
    rows = c.shuffled_rows(data, lang)
    slices = [rows[i * size : (i + 1) * size] for i in range(SLICES)]
    assert len(slices[-1]) == size
    tmp = tempfile.mkdtemp()
    res = {"lang": lang, "size": size, "T1": {}, "T2": [], "T3": [], "T4": [], "T5": [], "T6": {}, "T7": {}}

    def engine(tag, **kw):
        return NeuralEngine(nlp, db_path=Path(tmp) / f"{tag}.db", **kw)

    def np4(texts, **kw):
        return nlp.pipe(texts, n_process=c.N_PROCESS, **kw)

    def np4_ext(texts):
        return [c.annotations(d) for d in np4(texts, batch_size=c.tuned_batch(len(texts)))]

    def ner_only(texts):
        with nlp.select_pipes(enable=["tok2vec", "ner"]):
            return [c.entities(d) for d in np4(texts, batch_size=c.tuned_batch(len(texts)))]

    def save():
        Path(out_path).write_text(json.dumps(res, indent=1, ensure_ascii=False))

    def add(table, i, times, notes):
        table.append({"slice": i, "sec": {k: round(v, 3) for k, v in times.items()}, "engine": notes})
        save()

    def note(e):
        m = e.last_metrics
        return [m.n_workers, m.batch_size, m.used_bypass, round(m.pool_startup_sec, 2), m.fallback_reason]

    list(nlp.pipe([r[0] for r in rows[-50:]]))  # warm caches
    control, eng_doc_diff = {}, {}

    def merge(into, counts):
        for k, v in counts.items():
            into[k] = into.get(k, 0) + v

    # T1 + T2
    with engine("doc") as e_doc, engine("ext", extractor=c.annotations) as e_ext:
        ext_diff = joblib_diff = 0
        for i, part in enumerate(slices):
            texts = [r[0] for r in part]
            runners = {
                "native": lambda: list(nlp.pipe(texts)),
                "np4_default": lambda: list(np4(texts)),
                "np4_tuned": lambda: list(np4(texts, batch_size=c.tuned_batch(len(texts)))),
                "engine_doc": lambda: e_doc.process(texts),
                "np4_tuned_ext": lambda: np4_ext(texts),
                "joblib_ext": lambda: c.run_joblib(model, texts, c.annotations),
                "engine_ext": lambda: e_ext.process(texts),
            }
            names = list(runners)
            names = names[i % len(names) :] + names[: i % len(names)]
            times, outs = {}, {}
            for name in names:
                times[name], outs[name] = timed(runners[name])
            merge(eng_doc_diff, c.compare_docs(outs["engine_doc"], outs["native"]))
            merge(control, c.compare_docs(list(nlp.pipe(texts, batch_size=32)), outs["native"]))
            want = [c.annotations(d) for d in outs["native"]]
            ext_diff += sum(a != b for a, b in zip(outs["engine_ext"], want, strict=True))
            joblib_diff += sum(a != b for a, b in zip(outs["joblib_ext"], want, strict=True))
            add(res["T2"], i, times, {"doc": note(e_doc), "ext": note(e_ext)})
            del outs, want
        res["T1"] = {
            "documents": size * SLICES, "engine_doc": eng_doc_diff, "control_batch32": control,
            "engine_ext": ext_diff, "joblib_ext": joblib_diff,
        }
        save()

        # T6: small batches; e_ext has a warm pool, e_cold never starts one
        questions = [q for part in slices for r in part for q in r[1]]
        batches = [questions[k * 30 : (k + 1) * 30] for k in range(45)]
        with engine("cold", extractor=c.annotations) as e_cold:
            t6 = {"native": [], "engine_cold": [], "engine_warm_pool": []}
            for k in range(15):
                t6["native"].append(timed(lambda: [c.annotations(d) for d in nlp.pipe(batches[3 * k])])[0])
                t6["engine_cold"].append(timed(lambda: e_cold.process(batches[3 * k]))[0])
                t6["engine_warm_pool"].append(timed(lambda: e_ext.process(batches[3 * k]))[0])
        res["T6"] = {k: round(1000 * statistics.median(v), 1) for k, v in t6.items()}
        res["T6"]["warm_pool_note"] = note(e_ext) + [e_ext.last_metrics.bypass_reason]
        save()

    # T3: one row per question
    with engine("rep", extractor=c.annotations) as e_rep:
        for i, part in enumerate(slices):
            texts = [r[0] for r in part[: size // 2] for _ in r[1]]
            runners = {
                "np4_tuned_ext": lambda: np4_ext(texts),
                "np4_tuned_ext_dedup": lambda: c.dedup(np4_ext, texts),
                "joblib_ext_dedup": lambda: c.dedup(lambda t: c.run_joblib(model, t, c.annotations), texts),
                "engine_ext": lambda: e_rep.process(texts),
            }
            names = list(runners)
            names = names[i % 4 :] + names[: i % 4]
            times = {n: timed(runners[n])[0] for n in names}
            add(res["T3"], i, times, note(e_rep) + [len(texts), len(set(texts))])

    # T4: entities only
    with engine("ner", extractor=c.entities, projection=["ner"]) as e_ner:
        for i, part in enumerate(slices):
            texts = [r[0] for r in part]
            runners = {"np4_select_pipes": lambda: ner_only(texts), "engine_projection": lambda: e_ner.process(texts)}
            names = list(runners)[:: 1 if i % 2 else -1]
            times, outs = {}, {}
            for n in names:
                times[n], outs[n] = timed(runners[n])
            add(res["T4"], i, times, note(e_ner) + [sum(a != b for a, b in zip(*outs.values(), strict=True))])

    # T7: memory, separate untimed pass
    texts = [r[0] for r in slices[0]]
    with engine("mem", n_workers=c.N_PROCESS, smart_cache=False) as e_mem:
        for name, fn in {
            "np4_tuned": lambda: list(np4(texts, batch_size=c.tuned_batch(size))),
            "engine_doc_4_workers": lambda: e_mem.process(texts),
        }.items():
            peak, stop = [0.0, 0.0], threading.Event()

            def sample():
                while not stop.wait(0.1):
                    peak[:] = map(max, peak, c.tree_memory_mb())

            th = threading.Thread(target=sample)
            th.start()
            fn()
            stop.set()
            th.join()
            res["T7"][name] = {"rss_sum_mb": round(peak[0]), "pss_sum_mb": round(peak[1])}
        save()

    # T5: fresh processes
    for n in (200, 1000):
        for rep in range(3):
            order = ["native", "np4_tuned", "engine"]
            for runner in order[rep:] + order[:rep]:
                p = subprocess.run([sys.executable, __file__, "--oneshot", str(data), lang, runner, str(n)],
                                   capture_output=True, text=True, check=True)
                res["T5"].append([n, runner, round(float(p.stdout.split()[-1]), 3)])
    save()


if __name__ == "__main__":
    if sys.argv[1] == "--oneshot":
        oneshot(Path(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
