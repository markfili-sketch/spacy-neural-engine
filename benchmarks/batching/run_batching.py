"""Chunks by count or by length, inside the engine (see PROTOCOL.md).

    python run_batching.py DATA_DIR WORKLOAD OUT.json [ROUND]

Round 1 compares ``budget`` with the engine's code, round 2 compares ``capped`` on other texts.
"""

import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import spacy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external"))

import common as c  # noqa: E402
import neural_engine.engine as engine_module  # noqa: E402
from neural_engine import NeuralEngine, __version__  # noqa: E402
from neural_engine.input_manager import InputManager  # noqa: E402

CANDIDATE = {1: "budget", 2: "capped"}
ROUNDS = 10
WORKERS = 4
TARGET_CHARS, TASKS_PER_WORKER, MAX_DOCS = 40_000, 8, 2_000


def timed_annotations(doc):
    """The usual extractor, plus who ran it and when (the clock is shared by all processes)."""
    return c.annotations(doc), os.getpid(), time.perf_counter()


def varied(data, lang, number, n=800):
    """Stretches of consecutive words (characters for Chinese) with log-normal lengths."""
    rng = random.Random(number - 1)
    joined = " ".join(c.load_articles(data, lang))
    words, sep, unit = (list(joined), "", 5 / 3) if lang == "zh" else (joined.split(), " ", 1)
    out, pos = [], (number - 1) * 400_000  # round 1 used fewer than 250,000 words
    for _ in range(n):
        k = int(unit * max(8, min(int(math.exp(rng.gauss(math.log(120), 1.0))), 2000)))
        out.append(sep.join(words[pos : pos + k]))
        pos += k
    assert pos < len(words)
    return out


def workload(data, name, number=1):
    lang, kind = name.split("-")
    rows = c.shuffled_rows(data, lang, seed=3)[(number - 1) * 800 :]
    if kind == "even":
        texts = [r[0] for r in rows[: 400 if lang == "zh" else 800]]
    elif kind == "varied":
        texts = varied(data, lang, number)
    else:
        questions = list(dict.fromkeys(q for r in rows[:400] for q in r[1]))[:780]
        articles = random.Random(0).sample(c.load_articles(data, lang), 40)
        texts = questions + (random.Random(0).sample(c.load_articles(data, lang), 20) if number == 1 else articles[20:])
        random.Random(1).shuffle(texts)
    assert len(set(texts)) == len(texts)
    return lang, texts


class Chunker(InputManager):
    """Stands in for InputManager in the engine; ``arm`` selects the grouping."""

    arm = "count_a"
    chunks = []
    lengths = []

    @staticmethod
    def sort_by_length(indices, texts, descending=False):
        Chunker.lengths = [len(t) for t in texts]
        return InputManager.sort_by_length(indices, texts, descending)

    @staticmethod
    def make_chunks(items, batch_size):
        if Chunker.arm not in CANDIDATE.values():
            Chunker.chunks = InputManager.make_chunks(items, batch_size)
            return Chunker.chunks
        size = Chunker.lengths
        budget = min(TARGET_CHARS, math.ceil(sum(size[i] for i in items) / (WORKERS * TASKS_PER_WORKER)))
        limit, max_docs = (budget, MAX_DOCS) if Chunker.arm == "budget" else (2 * budget, batch_size)
        out, current, total = [], [], 0
        for i in items:
            if current and (total + size[i] > limit or len(current) >= max_docs):
                out.append(current)
                current, total = [], 0
            current.append(i)
            total += size[i]
        Chunker.chunks = out + [current]
        return Chunker.chunks


def task_times(results, start):
    """Task durations and idle share. Texts are distinct, so chunk indices are input positions."""
    last, durations = {}, []
    ends = sorted((max(results[i][2] for i in chunk), results[chunk[0]][1]) for chunk in Chunker.chunks)
    for end, pid in ends:
        durations.append(end - last.get(pid, start))
        last[pid] = end
    finish = max(last.values())
    idle = sum(finish - t for t in last.values()) + (WORKERS - len(last)) * (finish - start)
    return durations, idle / (WORKERS * (finish - start))


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def main(data, name, out_path, number=1):
    arms = ("count_a", CANDIDATE[number], "count_b")
    lang, texts = workload(data, name, number)
    nlp = spacy.load(c.MODELS[lang])
    engine_module.InputManager = Chunker
    opts = {"auto_profile": False, "smart_cache": False, "n_workers": WORKERS, "bypass_policy": "never"}
    lengths = sorted(map(len, texts))
    res = {"workload": name, "engine": __version__, "documents": len(texts), "characters": sum(lengths),
           "median_length": statistics.median(lengths), "max_length": lengths[-1],
           "different_documents": {}, "tasks": {}, "sec": {a: [] for a in arms},
           "p95_task_sec": {a: [] for a in arms}, "idle": {a: [] for a in arms}}

    native = list(nlp.pipe(texts))
    with NeuralEngine(nlp, **opts) as engine:
        for arm in arms[:2]:
            Chunker.arm = arm
            res["different_documents"][arm] = c.compare_docs(engine.process(texts), native)
    del native

    with NeuralEngine(nlp, extractor=timed_annotations, **opts) as engine:
        engine.warmup()
        engine.process(texts[:100])
        for r in range(ROUNDS):
            for arm in arms[r % 3 :] + arms[: r % 3]:
                Chunker.arm = arm
                t0 = time.perf_counter()
                out = engine.process(texts)
                sec = time.perf_counter() - t0
                assert not engine.last_metrics.fallback_reason and engine.last_metrics.n_workers == WORKERS
                durations, idle = task_times(out, t0)
                res["tasks"][arm] = len(Chunker.chunks)
                res["sec"][arm].append(round(sec, 3))
                res["p95_task_sec"][arm].append(round(p95(durations), 3))
                res["idle"][arm].append(round(idle, 3))
    Path(out_path).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
