#!/usr/bin/env python3
"""spaCy batching A/B: count-batched vs length-sorted vs token-budget batches.

Isolates the raw spaCy effect (no engine): the neural-engine currently feeds workers
length-sorted chunks of uniform COUNT (InputManager.sort_by_length + make_chunks);
the candidate upgrade closes chunks at a token BUDGET, removing long-doc stragglers.

Arms (repeat a name to measure the same-config noise floor, interleaved ABAB):
  countN     native nlp.pipe(texts, batch_size=N), arrival order
  sortedN    length-sorted indices -> chunks of N docs -> pipe per chunk
  budgetT    length-sorted indices -> chunks closed at ~T tokens -> pipe per chunk

Outputs medians + IQR per arm, ratios vs the first arm, and verifies that every
arm produces byte-identical Docs in the original input order (invariant I-1).

Usage:
  python3 bench_batching.py --source synthetic --n-docs 1000 \
      --arms "count32 sorted32 budget4000 count32" --reps 10
  python3 bench_batching.py --source gutenberg --gutenberg-file book.txt \
      --n-docs 2000 --arms "count64 sorted64 budget8000" --reps 10

Corrected before use (see PROTOCOL.md): repeated arms are reported apart (count32, count32#2), the
95th percentile of the batch time is recorded, and identity is checked on every document.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time

WORDS = [
    "time", "year", "people", "way", "day", "man", "thing", "woman", "life", "child",
    "world", "school", "state", "family", "student", "group", "country", "problem",
    "hand", "part", "place", "case", "week", "company", "system", "program", "question",
    "work", "government", "number", "night", "point", "home", "water", "room", "mother",
    "area", "money", "story", "fact", "month", "lot", "right", "study", "book", "eye",
    "job", "word", "business", "issue", "side", "kind", "head", "house", "service",
    "friend", "father", "power", "hour", "game", "line", "end", "member", "law", "car",
    "city", "community", "name", "president", "team", "minute", "idea", "body", "back",
    "parent", "face", "others", "level", "office", "door", "health", "person", "art",
    "war", "history", "party", "result", "change", "morning", "reason", "research",
    "girl", "guy", "moment", "air", "teacher", "force", "education", "the", "and",
    "that", "have", "not", "with", "you", "this", "but", "his", "from", "they", "say",
    "her", "she", "will", "one", "all", "would", "there", "their", "what", "out",
    "about", "who", "get", "which", "when", "make", "can", "like", "time", "just",
    "him", "know", "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come", "its",
    "over", "think", "also", "back", "after", "use", "two", "how", "our", "work",
    "first", "well", "way", "even", "new", "want", "because", "any", "these", "give",
    "day", "most", "us", "Rome", "Milan", "Italy", "London", "Paris", "Berlin", "Madrid",
]

SEED = 20261229


def synth_texts(n: int, rng: random.Random) -> list:
    weights = [1.0 / (i + 1) for i in range(len(WORDS))]
    out = []
    for _ in range(n):
        n_words = max(8, min(int(math.exp(rng.gauss(math.log(120), 1.0))), 2000))
        out.append(" ".join(rng.choices(WORDS, weights=weights, k=n_words)))
    rng.shuffle(out)
    return out


def gutenberg_texts(path: str, n: int, rng: random.Random) -> list:
    with open(path, encoding="utf-8", errors="ignore") as fh:
        words = fh.read().split()
    out = []
    pos = 0
    for _ in range(n):
        n_words = max(8, min(int(math.exp(rng.gauss(math.log(120), 1.0))), 2000))
        chunk = words[pos:pos + n_words]
        pos += n_words
        if len(chunk) < 8:
            pos = 0
            chunk = words[:n_words]
        out.append(" ".join(chunk))
    rng.shuffle(out)
    return out


def chunks_by_count(sorted_idx: list, size: int) -> list:
    return [sorted_idx[i:i + size] for i in range(0, len(sorted_idx), size)]


def chunks_by_budget(sorted_idx: list, est: list, budget: int) -> list:
    out, cur, tot = [], [], 0
    for i in sorted_idx:
        if cur and tot + est[i] > budget:
            out.append(cur)
            cur, tot = [], 0
        cur.append(i)
        tot += est[i]
    if cur:
        out.append(cur)
    return out


def p95(values: list) -> float:
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def run_arm(nlp, texts: list, arm: str):
    docs = [None] * len(texts)
    batch_times: list = []
    t0 = time.perf_counter()
    if arm.startswith("count"):
        bs = int(arm[5:])
        last = t0
        for i, d in enumerate(nlp.pipe(texts, batch_size=bs)):
            docs[i] = d
            if (i + 1) % bs == 0 or i + 1 == len(texts):
                now = time.perf_counter()
                batch_times.append(now - last)
                last = now
    elif arm.startswith("sorted"):
        bs = int(arm[6:])
        est = [len(t.split()) for t in texts]
        idx = sorted(range(len(texts)), key=lambda i: est[i])
        for chunk in chunks_by_count(idx, bs):
            b0 = time.perf_counter()
            outs = nlp.pipe([texts[i] for i in chunk], batch_size=len(chunk))
            for i, d in zip(chunk, outs):
                docs[i] = d
            batch_times.append(time.perf_counter() - b0)
    elif arm.startswith("budget"):
        budget = int(arm[6:])
        est = [len(t.split()) for t in texts]
        idx = sorted(range(len(texts)), key=lambda i: est[i])
        for chunk in chunks_by_budget(idx, est, budget):
            b0 = time.perf_counter()
            outs = nlp.pipe([texts[i] for i in chunk], batch_size=len(chunk))
            for i, d in zip(chunk, outs):
                docs[i] = d
            batch_times.append(time.perf_counter() - b0)
    else:
        raise ValueError(f"unknown arm {arm}")
    return docs, time.perf_counter() - t0, p95(batch_times)


def same_output(ref: list, got: list) -> bool:
    """Same documents, in the same order."""
    return len(ref) == len(got) and all(g is not None and r == g.to_bytes() for r, g in zip(ref, got))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="en_core_web_sm")
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "gutenberg"])
    ap.add_argument("--gutenberg-file", default="")
    ap.add_argument("--n-docs", type=int, default=1000)
    ap.add_argument("--arms", default="count32 sorted32 budget4000")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--json-out", default="batching-results.json")
    args = ap.parse_args()

    import spacy  # deferred so --help works without spaCy
    rng = random.Random(SEED)
    texts = synth_texts(args.n_docs, rng) if args.source == "synthetic" \
        else gutenberg_texts(args.gutenberg_file, args.n_docs, rng)
    nlp = spacy.load(args.model)
    names = args.arms.split()
    # a repeated arm gets its own label, otherwise its runs would be merged and the noise lost
    labels = [a if a not in names[:k] else f"{a}#{names[:k].count(a) + 1}" for k, a in enumerate(names)]
    arms = labels

    # warm-up: one untimed pass of the first arm on 20% of the texts
    warm = texts[: max(1, len(texts) // 5)]
    run_arm(nlp, warm, names[0])

    times = {a: [] for a in arms}
    tails = {a: [] for a in arms}
    ref_docs = None
    identical = {a: True for a in arms}
    for _ in range(args.reps):
        for arm, name in zip(arms, names):                       # interleaved ABAB round-robin
            docs, dt, tail = run_arm(nlp, texts, name)
            if ref_docs is None:
                ref_docs = [d.to_bytes() for d in docs]
            elif not same_output(ref_docs, docs):
                identical[arm] = False
            times[arm].append(dt)
            tails[arm].append(tail)

    base = arms[0]
    base_med = statistics.median(times[base])
    base_iqr = (statistics.quantiles(times[base], n=4)[2]
                - statistics.quantiles(times[base], n=4)[0]) if args.reps >= 4 else 0.0
    print(f"\n# {args.model} | {args.source} | {args.n_docs} docs | reps={args.reps}")
    print("| Arm | median (s) | IQR (s) | vs first arm | p95 batch (s) | docs/s | identical output |")
    print("|---|---:|---:|---:|---:|---:|:---:|")
    for arm in arms:
        ts = times[arm]
        med = statistics.median(ts)
        iqr = (statistics.quantiles(ts, n=4)[2] - statistics.quantiles(ts, n=4)[0]) \
            if args.reps >= 4 else 0.0
        print(f"| {arm} | {med:.3f} | {iqr:.3f} | {(med - base_med) / base_med:+.1%} "
              f"| {statistics.median(tails[arm]):.3f} | {len(texts) / med:.1f} | {'yes' if identical[arm] else 'NO'} |")
    if len(set(names)) < len(names):
        print("\n(arms repeated by design: the delta between the two rows of the same arm "
              "= same-config noise floor; a gain counts only if > max(10%, 2x that delta))")

    with open(args.json_out, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model, "source": args.source, "n_docs": args.n_docs,
                   "reps": args.reps, "seed": SEED, "times": times, "p95_batch": tails,
                   "identical": identical}, fh, indent=1)
    print(f"\nJSON -> {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
