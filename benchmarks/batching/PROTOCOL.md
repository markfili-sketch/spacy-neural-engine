# Chunks by count or by length: protocol

Written and pushed before any result. Engine 2.1.1 (`e950471`), 4 workers.

## Question

`engine.py` sorts documents by length, longest first, and `make_chunks` cuts them into tasks with the
same **number of documents**. The first task therefore holds all the longest documents. Would tasks of
similar **total length** finish sooner? Only the grouping changes, so the output must not.

## Arms (run inside the real engine and its worker pool)

- `count_a`: the current code.
- `budget`: same order, but a task closes when its characters would exceed
  `min(40,000, total characters / (workers x 8))`. This is the scheduler's own rule for the batch
  size, applied to characters instead of documents. A longer document travels alone. A task never
  holds more than 2,000 documents.
- `count_b`: the current code again. Its distance from `count_a` is the noise.

The unit is characters, not tokens: the scheduler already uses characters, they cost nothing to count,
and splitting on spaces does not work for Chinese.

## Workloads (public data of `../external`, 800 distinct documents each)

| Id | Content | Lengths |
|---|---|---|
| en-even | SQuAD paragraphs | similar |
| zh-even | CMRC paragraphs (400) | similar |
| en-varied | consecutive words of SQuAD articles | log-normal, median 120 words, sigma 1, 8 to 2,000 words |
| it-varied | same, SQuAD-it | same |
| en-extreme | 780 questions and 20 whole articles | 10 to 90,000 characters |

## Measurements

10 rounds; in each round the three arms run once, in rotating order, on a warm pool with the cache
off. The extractor (words, lemmas, tags, entities) runs in the workers.

- **Primary: seconds of the whole `process()` call.** The engine returns a list when everything is
  done, so this is the only time a caller sees.
- Secondary: 95th percentile of the task time, the measure proposed with this experiment. It falls by
  construction when tasks get smaller, so it cannot decide alone. Also the share of worker time spent
  idle.
- Identity: every document of every arm, once per workload, against native spaCy, all fields.

## Decision rule

- Noise = |median(count_a) - median(count_b)| / median(count_a).
- Gain = 1 - median(budget) / median(both count arms together).
- A workload **passes** if gain >= max(10%, 2 x noise). It **regresses** if gain <= -max(3%, 2 x noise).
- Adopt `budget` if at least one workload passes, none regresses, and no document differs.
- Otherwise the engine does not change.
- The rule as originally proposed (95th percentile of the task time down 10%, throughput within 3%) is
  reported next to it.

Expected: no difference on the even workloads; some gain on the varied ones; a large one on
en-extreme, where the 20 articles all fall into the first task.

A second script, `bench_single_process.py`, asks whether grouping matters to spaCy itself, without
workers. It is the script proposed with this experiment, with three corrections: repeated arms are kept
apart (they were merged, so the noise was always zero), batch times are recorded, and every document is
compared, not 50.

---

# Round 2 (written and pushed after round 1, before its own results)

**Round 1 outcome: `budget` is not adopted.** It passed on both varied workloads (+11.6%, +11.2%) and
on en-extreme (+66.4%), but regressed on en-even (-4.2%), and the rule allows no regression.

**Why it regressed.** Cutting at 1/32 of the total gives 33 or 34 tasks of nearly equal size, so the
last one is left over while three workers wait. A small model of the pool (task time proportional to
characters, two tasks queued per worker) reproduces round 1 and shows a simpler rule without this problem.

**New candidate, `capped`.** Keep the current number of documents per task, and also close a task
before its characters exceed **twice** the average load per task, `2 x min(40,000, total / 32)`. On
even texts nothing changes; only unusually heavy tasks are split. The factor 2 was chosen among 1, 1.5,
2 and 3 with the model on the round 1 texts, so round 1 cannot be its test.

**Test on new texts.** Same measurements and same decision rule, `capped` in place of `budget`.
Eight workloads: en-even, it-even, zh-even, en-varied, it-varied, zh-varied, en-extreme, it-extreme.
All texts differ from round 1 (other paragraphs, other stretches of the articles, other articles).
zh-varied cuts the joined CMRC paragraphs by characters (median 200, sigma 1, 13 to 3,300).
Expected: no difference on the even workloads, about 20% on the varied ones, about 70% on the extreme ones.
