# Chunks by count or by length: results

[`PROTOCOL.md`](PROTOCOL.md) was written first, round by round. 4 cores, 4 workers, small models
(`_sm`), 10 repetitions; `summarize.py results/round1` and `results/round2` rebuild the tables.
No document differed from native spaCy in any arm.

**Outcome: the engine now also limits the characters of a task, to twice the average load.** With a few
very long texts among short ones a call takes a third of the time. With varied lengths the gain is
7–12%. With texts of similar length nothing changes.

## Round 2: at most twice the average load (adopted)

| Workload | Before (s) | After (s) | Gain | Noise | Verdict | Worker time idle |
|---|---:|---:|---:|---:|---|---:|
| en-even | 1.99 | 1.99 | -0.2% | 0.5% | no change | 2% → 2% |
| it-even | 1.93 | 1.91 | +1.2% | 0.8% | no change | 2% → 2% |
| zh-even | 2.77 | 2.74 | +0.9% | 3.0% | no change | 3% → 2% |
| en-varied | 3.83 | 3.45 | +9.7% | 0.3% | no change | 13% → 1% |
| it-varied | 3.49 | 3.25 | +6.8% | 0.5% | no change | 11% → 2% |
| zh-varied | 3.61 | 3.18 | +11.9% | 3.2% | pass | 14% → 1% |
| en-extreme | 8.65 | 2.94 | +66.0% | 1.6% | pass | 72% → 3% |
| it-extreme | 7.82 | 2.48 | +68.3% | 3.1% | pass | 72% → 1% |

Three workloads pass, none regresses: the rule says adopt. English and Italian varied texts gained less
than the 10% required and far less than the 20% expected; they count as "no change" although the gain is
well above the noise.

## Round 1: equal loads (rejected)

| Workload | Before (s) | After (s) | Gain | Noise | Verdict |
|---|---:|---:|---:|---:|---|
| en-even | 1.99 | 2.07 | -4.2% | 1.1% | **regress** |
| zh-even | 2.49 | 2.56 | -3.0% | 1.8% | no change |
| en-varied | 4.15 | 3.67 | +11.6% | 0.6% | pass |
| it-varied | 3.92 | 3.48 | +11.2% | 1.7% | pass |
| en-extreme | 8.36 | 2.81 | +66.4% | 0.5% | pass |

Closing every task at 1/32 of the characters leaves one or two tasks over on even texts, and three
workers wait for them.

## The rule on the 95th percentile of the task time

Proposed with this experiment: p95 of the task time down by 10%. On the extreme workloads it *rises*
(0.10 → 0.88 s) exactly where the call becomes three times faster: before, one enormous task among 32 was
above the 95th percentile and did not show. In round 1 it falls on even texts, where the call got slower.
The time of the whole call is the one to look at.

## Without workers

`bench_single_process.py`, 1,000 documents, 10 repetitions, median 13.3 s with 32 documents per batch:
sorted by length -3.8%, batches of 4,000 characters +4.0% (slower), the first arm again -1.7%. How texts are
grouped hardly matters to spaCy itself; it matters for sharing the work among processes.

## Limits

One 4-core virtual machine and small models. The varied workloads are cut from public articles with
log-normal lengths, not taken from a real service.
