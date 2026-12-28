"""Applies the decision rule of PROTOCOL.md to results/*.json."""

import json
import statistics as st
import sys
from pathlib import Path

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
print("| Workload | count (s) | candidate (s) | gain | noise | verdict | p95 task (s) | idle | tasks | differing |")
print("|---|---:|---:|---:|---:|---|---|---|---|---:|")
verdicts = []
for path in sorted(folder.glob("??-*.json")):
    d = json.loads(path.read_text())
    new = next(a for a in d["sec"] if not a.startswith("count"))
    sec, med = d["sec"], {a: st.median(v) for a, v in d["sec"].items()}
    count = st.median(sec["count_a"] + sec["count_b"])
    gain, noise = 1 - med[new] / count, abs(med["count_a"] - med["count_b"]) / med["count_a"]
    verdict = "pass" if gain >= max(0.10, 2 * noise) else "regress" if gain <= -max(0.03, 2 * noise) else "no change"
    verdicts.append(verdict)
    p95 = {a: st.median(d["p95_task_sec"][a]) for a in ("count_a", new)}
    idle = {a: st.median(d["idle"][a]) for a in ("count_a", new)}
    proposed = p95[new] <= 0.9 * p95["count_a"] and gain >= -0.03
    different = sum(v["docs"] for v in d["different_documents"].values())
    print(f"| {d['workload']} | {count:.2f} | {med['budget']:.2f} | {gain:+.1%} | {noise:.1%} | {verdict} | "
          f"{p95['count_a']:.2f} -> {p95[new]:.2f} ({'pass' if proposed else 'fail'}) | "
          f"{idle['count_a']:.0%} -> {idle[new]:.0%} | {d['tasks']['count_a']} -> {d['tasks'][new]} | {different} |")
    verdicts += ["regress"] if different else []
print("\nDecision:", "adopt" if "pass" in verdicts and "regress" not in verdicts else "do not change the engine")
