"""Prints the tables of RESULTS.md from results/{en,it,zh}.json."""

import json
import statistics as st
from pathlib import Path

LEARNING = 3
PAIRS = {
    "T2": [("engine_doc", "native"), ("engine_doc", "np4_default"), ("engine_doc", "np4_tuned"),
           ("engine_ext", "np4_tuned_ext"), ("engine_ext", "joblib_ext")],
    "T3": [("engine_ext", "np4_tuned_ext"), ("engine_ext", "np4_tuned_ext_dedup"), ("engine_ext", "joblib_ext_dedup")],
    "T4": [("engine_projection", "np4_select_pipes")],
}


def ratios(rows, engine, base):
    """Speed of the engine relative to the baseline, slice by slice (above 1 = engine faster)."""
    return [r["sec"][base] / r["sec"][engine] for r in rows]


for lang in ("en", "it", "zh"):
    d = json.loads((Path(__file__).parent / "results" / f"{lang}.json").read_text())
    print(f"## {lang}\nT1 {d['T1']}")
    for table, pairs in PAIRS.items():
        for engine, base in pairs:
            r = ratios(d[table], engine, base)
            steady, learn = r[LEARNING:], r[:LEARNING]
            m = st.median(steady)
            verdict = "better" if m >= 1.15 else "worse" if m <= 0.87 else "tie"
            print(f"{table} {engine} vs {base}: {m:.2f} ({min(steady):.2f}-{max(steady):.2f}) {verdict}; "
                  f"slices 1-3 {st.median(learn):.2f}; seconds {st.median(x['sec'][engine] for x in d[table][LEARNING:]):.2f}"
                  f" vs {st.median(x['sec'][base] for x in d[table][LEARNING:]):.2f}")
    print("T3 rows/distinct:", [r["engine"][-2:] for r in d["T3"]][0], "T3/T4 workers", [r["engine"][0] for r in d["T3"]], [r["engine"][0] for r in d["T4"]])
    print("start-up s:", [r["engine"]["doc"][3] for r in d["T2"]], [r["engine"][3] for r in d["T3"]])
    for n in (200, 1000):
        print("T5", n, {k: st.median(s for m, r, s in d["T5"] if m == n and r == k) for k in ("native", "np4_tuned", "engine")})
    print("T4 differing", sum(r["engine"][-1] for r in d["T4"]), "| T6 ms", d["T6"], "| T7", d["T7"], "\n")
