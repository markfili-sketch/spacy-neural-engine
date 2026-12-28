"""Compares the estimated RAM of a worker with the RSS measured on real workers.

    python benchmarks/worker_memory.py it_core_news_sm it_core_news_md en_core_web_lg

A two-letter name is a blank pipeline of that language.
"""

from __future__ import annotations

import sys

import spacy

from neural_engine import NeuralEngine
from run_benchmarks import make_dataset


def main() -> None:
    print("| Model | On disk (MB) | Estimated (MB) | Measured (MB) |\n|---|---:|---:|---:|")
    for name in sys.argv[1:]:
        nlp = spacy.blank(name) if len(name) == 2 else spacy.load(name)
        with NeuralEngine(nlp, auto_profile=False, n_workers=1, bypass_policy="never", smart_cache=False) as engine:
            disk = sum(engine.adapter.model_size_mb().values())
            estimated = engine.adapter.estimate_worker_memory_mb()
            engine.process(make_dataset(400, seed=1))
            print(f"| `{name}` | {disk:.0f} | {estimated:.0f} | {engine.last_metrics.worker_rss_mb:.0f} |", flush=True)


if __name__ == "__main__":
    main()
