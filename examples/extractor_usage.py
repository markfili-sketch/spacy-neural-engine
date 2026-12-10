"""Run an extractor inside the workers and get back only what you need.

The extractor must be a top-level function (picklable). A lambda still works,
but NeuralEngine warns and runs it in-process with native spaCy.

Run:  python examples/extractor_usage.py
"""

from __future__ import annotations

import random
from typing import Any, Dict, List

import spacy

from neural_engine import NeuralEngine


def entities_and_lemmas(doc: Any) -> Dict[str, List[Any]]:
    """Top-level extractor: runs inside each worker process."""
    return {
        "ents": [(e.text, e.label_) for e in doc.ents],
        "lemmas": [t.lemma_ for t in doc if t.is_alpha],
    }


def main() -> None:
    try:
        nlp = spacy.load("it_core_news_sm")
    except OSError:
        nlp = spacy.blank("it")
    rng = random.Random(0)
    places = ["Roma", "Milano", "Napoli", "Firenze", "Bologna"]
    texts = [
        f"{rng.choice(['Mario Rossi', 'Anna Ferrari', 'Luca Verdi'])} ha visitato {rng.choice(places)} "
        f"il giorno {rng.randint(1, 28)} con {rng.randint(2, 500)} colleghi."
        for _ in range(2_000)
    ]
    with NeuralEngine(nlp, mode="performance", extractor=entities_and_lemmas) as engine:
        results = engine.process(texts)
        m = engine.last_metrics
        print(f"{m.doc_count} docs ({m.unique_doc_count} unique) in {m.duration_sec:.2f}s, "
              f"bypass={m.used_bypass}, workers={m.n_workers}, batch={m.batch_size}")
    print(results[0])


if __name__ == "__main__":
    main()
