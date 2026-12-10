"""Minimal NeuralEngine usage: spaCy Doc objects in, spaCy Doc objects out.

Run:  python examples/basic_usage.py
"""

from __future__ import annotations

import logging

import spacy

from neural_engine import NeuralEngine


def load_pipeline() -> spacy.language.Language:
    try:
        return spacy.load("it_core_news_sm")
    except OSError:
        print("it_core_news_sm not installed: using spacy.blank('it') + sentencizer")
        nlp = spacy.blank("it")
        nlp.add_pipe("sentencizer")
        return nlp


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    nlp = load_pipeline()
    texts = [f"Il {i} maggio Giulia Bianchi ha presentato a Torino il nuovo piano dei trasporti." for i in range(1, 29)]
    texts = texts * 40  # 1 120 docs, 28 unique: dedup + cache at work

    with NeuralEngine(nlp, mode="balanced") as engine:
        docs = engine.process(texts)          # small workload -> may use the native bypass
        print(engine.last_metrics)
        docs = engine.process(texts)          # same input again -> served by the Smart Cache
        print(engine.last_metrics)

    first = docs[0]
    print(first.text)
    print([(t.text, t.pos_, t.lemma_) for t in first][:6])
    print([(e.text, e.label_) for e in first.ents])


if __name__ == "__main__":  # required: workers are started with the "spawn" method
    main()
