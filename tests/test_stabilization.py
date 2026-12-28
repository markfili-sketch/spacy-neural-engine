"""Worker memory estimate, projection dependencies, custom components, long texts, hung workers."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import spacy
from spacy.language import Language

import neural_engine
from neural_engine import NeuralEngine, ProjectionWarning
from neural_engine.adapter import SpacyAdapter


# ---------------------------------------------------------- worker memory estimate
def test_worker_memory_estimate_weighs_files_by_kind():
    """Vectors take in RAM what they take on disk, strings much more (as measured on _md/_lg)."""
    adapter = SpacyAdapter(spacy.blank("it"))
    location = adapter.resolve_model_source().location
    base = adapter.estimate_worker_memory_mb()
    assert 100 < base < 200
    try:
        with open(f"{location}/vocab/vectors", "wb") as file:
            file.truncate(500 * 1024 * 1024)  # sparse: takes no space
        assert abs(adapter.estimate_worker_memory_mb() - base - 500) < 1
        with open(f"{location}/vocab/key2row", "wb") as file:
            file.truncate(10 * 1024 * 1024)
        assert abs(adapter.estimate_worker_memory_mb() - base - 620) < 1
    finally:
        adapter.cleanup()


# ---------------------------------------------------------- projection dependencies
@Language.component("ne_test_reads_pos", requires=["token.pos"])
def _reads_pos(doc):
    return doc


@Language.component("ne_test_writes_tag", assigns=["token.tag"])
def _writes_tag(doc):
    return doc


@Language.component("ne_test_undeclared")
def _undeclared(doc):
    return doc


def _pipeline(*steps) -> Language:
    nlp = spacy.blank("en")
    for step in steps:
        factory, config = step if isinstance(step, tuple) else (step, {})
        nlp.add_pipe(factory, config=config)
    return nlp


def _projected(nlp: Language, *names: str) -> tuple:
    return SpacyAdapter(nlp).set_projection(names)


def test_projection_adds_what_a_component_needs():
    full = ("tagger", "morphologizer", "sentencizer", "attribute_ruler")
    rule = _pipeline(*full, ("lemmatizer", {"mode": "rule"}))
    assert _projected(rule, "attribute_ruler") == ("tagger", "morphologizer", "attribute_ruler")
    assert _projected(rule, "lemmatizer") == ("morphologizer", "lemmatizer")  # the ruler writes no POS here
    rule.get_pipe("attribute_ruler").add([[{"TAG": "NN"}]], {"POS": "NOUN"})
    assert _projected(rule, "lemmatizer") == ("tagger", "morphologizer", "attribute_ruler", "lemmatizer")
    assert _projected(rule, "sentencizer") == ("sentencizer",)
    lookup = _pipeline(*full, ("lemmatizer", {"mode": "lookup"}))
    assert _projected(lookup, "lemmatizer") == ("lemmatizer",)


def test_projection_reads_patterns_and_declared_requirements():
    nlp = _pipeline("ne_test_writes_tag", "entity_ruler", "merge_entities", "ne_test_reads_pos")
    ruler = nlp.get_pipe("entity_ruler")
    ruler.add_patterns([{"label": "X", "pattern": "Rome"}, {"label": "X", "pattern": [{"LOWER": "rome", "DEP": ""}]}])
    assert _projected(nlp, "entity_ruler") == ("entity_ruler",)
    ruler.add_patterns([{"label": "X", "pattern": [{"TAG": "NNP"}]}])
    assert _projected(nlp, "merge_entities") == ("ne_test_writes_tag", "entity_ruler", "merge_entities")
    assert _projected(nlp, "ne_test_reads_pos") == ("ne_test_reads_pos",)  # nothing before it writes POS


def test_projection_warns_about_what_can_change_the_results():
    nlp = _pipeline("parser", "ner", "ne_test_undeclared")
    with pytest.warns(ProjectionWarning, match=r"'ner' can give slightly different results without \['parser'\]"):
        assert _projected(nlp, "ner") == ("ner",)
    with pytest.warns(ProjectionWarning, match="does not declare what it requires"):
        _projected(nlp, "ne_test_undeclared")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _projected(nlp, "parser", "ner") == ("parser", "ner")


@pytest.mark.skipif(not spacy.util.is_package("it_core_news_sm"), reason="it_core_news_sm not installed")
def test_projection_of_a_real_model_gives_the_full_pipeline_annotations():
    nlp = spacy.load("it_core_news_sm")
    texts = ["Il presidente visitò Roma e parlò ai giornalisti.", "Le aziende italiane cresceranno nel 2024."]
    assert _projected(nlp, "lemmatizer") == ("tok2vec", "lemmatizer")
    with NeuralEngine(nlp, auto_profile=False, projection=["attribute_ruler"]) as engine:
        docs = engine.process(texts)
    assert [[t.pos_ for t in d] for d in docs] == [[t.pos_ for t in d] for d in nlp.pipe(texts)]


# ---------------------------------------------------------- custom components
CUSTOM_COMPONENT_SCRIPT = """
import warnings
import spacy
from spacy.language import Language
from neural_engine import CustomComponentWarning, NeuralEngine

class Labels:  # state that is neither in the configuration nor serialized
    def __init__(self):
        self.words = set()
    def __call__(self, doc):
        doc.user_data["labels"] = [t.text for t in doc if t.text in self.words]
        return doc

@Language.factory("ne_labels")
def make(nlp, name):
    return Labels()

def labels(doc):
    return doc.user_data["labels"]

if __name__ == "__main__":
    nlp = spacy.blank("it")
    nlp.add_pipe("ne_labels").words.add("Roma")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine = NeuralEngine(nlp, extractor=labels, auto_profile=False, n_workers=1, bypass_policy="never")
        with NeuralEngine(nlp, auto_profile=False, bypass_policy="always"):
            pass  # native only: nothing to warn about
    assert [w.category for w in caught] == [CustomComponentWarning], caught
    assert "ne_labels" in str(caught[0].message)
    with engine:
        texts = [f"Roma {i}" for i in range(12)]
        out = engine.process(texts, verify=True)
        assert not engine.last_metrics.fallback_reason
        assert out == [[]] * 12  # the workers have an empty set: this is what the warning is about
        assert engine.last_metrics.verify.mismatches and engine.health == "yellow"
    print("OK")
"""


def test_custom_component_state_is_warned_about_and_caught_by_verify(tmp_path):
    script = tmp_path / "custom_component.py"
    script.write_text(CUSTOM_COMPONENT_SCRIPT, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(Path(neural_engine.__file__).parents[1])}
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 0 and "OK" in done.stdout, done.stderr[-2000:]
