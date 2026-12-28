"""Data loading, extractors, baselines and comparison shared by the external tests."""

import json
import random
from pathlib import Path

import numpy
import psutil

MODELS = {"en": "en_core_web_sm", "it": "it_core_news_sm", "zh": "zh_core_web_sm"}
N_PROCESS = 4


def load_rows(data: Path, lang: str):
    """[(paragraph, [questions])] in file order, repeated paragraphs dropped."""
    files = [f"{lang}.json"] + (["zh_dev.json"] if lang == "zh" else [])
    rows = {}
    for name in files:
        for article in json.loads((data / name).read_text(encoding="utf-8"))["data"]:
            for par in article["paragraphs"]:
                rows.setdefault(par["context"], [q["question"] for q in par["qas"]])
    return list(rows.items())


def shuffled_rows(data: Path, lang: str, seed: int = 0):
    rows = load_rows(data, lang)
    random.Random(seed).shuffle(rows)
    return rows


def load_articles(data: Path, lang: str):
    """Whole articles (paragraphs joined), longest first."""
    parsed = json.loads((data / f"{lang}.json").read_text(encoding="utf-8"))["data"]
    texts = ["\n\n".join(p["context"] for p in a["paragraphs"]) for a in parsed]
    return sorted(texts, key=len, reverse=True)


# ---------------------------------------------------------------- extractors
def annotations(doc):
    return [(t.text, t.lemma_, t.pos_) for t in doc], [(e.text, e.label_) for e in doc.ents]


def entities(doc):
    return [(e.text, e.label_) for e in doc.ents]


# ----------------------------------------------------------------- baselines
def tuned_batch(n: int) -> int:
    return max(4, -(-n // (N_PROCESS * 8)))


_NLP = {}


def joblib_task(model, texts, extractor):
    import spacy

    if model not in _NLP:
        _NLP[model] = spacy.load(model)
    return [extractor(d) for d in _NLP[model].pipe(texts)]


def joblib_ner_task(model, texts):
    """Entities only. Lives in this module: joblib re-creates __main__ globals on every call."""
    import spacy

    key = model + "/ner"
    if key not in _NLP:
        _NLP[key] = spacy.load(model)
        _NLP[key].select_pipes(enable=["tok2vec", "ner"])
    return [entities(d) for d in _NLP[key].pipe(texts)]


def run_joblib(model, texts, extractor):
    from joblib import Parallel, delayed

    b = tuned_batch(len(texts))
    parts = Parallel(n_jobs=N_PROCESS)(
        delayed(joblib_task)(model, texts[i : i + b], extractor) for i in range(0, len(texts), b)
    )
    return [r for part in parts for r in part]


def dedup(run, texts):
    """The one-line baseline: process distinct texts once, then map back."""
    unique = list(dict.fromkeys(texts))
    table = dict(zip(unique, run(unique)))
    return [table[t] for t in texts]


# ---------------------------------------------------------------- comparison
FIELDS = {
    "tokens": lambda d: [(t.text, t.whitespace_) for t in d],
    "tags": lambda d: [(t.tag_, t.pos_) for t in d],
    "morph": lambda d: [str(t.morph) for t in d],
    "lemmas": lambda d: [t.lemma_ for t in d],
    "deps": lambda d: [(t.dep_, t.head.i) for t in d],
    "ents": lambda d: [(e.start, e.end, e.label_, e.id_, e.ent_id_, e.kb_id_) for e in d.ents],
    "sents": lambda d: [t.is_sent_start for t in d],
    "norms": lambda d: [t.norm_ for t in d],
    "spans": lambda d: {k: [(s.start, s.end, s.label_) for s in g] for k, g in d.spans.items()},
    "user_data": lambda d: {repr(k): repr(v) for k, v in d.user_data.items()},
}


def differences(a, b):
    out = [name for name, get in FIELDS.items() if get(a) != get(b)]
    ta, tb = numpy.asarray(a.tensor), numpy.asarray(b.tensor)
    if ta.shape != tb.shape or not numpy.allclose(ta, tb, atol=1e-5):
        if ta.size or tb.size:
            out.append("tensor")
    return out


def compare_docs(got, want):
    """{field: number of differing documents}, plus the total under "docs"."""
    counts = {"docs": 0}
    for a, b in zip(got, want, strict=True):
        diff = differences(a, b)
        counts["docs"] += bool(diff)
        for name in diff:
            counts[name] = counts.get(name, 0) + 1
    return counts


def tree_memory_mb():
    """(RSS sum, PSS sum) of this process and its children."""
    me = psutil.Process()
    rss = pss = 0
    for proc in [me, *me.children(recursive=True)]:
        try:
            info = proc.memory_full_info()
        except psutil.Error:
            continue
        rss += info.rss
        pss += info.pss
    return rss / 2**20, pss / 2**20
