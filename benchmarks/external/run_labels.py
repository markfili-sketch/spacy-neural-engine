"""T8: scores against human labels, and Chinese segmenters.

    python run_labels.py DATA_DIR OUT.json
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import spacy

import common as c
from neural_engine import NeuralEngine


def read_conllu(path):
    """[(text, [(start, end, UPOS)])]; words inside multiword tokens share the token's span."""
    out = []
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        text, words, pos, skip = None, [], 0, 0
        for line in block.splitlines():
            if line.startswith("# text ="):
                text = line[8:].strip()
            if line.startswith("#"):
                continue
            col = line.split("\t")
            if "." in col[0]:
                continue
            if "-" in col[0]:
                a, b = map(int, col[0].split("-"))
                start = text.index(col[1], pos)
                pos = start + len(col[1])
                words.append((start, pos, "MWT"))
                skip = b
            elif int(col[0]) > skip:
                start = text.index(col[1], pos)
                pos = start + len(col[1])
                words.append((start, pos, col[3]))
        out.append((text, words))
    return out


def f1(gold, pred):
    hit = sum(len(set(g) & set(p)) for g, p in zip(gold, pred, strict=True))
    return round(200 * hit / (sum(map(len, gold)) + sum(map(len, pred))), 2)


def score(gold, pred):
    """Word F1; UPOS F1 without multiword tokens, which have no single tag."""
    spans = lambda rows: [[(s, e) for s, e, _ in r] for r in rows]  # noqa: E731
    mwt = [{(s, e) for s, e, p in r if p == "MWT"} for r in gold]
    keep = lambda rows: [[w for w in r if w[:2] not in m] for r, m in zip(rows, mwt)]  # noqa: E731
    return {"words_f1": f1(spans(gold), spans(pred)), "upos_f1": f1(keep(gold), keep(pred))}


def from_words(text, words):
    out, pos = [], 0
    for w in words:
        if not w.strip():
            continue
        start = text.index(w, pos)
        pos = start + len(w)
        out.append((start, pos, ""))
    return out


def spans_of(docs):
    return [[(t.idx, t.idx + len(t), t.pos_) for t in d if not t.is_space] for d in docs]


def main(data, out_path):
    res = {}
    for name, lang in {"pud_en": "en", "pud_it": "it", "pud_zh": "zh", "gsd_zh": "zh"}.items():
        gold_rows = read_conllu(data / f"{name}.conllu")
        texts, gold = [t for t, _ in gold_rows], [g for _, g in gold_rows]
        nlp = spacy.load(c.MODELS[lang])
        native = spans_of(nlp.pipe(texts))
        with tempfile.TemporaryDirectory() as tmp:
            with NeuralEngine(nlp, db_path=Path(tmp) / "p.db") as engine:
                pooled = spans_of(engine.process(texts))
                workers = engine.last_metrics.n_workers
        res[name] = {"sentences": len(texts), "native": score(gold, native), "engine": score(gold, pooled), "engine_workers": workers}
        print(name, res[name], flush=True)

    import jieba
    import thulac
    from snownlp import SnowNLP

    gold_rows = read_conllu(data / "gsd_zh.conllu")
    texts, gold = [t for t, _ in gold_rows], [g for _, g in gold_rows]
    chars = sum(map(len, texts))
    jieba.initialize()
    thu = thulac.thulac(seg_only=True)
    nlp = spacy.load(c.MODELS["zh"])
    only_words = nlp.tokenizer
    tools = {
        "jieba": lambda t: jieba.lcut(t),
        "thulac": lambda t: [w for w, _ in thu.cut(t)],
        "snownlp": lambda t: SnowNLP(t).words,
        "spacy zh tokenizer (pkuseg)": lambda t: [x.text for x in only_words(t)],
        "spacy zh full pipeline": lambda t: [x.text for x in nlp(t)],
    }
    res["segmentation_gsd_zh"] = {}
    for name, cut in tools.items():
        cut(texts[0])
        t0 = time.perf_counter()
        words = [cut(t) for t in texts]
        sec = time.perf_counter() - t0
        res["segmentation_gsd_zh"][name] = {
            "words_f1": score(gold, [from_words(t, w) for t, w in zip(texts, words)])["words_f1"],
            "chars_per_sec": round(chars / sec),
        }
        print(name, res["segmentation_gsd_zh"][name], flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
