"""T9: stress cases, each in its own process with a time limit (see PROTOCOL.md).

    python run_stress.py DATA_DIR OUT.json
"""

import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import spacy

import common as c
from neural_engine import NeuralEngine

LIMIT = 150


def run(nlp, texts, native=True, **kw):
    """Engine output against native output; returns a small report."""
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        with NeuralEngine(nlp, db_path=Path(tmp) / "p.db", **kw) as engine:
            docs = engine.process(texts, verify=True)
            m = engine.last_metrics
        sec = time.perf_counter() - t0
    out = {"documents": len(texts), "engine_sec": round(sec, 1), "workers": m.n_workers, "batch": m.batch_size,
           "bypass": m.used_bypass, "fallback": m.fallback_reason, "health": m.health,
           "verify_checked": m.verify.checked, "verify_mismatches": len(m.verify.mismatches)}
    if native:
        t0 = time.perf_counter()
        want = list(nlp.pipe(texts))
        out["native_sec"] = round(time.perf_counter() - t0, 1)
        out["different"] = c.compare_docs(docs, want)
    return out


def paragraphs(data, lang, n):
    return [r[0] for r in c.shuffled_rows(data, lang, seed=2)[:n]]


def case_plain(data):
    """Control: unmodified English pipeline."""
    return run(spacy.load(c.MODELS["en"]), paragraphs(data, "en", 300))


def long_articles(data, lang, mode, n):
    return run(spacy.load(c.MODELS[lang]), c.load_articles(data, lang)[:n], native=False, mode=mode)


def case_long_articles_en(data):
    return long_articles(data, "en", "balanced", 24)


def case_long_articles_it(data):
    return long_articles(data, "it", "balanced", 24)


def case_long_articles_extractor(data):
    texts = c.load_articles(data, "en")[:24]
    return run(spacy.load(c.MODELS["en"]), texts, native=False, extractor=c.entities)


def case_60_long_articles_doc(data):
    """Added after the first run: under 50 documents the engine never starts the pool."""
    return long_articles(data, "en", "balanced", 60)


def case_60_long_articles_extractor(data):
    texts = c.load_articles(data, "en")[:60]
    return run(spacy.load(c.MODELS["en"]), texts, native=False, extractor=c.entities)


def case_60_long_articles_np4(data):
    """Reference: the same texts with nlp.pipe(n_process=4)."""
    nlp, texts = spacy.load(c.MODELS["en"]), c.load_articles(data, "en")[:60]
    t0 = time.perf_counter()
    list(nlp.pipe(texts, n_process=c.N_PROCESS, batch_size=4))
    return {"documents": len(texts), "characters": sum(map(len, texts)), "sec": round(time.perf_counter() - t0, 1)}


def case_long_articles_native(data):
    """Reference time of the first long-article case without the engine."""
    nlp, texts = spacy.load(c.MODELS["en"]), c.load_articles(data, "en")[:24]
    t0 = time.perf_counter()
    list(nlp.pipe(texts, batch_size=4))
    return {"documents": len(texts), "characters": sum(map(len, texts)), "native_sec": round(time.perf_counter() - t0, 1)}


def case_tokenizer_special_case(data):
    nlp = spacy.load(c.MODELS["en"])
    nlp.tokenizer.add_special_case("the", [{"ORTH": "th"}, {"ORTH": "e"}])
    return run(nlp, paragraphs(data, "en", 300))


def case_tokenizer_infixes(data):
    """The spaCy documentation's own customization: do not split on hyphens."""
    from spacy.util import compile_infix_regex

    nlp = spacy.load(c.MODELS["en"])
    infixes = [x for x in nlp.Defaults.infixes if "-|–" not in x and "(?:-" not in x]
    nlp.tokenizer.infix_finditer = compile_infix_regex(infixes).finditer
    out = run(nlp, paragraphs(data, "en", 300))
    out["infixes_removed"] = len(nlp.Defaults.infixes) - len(infixes)
    return out


def case_zh_user_dictionary(data):
    nlp = spacy.load(c.MODELS["zh"])
    nlp.tokenizer.pkuseg_update_user_dict(["中国人民", "世界上", "第一次", "也是", "有限公司"])
    return run(nlp, paragraphs(data, "zh", 200))


def case_entity_ruler(data):
    nlp = spacy.load(c.MODELS["en"])
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    ruler.add_patterns([{"label": "TOPIC", "pattern": [{"LOWER": "university"}], "id": "uni"}])
    return run(nlp, paragraphs(data, "en", 300))


def case_span_ruler(data):
    nlp = spacy.load(c.MODELS["en"])
    nlp.add_pipe("span_ruler").add_patterns([{"label": "TOPIC", "pattern": [{"LOWER": "university"}], "id": "uni"}])
    return run(nlp, paragraphs(data, "en", 300))


def case_custom_component(data):
    import ext_component  # noqa: F401

    nlp = spacy.load(c.MODELS["en"])
    nlp.add_pipe("count_long")
    return run(nlp, paragraphs(data, "en", 300))


def case_odd_strings(data):
    texts = ["", " ", "\n\n", "\t \u00a0", "\u200b", "\x00", "a\x00b", "🙂" * 50, "👩‍👩‍👧‍👦 family", "!" * 3000,
             "x" * 20000, "مرحبا بالعالم. שלום עולם.", "e\u0301" * 40, "\u202eabc", "\r\nline\rline\n", "1" * 500,
             "中文 English mixed テスト", "http://a.b/?q=" + "z" * 2000, "\ufeffBOM", "ﬁ ligature"]
    texts += [f"{t} {i}" for i in range(4) for t in texts]
    return run(spacy.load(c.MODELS["en"]), texts, bypass_policy="never")


def main(data, out_path):
    path = Path(out_path)
    results = json.loads(path.read_text()) if path.exists() else {}  # finished cases are kept
    cases = [n for n in globals() if n.startswith("case_") and n[5:] not in results]
    for name in cases:
        proc = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "--case", name, str(data)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out, err = proc.communicate(timeout=LIMIT)
            results[name[5:]] = json.loads(out.splitlines()[-1]) if proc.returncode == 0 else {"error": err[-600:]}
        except subprocess.TimeoutExpired:
            stack = ""
            os.kill(proc.pid, signal.SIGUSR1)  # faulthandler prints where the main process is
            time.sleep(1)
            os.killpg(proc.pid, signal.SIGKILL)
            stack = proc.communicate()[1]
            results[name[5:]] = {"hung_after_sec": LIMIT, "stack": [ln.strip() for ln in stack.splitlines() if "File" in ln][:8]}
        print(name[5:], results[name[5:]], flush=True)
        path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--case":
        import faulthandler

        faulthandler.register(signal.SIGUSR1)
        logging.disable(logging.WARNING)
        print(json.dumps(globals()[sys.argv[2]](Path(sys.argv[3])), ensure_ascii=False))
    else:
        main(Path(sys.argv[1]), sys.argv[2])
