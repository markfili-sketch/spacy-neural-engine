"""Added after the first results: extra checks, not in the protocol.

    python run_fixed_checks.py DATA_DIR LANG      # prints seconds per slice

Entities only, three ways, with persistent joblib workers added; and the plain engine with 4
fixed workers, to compare engine versions (choose the version with PYTHONPATH).
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import spacy
from joblib import Parallel, delayed

import common as c
from neural_engine import NeuralEngine

def main(data, lang):
    model = c.MODELS[lang]
    nlp = spacy.load(model)
    texts = [r[0] for r in c.shuffled_rows(data, lang)]
    out = {"joblib_ner": [], "engine_ner": [], "engine_doc": []}
    with tempfile.TemporaryDirectory() as tmp:
        opts = {"db_path": Path(tmp) / "p.db", "n_workers": c.N_PROCESS}
        with NeuralEngine(nlp, extractor=c.entities, projection=["ner"], **opts) as ner, NeuralEngine(nlp, **opts) as doc:
            for i in range(7):  # the first slice pays the start-up and is dropped
                part = texts[i * 400 : (i + 1) * 400]
                b = c.tuned_batch(len(part))
                t = [time.perf_counter()]
                jobs = Parallel(n_jobs=c.N_PROCESS)(delayed(c.joblib_ner_task)(model, part[k : k + b]) for k in range(0, 400, b))
                t.append(time.perf_counter())
                got = ner.process(part)
                t.append(time.perf_counter())
                doc.process(part)
                t.append(time.perf_counter())
                assert got == [x for j in jobs for x in j]
                if i:
                    for name, a, z in zip(out, t, t[1:]):
                        out[name].append(round(z - a, 2))
    print(json.dumps(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
