"""Defects found on public data: tokenizer changes missed, deadlock on long documents."""

from __future__ import annotations

import random
import threading

import spacy

from neural_engine import model_fingerprint
from neural_engine.adapter import ModelSource
from neural_engine.worker_pool import PersistentWorkerPool


def test_fingerprint_sees_tokenizer_changes(tmp_path):
    nlp = spacy.blank("it")
    nlp.to_disk(tmp_path / "m")
    original = model_fingerprint(nlp)
    assert original == model_fingerprint(spacy.load(tmp_path / "m"))
    nlp.tokenizer.add_special_case("Roma", [{"ORTH": "Ro"}, {"ORTH": "ma"}])
    assert model_fingerprint(nlp) != original
    changed = spacy.blank("it")
    changed.tokenizer.infix_finditer = None
    assert model_fingerprint(changed) != original


def test_tasks_and_results_larger_than_the_pipe_buffer_do_not_deadlock(tmp_path):
    nlp = spacy.blank("it")
    nlp.to_disk(tmp_path / "m")
    # about 780 KB per task; random words, because DocBin compresses its content
    rng = random.Random(0)
    texts = [" ".join(f"{rng.getrandbits(48):x}" for _ in range(60_000)) for _ in range(6)]
    pool = PersistentWorkerPool(ModelSource("path", str(tmp_path / "m")), n_workers=2)
    done = []
    thread = threading.Thread(target=lambda: done.extend(pool.map_chunks([[t] for t in texts])), daemon=True)
    try:
        thread.start()
        thread.join(90)
        assert len(done) == len(texts)
    finally:
        for worker in pool._workers:  # unblocks the thread if it is stuck
            worker.process.kill()
        pool.close(force=True)
