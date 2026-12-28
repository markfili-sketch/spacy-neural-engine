# External tests: protocol

Written and committed before any result was seen. The engine under test is v2.1.0
(commit `e519788`), unmodified. It is a speed layer over spaCy, not a model, so the questions are:
does it return what spaCy returns, and is it faster than the simplest alternatives?

## Data (made by others, downloaded by `get_data.py`, not redistributed here)

| Id | Source | License | Used for |
|---|---|---|---|
| en | SQuAD 1.1 (rajpurkar/SQuAD-explorer) | CC BY-SA 4.0 | speed, identity |
| it | SQuAD-it (crux82/squad-it), machine-translated from SQuAD | CC BY-SA 4.0 | speed, identity |
| zh | CMRC 2018 (ymcui/cmrc2018), Chinese Wikipedia | CC BY-SA 4.0 (Hugging Face card; the repository links a license file that is missing) | speed, identity |
| PUD en/it/zh | Universal Dependencies PUD treebanks | CC BY-SA 3.0 | accuracy against human labels |
| GSDSimp zh | UD Chinese-GSDSimp, test part | CC BY-SA 4.0 | Chinese segmentation |

Models: `en_core_web_sm` (MIT), `it_core_news_sm` (CC BY-NC-SA 3.0, non-commercial),
`zh_core_web_sm` (MIT), all 3.8.0.

## Compared software

- native `nlp.pipe()`;
- `nlp.pipe(n_process=4)` with spaCy's default batch size, the baseline of the README;
- `nlp.pipe(n_process=4, batch_size=B)`, B = documents / 32: one parameter changed;
- joblib (BSD-3), persistent worker processes, extractor in the workers;
- for repeated texts, the same baselines after `dict.fromkeys(texts)` (one line of Python);
- for Chinese segmentation, jieba (MIT), THULAC (MIT), SnowNLP, and Baidu LAC (Apache-2.0) if it installs.

## Measurements

- **T1 identity.** Every engine result against native spaCy: tokens, tags, POS, morphology, lemmas,
  dependencies, entities (with ids), sentence starts, norms, tensor (atol 1e-5). Count of differing
  documents. Control: native spaCy against itself with another batch size, because batching alone can
  change floating-point results.
- **T2 speed, distinct paragraphs.** 8 disjoint slices of 400 per language (planned 800 for en and it, halved for
  running time after a trial of the script on 40 documents, before the real runs). Engine slices
  1-3 count as learning (the README says autotune needs a few runs), 4-8 as steady state. Runner
  order rotates. Measure: median over slices 4-8 of the paired ratio engine / baseline.
- **T3 speed, repeated texts.** Real repetition: one row per question, text = its paragraph.
- **T4 projection.** `projection=["ner"]` against the same baseline with `select_pipes`.
- **T5 one-shot.** New process, empty history, start-up included; 200 and 1,000 documents.
- **T6 small batches.** 30 questions per call, engine cold (bypass) and with a warm pool.
- **T7 memory.** RSS sum (what the README reports) and PSS sum, which counts shared pages once.
- **T8 labels.** Word and UPOS F1 on the UD treebanks, native and engine.
- **T9 stress.** See below.

**Decision rule.** The README calls differences under 15% noise. So: ratio >= 1.15 better,
<= 0.87 worse, otherwise a tie. Any differing document beyond the control is a failure of T1.

## Expectations from reading the code (to be confirmed or refuted by T9)

- H1. `model_fingerprint` does not cover the tokenizer: with a customized tokenizer (special case;
  for Chinese, a user dictionary) workers load the plain package and results differ silently.
- H2. The main process and a worker can block each other: both ends of the pipe send without reading
  when tasks and results exceed the socket buffer (about 200 KB). Long documents should trigger it
  (whole SQuAD articles, 65,000-93,000 characters, at least 4 per task), and the watchdog cannot
  fire because it runs in the blocked loop.
- H3. The gain on repeated texts comes from removing repetitions, so it vanishes against
  `dict.fromkeys`.
- H4. The baseline `n_process=4` is penalized by the default batch size of 1,000.

Other stress inputs: empty and blank strings, emoji, control characters, right-to-left text, one very
long token, entity ruler ids, a custom component with an extension attribute.
