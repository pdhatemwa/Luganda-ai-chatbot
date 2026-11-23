# NLLB implementation verification — 22 November 2026

Code improvements are verified. Substantial translation-quality improvement has
**not** been demonstrated. No new full NLLB training experiment was started.
The pre-existing Qwen process was left running unchanged. The existing working
tree, original SALT JSONL files, adapters and checkpoints were preserved.

## Changes

| File | Purpose |
| --- | --- |
| `translation.py` | Preserve NLLB foundation; deterministic direction-aware selection; pin the base; cache-only loading; monitored training entry point; validate forced output language |
| `nllb_training.py` | Token-weighted training/validation, monitoring, automatic plots, immutable recovery checkpoints, early stopping, source snapshots, timing/memory/cost tooling |
| `salt_audit.py` | Read-only shared-group, normalized and lexical near-duplicate quarantine |
| `translation_evaluation.py` | Matched base/adapter loss, perplexity, BLEU, chrF++, real predictions, improvement/regression and reviewer exports |
| `test_nllb_training.py`, `test_translation.py` | Loss weighting, no validation updates, isolation, best retention, integrity, exact resume, language tokens and metric exports |
| `prepare_salt_text.py` | Refuse to overwrite prepared original data |
| `run_translation_pilot.py` | Direction selection and compatibility with the monitored trainer |
| `requirements-training.txt` | Add graphing and memory measurement dependencies |
| `docs/local-training.md`, `docs/nllb-training.md` | Replace obsolete workflow advice and document current commands, limits and acceptance criteria |

Existing README/Qwen modifications and untracked model/training artifacts
pre-date this task. They are not new changes made by this implementation.
No commit or push was performed.

## Tests and evidence

Final command: `.venv/bin/python -u -m unittest discover -v`.
**20 tests: 19 passed, 1 MPS test skipped inside the sandbox.**
The skipped MPS sequence-to-sequence training/generation test separately passed
outside the sandbox on the AMD GPU, with an `isin` CPU fallback.

The suite demonstrates:

- Token-weighted validation is unchanged by batching unequal-length examples.
- Validation preserves parameters, existing gradients, and prior training mode.
- A deteriorating synthetic validation sequence retains the earlier best adapter.
  These deliberately supplied losses test control logic, not real model quality.
- Interrupted/resumed tiny M2M100 LoRA training produces **bit-identical adapter
  tensors** to uninterrupted training, including a partial accumulation window at
  epoch end. Optimizer, schedule, cursor, RNG and patience are recovered.
- Missing pointer files are reconstructed from complete immutable snapshots.
  Corrupt checkpoints fail checksums and are not selected for recovery.
- Dataset conflicts are quarantined; reverse direction and deterministic
  single-direction sampling remain supported.
- Actual cached NLLB tokenizer prefixes/target-language IDs are correct.
- Evaluation exports reference-based metrics, paired predictions and reviewer fields.
- Graph points are derived from recorded events; plot-data includes their source hash.

The real NLLB checkpoint file was downloaded to complete its interrupted cache,
then SHA-256 verified against its blob identifier:
`c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42`.
Base revision: `f8d333a098d19b4fd9a8b18f94170487ad3f821d`.
No alternative model was downloaded.

Actual real-model smoke command:

```sh
.venv/bin/python -u translation.py --device cpu --threads 2 train \
  --samples 8 --steps 3 --smoke-dev-limit 4 --accumulation 2 \
  --warmup-steps 0 --eval-steps 3 --save-steps 1 --log-steps 1 --epochs 1 \
  --output outputs/nllb-real-smoke-verified-20261122
```

Eight training pairs were available; three updates visited six of them. Four
dev examples were used under the explicitly labelled smoke-only exception.
Normal training defaults to **all 496 audited dev examples**. No test example
entered training or validation. All original SALT JSONL hashes were rechecked
and remained identical. All real smoke checkpoints pass integrity checks.

The first exploratory smoke exposed PEFT 0.12's unnecessary online base-config
lookup while saving. The final implementation sets `save_embedding_layers=False`
because embeddings are frozen and never resized. The verified run had **no
network retries** during saving. Its earlier exploratory artifacts are retained.

Real smoke measurements, two CPU threads while the Qwen job was active:

| Measurement | Value |
| --- | --- |
| Optimizer updates | 3 |
| Trainable LoRA parameters | 1,179,648 |
| Mean seconds/update, two examples/update | 2.046 |
| Examples/second | 0.977 |
| Non-padding source + target tokens/second | 28.83 |
| Peak process RSS | 6.18 GiB |
| Four-example base dev loss | 1.616741 |
| Four-example final dev loss | 1.614984 |

This loss difference is below the proposed 0.01 meaningful-improvement threshold.
The absolute best is nevertheless retained, independently of the patience counter.

With 23,907 retained training examples, the measured example rate extrapolates
to **6.8 hours of training per full epoch at two threads**. Extrapolating the
four-example validation timing to 496 examples gives roughly 4.2 minutes/check;
24 checks per epoch at production accumulation 4/eval interval 250 gives about
**8.5 hours including validation**, excluding startup and some I/O overhead.
This is a rough estimate from only six training examples, not a sustained
benchmark. Sentence lengths, thermal behaviour, batch settings, four-thread
performance and competing workloads can change it substantially. The prior
17–22+ hour Qwen estimate must not be reused as an NLLB measurement.

## Real translation preview

```sh
.venv/bin/python -u nllb_training.py --device cpu --threads 2 compare \
  --adapter outputs/nllb-real-smoke-verified-20261122 --split dev \
  --direction eng-lug --limit 8 --num-beams 1 --max-length 128 \
  --output outputs/nllb-real-dev-review-20261122
```

This is an **eight-example development preview**, not full-dev or final-test
evaluation. It includes short sentences, a longer subordinate-clause sentence,
a question and negation. Both variants use the same examples and generation
settings. The metrics below are for these eight examples, not the four-example
smoke-validation subset above.

| Metric | Original NLLB | Three-update adapter |
| --- | ---: | ---: |
| Token-weighted cross-entropy | 2.039910 | 2.038422 |
| Perplexity | 7.689916 | 7.678486 |
| BLEU | 11.075575 | 11.075575 |
| chrF++ | 43.276502 | 43.276502 |

**All eight generated translations were unchanged.** A small loss improvement
can adjust probabilities without changing the most likely generated words.
There is no demonstrated translation-quality improvement from this short run.
The automatic per-sentence result is unchanged for all eight; stronger training
and human assessment remain necessary. Scores are not accuracy percentages.

One actual example:

- Input: Our manager resigned from his position last week.
- Reference: Maneja waffe yalekulira wiiki ewedde.
- Base and adapter: Maneja waffe yaleka omulimu gwe wiiki ewedde.

See every example, including more difficult cases, in
`outputs/nllb-real-dev-review-20261122/review.md` and `review.csv`.
No model-generated Luganda is treated as an authoritative linguistic judgment.

Evidence files (local generated outputs are ignored by Git):

- `outputs/nllb-inspection/verification.json`: measured/extrapolated statistics and checks.
- `outputs/nllb-inspection/audit.json`: eight quarantined groups and supporting matches.
- `outputs/nllb-inspection/hardware.json`, `tokenizer.json`, `encoding-profile.json`.
- `outputs/nllb-real-smoke-verified-20261122/events.jsonl`, `plot-data.json`, `loss.png`.
- `outputs/nllb-real-dev-review-20261122/comparison.json`, `review.md`, `review.csv`.

## Remaining work and acceptance

Full training with dev monitoring, full paired development evaluation and fluent
Luganda review are still required. Semantic paraphrases cannot be completely
detected without reviewed scenario groups. Full-model MPS performance is unknown.
Power consumption is unmeasured; the estimator requires supplied measurements.
The final test set remains unscored and reserved until model/settings are frozen.

Before agricultural specialization, require repeatable held-out gains, documented
regressions, agreed reviewer thresholds for meaning/grammar/naturalness, no
unresolved critical meaning errors in the acceptance sample, and confirmation on
the untouched final test. Translation competence alone does not establish
agricultural advisory competence.

See [the operational guide](nllb-training.md) for start, monitor, resume, evaluation
and electricity-estimator commands. Language-token generation configuration follows
the [official NLLB documentation](https://huggingface.co/docs/transformers/main/model_doc/nllb).
