# School project scope

This repository is exclusively the school mini-project described in
`Mini Project 2026.pdf`, supported by the supplied translation paper and study
guide. Do not introduce unrelated business products or deployment work.

## Phase 1: Luganda language adaptation (current work)

- Use the supplied SALT English/Luganda sentence pairs.
- Improve prediction of the correct next Luganda token conditioned on the English
  sentence and previous target tokens, and evaluate generated translations.
- Measure held-out loss/perplexity, actual token accuracy when available, and
  translation correctness/naturalness. Loss is not an accuracy percentage.
- Preserve original train/dev/test separation. Do not use test data for tuning.
- Do not add agricultural specialization or invent a conversational dataset yet.

## Phase 2: Agricultural assistant (future work)

Proceed only after language competence is demonstrated through held-out
evaluation and fluent Luganda review. The intended agricultural scope is practical
coffee-farming assistance in Masaka, using reviewed agricultural sources.

## Model and process clarity

The ongoing full SALT run is Qwen, launched with `train_salt.py`, under
`outputs/salt-luganda-full`. The user explicitly chose to keep it running.
Do not stop, restart, replace or modify that run without authorization.

NLLB has a separate translation pipeline and has completed smoke tests, not a
full training experiment. Training one model does not update the other. Do not
silently switch models or launch another lengthy experiment. Report the actual
model, checkpoint, metric definition and data subset behind every result.

Preserve school documents, datasets, model weights, checkpoints and uncommitted
work. Read current logs before giving progress estimates; do not reuse stale
status files as evidence that a process is running.
