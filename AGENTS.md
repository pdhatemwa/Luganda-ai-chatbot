# School project scope

This repository is exclusively the school mini-project described in
`Mini Project 2026.pdf`, supported by the supplied translation paper and study
guide. Do not introduce unrelated business products or deployment work.

## Phase 1: Luganda language adaptation (completed training experiment)

- Use the supplied SALT English/Luganda sentence pairs.
- Improve prediction of the correct next Luganda token conditioned on the English
  sentence and previous target tokens, and evaluate generated translations.
- Measure held-out loss/perplexity, actual token accuracy when available, and
  translation correctness/naturalness. Loss is not an accuracy percentage.
- Preserve original train/dev/test separation. Do not use test data for tuning.
- Preserve the completed experiment and distinguish its measurements from chatbot behavior.

## Current deliverable: mulimiAI school demonstration

The user explicitly authorized building and submitting a simple agricultural
chat interface using the completed fine-tuned model and agricultural material
already present in SALT. Accuracy is not a prerequisite for this classroom demo.
Do not block demonstration work on an accuracy threshold. Clearly identify it
as experimental, without claiming validated translation or agricultural advice.

Use the actual Qwen base plus selected LoRA adapter. The demo can retrieve
agricultural statements from the SALT training split as prompt context. These
are sentence pairs, not a newly trained agricultural Q&A dataset. Never disguise
retrieved text or canned answers as model generation. Do not add dev/test data
to the demo reference index. Do not retrain or download alternative models
without authorization. Further validated coffee-farming assistance in Masaka
remains future research.

## Model and process clarity

The full SALT run used Qwen and `train_salt.py` under
`outputs/salt-luganda-full`. It completed through early stopping at epoch
4.2232908 after 25,250 optimizer updates. Best checkpoint: 24500, development
loss 2.1343496. The selected adapter is `best-adapter`; a portable copy is in
`models/mulimiAI-adapter`. Preserve all original weights and checkpoints.

NLLB has a separate translation pipeline and has completed smoke tests, not a
full training experiment. Training one model does not update the other. Do not
silently switch models or launch another lengthy experiment. Report the actual
model, checkpoint, metric definition and data subset behind every result.

Preserve school documents, datasets, model weights, checkpoints and uncommitted
work. Read current logs before giving progress estimates; do not reuse stale
status files as evidence that a process is running.
