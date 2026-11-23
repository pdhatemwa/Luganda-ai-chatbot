# NLLB English→Luganda training and evaluation

See [the verification report](nllb-verification.md) for actual tests, smoke timings,
paired translation examples and the limitations of those measurements.

## Inspection and provenance

This checkout is `main` with origin `https://github.com/pdhatemwa/Luganda-ai-chatbot.git`.
The starting tree already contained uncommitted README/Qwen modifications and
untracked model files, training, plotting and test scripts. They are preserved.
This change does not modify Qwen code, settings, adapters or its active job.

The historical NLLB trainer used fixed steps, averaged microbatch losses, saved
only a final adapter, and performed no validation/early stopping or optimizer
recovery. The historical pilot's status file is stale after its interrupted download.
Its adapter alone cannot recover optimizer state that was never saved.

The graph with validation **5.546→4.055 at epoch 0.125** came from uncommitted
`train_salt.py`, which trains **Qwen2.5-1.5B-Instruct**. That process was active
(PID 42174) on four CPU threads, around 8.4 GiB resident memory. A later observed
validation was 3.789 at epoch 0.209. Qwen uses assistant-only causal loss,
validation averaged per sentence, and training logging every 25 updates.
Its fractional epoch reflects examples visited divided by the training count.
These values are **not NLLB measurements**, and are not directly comparable to
the new token-weighted loss. Its Trainer recovery checkpoints remain separate.

## Hardware and environment

Observed: i9-9980HK, 8 physical/16 logical CPUs, **64 GiB RAM**, Intel UHD 630 and
AMD Radeon Pro 5600M (8 GiB VRAM). The device probe measured about 32.9 GiB
available memory and 2.5 GiB swap use. Existing swap does not alone establish
current memory pressure; compare successive measurements.

Python 3.12; torch 2.2.2; Transformers 4.44.2; PEFT 0.12.0; NumPy 1.26.4;
SacreBLEU 2.4.3. `.venv` inherits global packages; runs record actual versions.
Keep this Intel-compatible stack rather than upgrading PyTorch blindly.

MPS is unavailable inside the sandbox but available outside it. A tiny AMD/MPS
sequence-to-sequence training/generation test passed, with `aten::isin` falling
back to CPU. This is AMD acceleration, not Apple Silicon. Full NLLB GPU speed,
memory and operator coverage remain unverified. CPU FP32 is the default.
615M FP32 parameters require roughly 2.46 GB for weights alone; loading also
holds a state dictionary, and activations/logits/optimizer state need extra RAM.
Use recorded RSS/peak RSS rather than treating weight size as total memory.

```sh
.venv/bin/python -m pip install -r requirements-training.txt
.venv/bin/python -m unittest discover -v
```

## Data isolation

Original SALT files are unchanged. Preparation now refuses nonempty output
directories; use `prepare_salt_text.py --output NEW_DIRECTORY` for a new version.
The audit reserves test, then dev, then train. It quarantines lower-priority
groups with shared IDs/groups, normalized exact matches or lexical near matches,
excluding both directions together without moving original rows.

Observed audit: **8 training groups quarantined**, leaving 23,907 training,
496 development and 500 test groups. Test text is inspected only for leakage;
no test examples enter model training, validation, early stopping or tuning.

Lexical screening normalizes text and uses shared word trigrams to retrieve
candidates, then character/trigram similarity at 0.90. Short sentences receive
exact checks. This cannot guarantee semantic paraphrase isolation. Review the
conflicts, and optionally supply `--reviewed-groups groups.json`, mapping source
IDs to common scenario names, for example `{"123":"scene-A","456":"scene-A"}`.
Existing `group` and `scenario_group` metadata are respected. Unannotated semantic
paraphrases remain an explicit limitation.

```sh
.venv/bin/python nllb_training.py audit --output outputs/salt-audit.json
```

## Inputs, loss and updates

NLLB's encoder receives the **English sentence alone**, prefixed with `eng_Latn`.
Decoder labels are its Luganda reference, with `lug_Latn` and EOS tokens. The
JSONL chat wrappers are stripped; this is not chatbot instruction tuning.
The cached `NllbTokenizerFast` was checked: source ID 256047, target ID 256110;
source/target prefixes and EOS are correctly encoded. Generation forces the
target-language token. Both translation directions remain configurable.

Cross-entropy = total negative log probability of correct target tokens divided
by the number of non-padding target tokens (including language/EOS tokens).
Padding labels -100 are ignored. Perplexity = exp(loss), not accuracy.
Training weights each microbatch by its target-token count within the entire
gradient-accumulation window. Validation sums the same losses across **all audited
dev examples**, with inference mode, no parameter/gradient updates, and restores
the original train/eval mode. Neither calculation averages sentence means.

The base is frozen. LoRA rank 8/alpha 16/dropout 0.05 updates attention query/value
projections through small trainable low-rank matrices. An epoch is one complete
pass over the retained training examples; accumulation combines several
microbatches before one optimizer update. AdamW uses beta 0.9/0.999, epsilon 1e-8, weight decay 0.01, gradient
norm clipping 1.0, and learning rate 1e-4 after 100 warmup updates. Defaults are
batch size 1, accumulation 4 and four CPU threads. Encodings are cached in RAM.
LoRA reduces trainable-parameter and optimizer memory; the base still performs
forward computations and the computations needed to obtain adapter gradients.

## Start, monitor, resume

No new full training run is started by these changes. Review the audit and
available compute before using a fresh output directory:

```sh
caffeinate -i .venv/bin/python -u translation.py --device cpu --threads 4 train \
  --direction eng-lug --epochs 3 --batch-size 1 --accumulation 4 \
  --eval-steps 250 --save-steps 100 --patience 5 --min-delta 0.01 \
  --output outputs/nllb-eng-lug-run1
```

`nllb_training.py --device cpu --threads 4 train` is equivalent. `--direction both`
or `lug-eng` retains existing capability. `--eval-fraction 0.1` can replace
`--eval-steps`, rounding up to optimizer updates. Epoch-end validation also runs.
Three epochs is a ceiling, not an optimum. Five checks without a reduction of
at least 0.01 against the last meaningful best trigger early stopping. The
absolute lowest loss is separately retained, including improvements below 0.01.

```sh
tail -f outputs/nllb-eng-lug-run1/events.jsonl
.venv/bin/python nllb_training.py plot outputs/nllb-eng-lug-run1
```

The graph updates automatically. Blue joins observed token-weighted training
window means; orange markers show actual development evaluations. No smoothed
or forecast values are created. `plot-data.json` contains plotted values and
the source event-file hash. Batch-level bumps alone do not imply deterioration.

Events include global update, fractional epoch (`epoch_index + cursor/N`),
examples/tokens, learning rate, elapsed time, measured step seconds, examples/s,
source-plus-target non-padding tokens/s, memory and rough epoch/budget estimates.
The remaining-budget estimate assumes maximum epochs; it does not predict
convergence. It includes measured validation time, excludes startup/tokenization,
and may undercount checkpoint/graph I/O. Unavailable OS memory fields are labelled;
peak RSS provides a fallback in restricted environments.

Checkpoints are immutable and never pruned. `best.json` and `latest.json` are
atomic pointers. Each includes adapter/tokenizer, optimizer, scheduler, progress,
loss-window accumulators, RNG and patience state, manifest and file checksums.
A copy of the training source is stored as well, including uncommitted code.
Do not edit those training modules during a running NLLB experiment.
A complete marker is published after saving. Partial/corrupt snapshots are ignored.
The baseline is recoverable and remains best if no trained checkpoint improves it.

Resume by repeating the **same command and settings**, adding `--resume`.
It validates settings, data/audit hashes, revision, software and training-source
hashes; restores the latest complete checkpoint; and repeats unsaved work.
In-flight partial gradients cannot be
recovered. A file lock prevents concurrent writers. Event history is preserved;
plots remove abandoned points after a resume boundary. Completed runs are not
silently extended. Keep sufficient disk space because all checkpoints remain.
Do not interrupt the unrelated active Qwen job without explicit authorization.

## Short smoke test

Download only the pinned existing NLLB base explicitly if its cache is incomplete:

```sh
.venv/bin/python translation.py download
.venv/bin/python translation.py --threads 2 train --samples 8 --steps 3 \
  --smoke-dev-limit 4 --accumulation 2 --warmup-steps 0 \
  --eval-steps 3 --save-steps 1 --log-steps 1 --epochs 1 \
  --output outputs/nllb-smoke-new
```

Partial dev is restricted to an explicit <=10-step, <=100-training-example smoke
test and is marked in its manifest. Such scores are not evidence of quality gains.
Normal validation always uses the complete audited dev split. The model loader
is cache-only, preventing unexpected large downloads during training/evaluation.
Tiny offline models verify mechanics, not Luganda translation quality.

## Paired evaluation and reviewer sample

```sh
.venv/bin/python nllb_training.py --threads 4 compare \
  --adapter outputs/nllb-eng-lug-run1 --split dev --direction eng-lug \
  --limit 32 --output outputs/nllb-dev-preview
```

Omit `--limit 32` for complete audited dev evaluation. One pinned base is reused
with LoRA disabled/enabled. Both variants see identical examples and deterministic
generation settings (default beam width 4). Reports contain loss/perplexity,
BLEU, chrF++ (word_order=2), metric signatures, references/predictions, generation
settings, hashes, score changes, and sentence-level improvements/regressions.
Partial coverage is explicitly marked.

BLEU measures overlap of word sequences with the reference; chrF++ combines
character and word-sequence overlap, giving useful partial credit for related
word forms. Neither metric understands meaning. Compare perplexity only under
the same tokenization and loss definition.

`review.md` presents pairs. `review.csv` includes semantic accuracy, grammar and
naturalness (0–4), critical meaning errors, reviewer and notes. Deterministic
sampling covers short, long/complex candidates, questions, negation and subordinate
clauses where present. Categories are heuristics for review, not grammatical
ground truth ("long" here starts at 15 words in this short-sentence corpus).
Review regressions too; do not cherry-pick improvements.

Use dev for selection. Freeze settings, then compare with `--split test --limit 0`
in a new output directory for final evaluation. Do not tune on final test results.
Lower loss, BLEU or chrF++ never establishes fluent Luganda by itself.

## Performance, electricity and readiness

Qwen's roughly 18–22+ hour CPU epoch estimate is not an NLLB timing. Use a short
NLLB pilot before budgeting a full epoch. A three-step estimate is preliminary:
sentence lengths, thermal throttling and concurrent workloads can change speed.
Start at CPU batch 1/accumulation 4; benchmark batch 2 and 4 versus 8 threads in
separate short experiments. No full-model GPU advantage is assumed.

Optional estimator (replace placeholders with measurements):

```text
.venv/bin/python nllb_training.py cost --watts MEASURED_MEAN_WATTS --hours RUNTIME_HOURS --tariff CURRENCY_PER_KWH
```

Energy kWh = watts × hours / 1000; cost = kWh × tariff. Prefer a wall-meter
mean over a representative interval. No actual power/cost is invented.

Before agricultural specialization: demonstrate reproducible held-out translation
gains over the same base, document regressions, and obtain fluent-speaker review
across negation, tense/aspect, questions, names/numbers and complex sentences.
Agree on review acceptance thresholds before final testing. Require no unresolved
critical meaning errors in the acceptance sample, quantify coverage/error rates,
and confirm findings on the untouched final test. Translation competence does
not establish agricultural knowledge. Code improvements and a declining graph
are not evidence that these language-quality criteria have been met.
