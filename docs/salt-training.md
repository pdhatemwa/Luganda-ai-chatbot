# SALT language training

Run from the project directory:

```sh
caffeinate -i .venv/bin/python -u train_salt.py --output outputs/salt-luganda-full
```

`caffeinate -i` keeps an otherwise idle Mac awake while the command runs. Leave
the Mac plugged in and its lid open. The default is CPU with four threads.
No additional downloads are needed when the local base model is complete.

## Exactly what the model sees

The trainer reads the existing `datasets/salt-luganda/train.jsonl` and
`dev.jsonl`, selecting their `eng-lug` records. This yields 23,915 training
examples and 496 development examples. It does not access the 500 test pairs.
Source groups cannot overlap between train and development.

An actual training example:

```text
System: You are a translator. Return only the translation.
User: Translate from English to Luganda:
      Eggplants always grow best under warm conditions.
Assistant target: Bbiringanya lubeerera asinga kukulira mu mbeera ya bugumu
```

Qwen's own chat template and tokenizer turn these messages into token IDs.
During training the full example is available for teacher forcing: each Luganda
token is predicted from the prompt and preceding target tokens. Future tokens
are hidden by causal attention. Prompt labels are masked with -100, so only
the Luganda assistant answer and its closing chat tokens contribute to
next-token cross-entropy. Padding is also excluded. Examples over 512 tokens
raise an error rather than being truncated or silently omitted.

The script starts a fresh LoRA adapter on the local Qwen2.5-1.5B-Instruct base.
It updates 1,089,536 adapter parameters in the query and value projections;
the original base weights stay frozen. It uses AdamW, learning rate 0.0001
after 100 warmup updates, weight decay 0.01, and gradient norm clipping at 1.0.
One example is processed at a time; four examples accumulate into each update.
An epoch visits all training examples in shuffled order.

This is supervised language adaptation using the provided translations. It does
not create agricultural knowledge or turn SALT sentences into invented dialogue.

## Improvement and stopping

- First measure the unmodified base on all 496 development examples.
- Allow up to 10 epochs. At the previously observed 2.6 seconds per example,
  one epoch is roughly 17 hours plus validation/checkpoint overhead on CPU.
- Validate and save every 250 optimizer updates (roughly 1,000 training
  examples), and at each epoch end. Log training progress every 25 updates.
- Use development loss, not training loss, to select checkpoints. This is the
  mean per-example assistant-token cross-entropy, with evaluation batch size 1.
- Complete at least one epoch. After that, stop after three consecutive
  validation checks without a reduction exceeding 0.005 against the prior best
  development loss. Training can finish earlier than 10 epochs.
- Keep the best checkpoint and a recent checkpoint. Reload the best trained
  checkpoint at the end. If it fails to beat the base's development loss, export
  the initial adapter instead and mark that explicitly in the summary.

`outputs/salt-luganda-full/data.json` records counts, hashes, the base model
fingerprint, and an input example. `baseline.json` contains the base score;
`summary.json` contains the final comparison and selected adapter path.
Checkpoint `trainer_state.json` files contain intermediate metric history.
Translation loss is an optimization measure; Patrick's review remains necessary
for naturalness and conversational ability.

## Resume after interruption

Use the same settings and output path, adding `--resume`:

```sh
caffeinate -i .venv/bin/python -u train_salt.py --output outputs/salt-luganda-full --resume
```

Resume restores adapter weights, optimizer, scheduler, random state, data
position, and early-stopping patience. A partially written checkpoint is ignored.
Work since the most recent complete checkpoint is repeated. If interrupted before
the first checkpoint, start with a new output directory. Existing outputs are
never overwritten to start a new run. A completed run is not resumed.

## Use the selected model

After training finishes:

```sh
.venv/bin/python qwen_local.py --threads 4 chat \
  --adapter outputs/salt-luganda-full/best-adapter \
  --system "You are a translator. Return only the translation."
```

At the prompt, use the training instruction format:

```text
Translate from English to Luganda: Good morning, Patrick.
```

Evaluate translation with this format before judging free-form conversation.
