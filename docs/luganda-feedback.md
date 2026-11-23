# Luganda language practice and human corrections

The first SALT pilot teaches English-to-Luganda translation. It is not a
conversational dataset and 100 single-example steps cover only 100 examples.
Fluent conversation must be checked separately, using speaker-reviewed examples.

Run chat with the adapter path printed by your training command:

```sh
python qwen_local.py --device cpu --threads 4 chat --adapter outputs/YOUR-ADAPTER
```

The default system prompt now asks for general Luganda responses. Commands:

- `/correct Gyebale ko`: replace the latest response with your approved wording
  in the current conversation and save it as a supervised training example.
- `/good`: save the latest answer as approved. Use only after reviewing it.
- `/reset`: clear the conversation, including previous invented answers.
- `/quit`: exit. Previously saved corrections remain on disk.

Use `/correct` immediately after the response you want to fix, before sending
another message. It targets the most recent user turn. Chat prints the target
question when saving, so check that it is the intended one. For example, send
`gyebale ko`, then `/correct Kale, nawe Gyebale ko.` directly; do not first send
an ordinary message explaining the correction.

Corrections go to `datasets/luganda-feedback/train.jsonl` by default. Override
with `--feedback PATH`. Each example includes the complete preceding conversation,
the approved target, and the rejected response as metadata. Only the final approved
answer receives training loss. Re-correcting the identical prompt replaces its
earlier saved target. Avoid running multiple writers against the same feedback file.

Typing an ordinary correction in chat does not save it as training data.
Saving feedback does not immediately change model weights. This workflow uses
human-corrected supervised fine-tuning, rather than a reinforcement-learning
optimizer. The rejected answer is retained for possible future preference training.

Collect varied reviewed conversations. Keep separate held-out scenarios and their
paraphrases out of training. For a small feedback experiment, this command starts
from the existing language adapter, with a fresh optimizer, and saves a new one:

```sh
python qwen_local.py --device cpu --threads 4 train \
  --adapter outputs/YOUR-ADAPTER \
  --train datasets/luganda-feedback/train.jsonl \
  --dev datasets/luganda-speaking/dev.jsonl \
  --steps 20 --max-length 512 --learning-rate 0.00002 \
  --output outputs/luganda-feedback-round1
```

Use a new, empty output path each time. Twenty updates are an experiment, not a
recommendation for every feedback dataset; repeatedly fitting a few greetings can
overfit. The trainer checks dev group separation but does not compute validation
loss or select the best checkpoint. The SALT dev split measures translation, not
conversational fluency. Compare base and adapter predictions on the same dev items
using `evaluate`, and review separate conversations yourself before extending a run.
Keep the SALT test split reserved for the final comparison.

Long conversations may exceed `--max-length`; the trainer rejects these instead
of silently truncating context. Use `/reset` regularly while collecting independent
questions. Existing adapters and base weights are retained. Checkpoints are saved
at the end of training, so wait for the command to finish.
