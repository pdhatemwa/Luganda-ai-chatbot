# mulimiAI local school demonstration

mulimiAI provides a small browser chat interface for the completed fine-tuned
Qwen model. Its purpose is to demonstrate data preparation, LoRA fine-tuning,
monitoring, early stopping and inference through an application. The user has
authorized this experimental demonstration without an accuracy prerequisite.

## Start on the project Mac

```bash
cd "/Users/d/Desktop/AI african chatbot"
source .venv/bin/activate
python mulimi.py
```

Open **http://localhost:8765**. Wait for “Ready when you are”, choose a suggested
question or type in English/Luganda, then press Enter or the send button.
Shift+Enter adds a line. New conversation clears the in-page history.
Ctrl+C in the server terminal stops the application. No training is started.

The server listens only on `127.0.0.1`. This localhost link works on the computer
running the server. A lecturer on another computer must run their own copy or
use this Mac for the demonstration; the link is not a public hosted service.

## What generates the answer

1. The server loads the local Qwen2.5-1.5B-Instruct base once, in FP32 on CPU.
2. It attaches the selected SALT LoRA adapter, with all parameters frozen.
3. A lexical TF-IDF lookup retrieves up to three relevant agricultural statements
   from the SALT **training split only**. English and Luganda text are indexed.
4. The model receives the references, a short conversation history and the
   current question, with an instruction to answer briefly in Luganda.
5. `torch.inference_mode()` produces a real answer. The UI shows the actual
   generated text. Generation timing and reference retrieval stay behind the scenes.

This is retrieval-assisted inference with a translation-fine-tuned model. The
agricultural snippets were not used for a second Q&A fine-tuning run. The app does
not call an external AI API and has no canned-answer fallback. Responses can be
incorrect, incomplete, in the wrong language or cut off by the response limit.
The interface identifies the application as an experimental school demo.

The original audit found 817 agriculture-keyword candidates in train, including
42 questions. The reference index uses the remaining **775 statements**, since
a translated question does not provide its answer. Topic screening is heuristic,
not an agricultural expert review. Local retrieval is lexical, so synonyms or
Luganda inflections may fail to match. These are documented demo limitations.

## Completed training evidence

| Item | Recorded value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Base fingerprint | local-dd924a11b4c220f3 |
| Training pairs | 23,915 English–Luganda pairs |
| Development pairs | 496 |
| LoRA | r=8, alpha=16, dropout=0.05, q_proj and v_proj |
| Trainable parameters | 1,089,536 |
| Epochs completed | 4.2232908 |
| Optimizer updates | 25,250 |
| Initial development loss | 5.5459647 |
| Best development loss | 2.1343496 |
| Selected checkpoint | 24500, around epoch 4.098 |
| Stopping rule | 3 checks without improvement greater than 0.005 |
| Test split | Not accessed for training, selection or demo retrieval |

The [final graph](images/training-loss.png) comes from measured logs. Its final
training validation point remains distinct from the best adapter's re-evaluation.
These losses measure mean per-example target-token cross-entropy, not an accuracy
percentage or proof of agricultural correctness. Earlier generation probes found
meaning-preservation errors, so the demo does not claim fluent, validated advice.

## Running a cloned submission

The repository includes the approximately 4.2 MiB selected LoRA adapter and the
775 training-derived reference statements. The roughly 3 GB base model is not
in Git. Python 3.12 with the project's pinned Intel-compatible dependencies is
the tested environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-qwen-training.txt
```

Obtain the original base files from the official model repository (a large
download), or copy the existing project base files to `models/qwen-base`.
An explicit download command, for someone setting up another computer, is:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen2.5-1.5B-Instruct",
    local_dir="models/qwen-base",
    allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
)
PY
python mulimi.py --base models/qwen-base --adapter models/mulimiAI-adapter
```

The app verifies the original single-file base fingerprint before attaching the
adapter. A different base download will fail with an explicit mismatch instead
of silently using incompatible weights. The app itself is offline and never
downloads a replacement model. It prefers the original completed local run when
present and otherwise uses the packaged adapter and reference index.

Optional controls: `--port 8765`, `--threads 4`, `--max-tokens 128`. CPU replies
can take time. Only one request generates at a time; another tab gets a clear
busy response. There is no persisted chat history; refreshing the page clears it.

## Verification

```bash
python -m unittest test_mulimi -v
node --check web/app.js
curl http://localhost:8765/api/status
```

The eight lightweight tests cover statement filtering and retrieval, packaged
data loading, request validation, page/status serving, chat routing, lock release,
busy/loading responses, cross-origin rejection and unknown paths. They use a
fake model only in unit tests; a separate browser check exercises the real model.

## Attribution

SALT: Sunbird AI and collaborators, including Makerere University AI Lab.
Dataset: https://huggingface.co/datasets/Sunbird/salt, `text-all`, revision
`a0ffb52b49cdf7bf69149e5d418655313ffc41f4`, CC BY-SA 4.0.

Base model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct, Apache 2.0.
The generated reference index retains the original sentence text and source IDs.
