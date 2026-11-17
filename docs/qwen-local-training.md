# Qwen local fine-tuning plan

The existing Qwen2.5-1.5B-Instruct GGUF is a quantized inference artifact. The
current Python LoRA trainer needs original Hugging Face weights, not that GGUF.
Use the exact same Qwen base revision to train and to run the adapter.

## Check and fetch the matching training base

```sh
.venv/bin/python -m pip install -r requirements-qwen-training.txt
.venv/bin/python qwen_local.py check
.venv/bin/python qwen_local.py download
```

Weights are stored under the ignored `.cache/huggingface` directory. The source
GGUF remains available for quantized inference, but is not converted back into
training weights. Before downloading, check available disk space. Use a stable
connection; a network error can be retried with the same command.

## Data requirements

Do not start an agricultural advice fine-tune from SALT translation pairs alone.
Build and review a small initial set with Luganda questions, natural Luganda
answers, and English glosses. Include common coffee topics and safe abstention
cases, such as uncertain leaf symptoms and requests for pesticide dosage. Record
the agricultural source and reviewer. Split by scenario/source before paraphrasing
so near-duplicate cases cannot cross between train, dev, and test.

The trainer expects JSONL rows like:

```json
{"group":"coffee-leaf-001","messages":[{"role":"system","content":"Answer a Masaka coffee farmer in clear Luganda. Give cautious, practical guidance. Ask a follow-up when key details are missing. Do not invent pesticide doses; refer uncertain or serious cases to a local agricultural extension worker."},{"role":"user","content":"Amalagala gange gafunye amabala ga kyenvu. Kiki ekiyinza okuba nga kye kibizibu?"},{"role":"assistant","content":"Nsobola okuyamba okulowooza ku bisoboka, naye sirina kukakasa ndwadde nga sinnaba kumanya bisingawo. Amabala gali ku bikoola eby'edda oba ebiggya? Waliwo ebituli, obukutu, oba ebbugumu eringi? Bwe kiba kisoboka, laba omukugu w'ebyobulimi ow'omu kitundu."}],"source":"reviewed-source-id","reviewer":"reviewer-id"}
```

This sample illustrates the schema, not verified agronomic advice. Replace it
with reviewed examples before training. Store separate files as `train.jsonl`,
`dev.jsonl`, and `test.jsonl`. Test is opened only for the final comparison.

## Local pilot

```sh
.venv/bin/python qwen_local.py baseline --data data/coffee-test.jsonl --limit 12 --output outputs/qwen-baseline.json
.venv/bin/python qwen_local.py train --train data/coffee-train.jsonl --dev data/coffee-dev.jsonl --steps 10 --output outputs/qwen-coffee-pilot
.venv/bin/python qwen_local.py evaluate --adapter outputs/qwen-coffee-pilot --data data/coffee-test.jsonl --output outputs/qwen-coffee-pilot-review.json
```

Start with CPU training for compatibility; try `--device mps` only after the
runtime's gradient and generation checks pass with the actual Qwen model. GPU
capacity and model weight loading are separate constraints. Keep sequence length
short, use LoRA, and monitor memory. Use the measured step time to choose a larger
run. Prefer the existing Colab T4 workflow if local training is too slow or fails.

## Evaluate and demonstrate

Compare base and adapter responses on the same held-out Masaka scenarios. Ask a
fluent Luganda speaker and an agricultural reviewer to rate correctness,
naturalness, relevance, uncertainty, and risky invented advice. Do not use BLEU
as the only measure of advice quality. Demonstrate with `qwen_local.py chat` after
the review. Keep the model card, base revision, data version, reviewer notes, and
limitations with the adapter.
