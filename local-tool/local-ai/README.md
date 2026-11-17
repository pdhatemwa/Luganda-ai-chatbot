# Zeus on a 2019 Intel MacBook Pro

## Chat from Terminal using Groq's Free plan

This optional runner sends chat to Groq's hosted `qwen/qwen3.8-27b`; it does not
run the downloaded GGUF and does not query Coinz business data. With Node 22,
run in macOS's default zsh terminal:

```zsh
cd /Users/d/Desktop/coinz-features
read -rs 'GROQ_API_KEY?Paste your Groq API key: '
export GROQ_API_KEY
printf '\n'
node tools/zeus-local/groq-chat.mjs
```

The key is hidden during entry and is not written to disk. `/new` clears the
in-memory conversation; `/quit` exits. Free-tier limits produce an error rather
than a retry or a paid-provider fallback. Keep the Groq account on the Free plan.

The Admin DEV integration and verification are documented in
[`apps/admin/docs/zeus-groq-dev.md`](../../apps/admin/docs/zeus-groq-dev.md).

## Run the downloaded model on the Mac

Local inference runs through `llama-cpp-python` on the x86_64 CPU with AVX2/FMA.
The Radeon GPU is unused. There are no local training dependencies, MLX, MPS,
CUDA, bitsandbytes, or Unsloth. Start with Qwen2.5 1.5B Instruct in Q4_K_M;
larger 7B/8B models are optional after measuring RAM and latency. The server
rejects bases above 8B parameters. Storage capacity does not determine RAM use.

```text
tools/zeus-local/
  setup-macos.sh       # source build, every GPU backend disabled
  requirements.txt    # inference dependencies only
  download_model.py   # official Q4_K_M download + SHA-256 verification
  server.py           # loopback HTTP server, GGUF base + optional GGUF adapter
  chat.html           # local streamed conversation, Stop, light/dark mode
  prepare-data.mjs    # creates synthetic seed train/eval scenarios
  evaluate.py         # sequential base-versus-adapter evaluation
  data/               # reviewed JSONL examples; no production exports
  models/             # ignored GGUF weights
  adapters/           # ignored adapter GGUF + matching manifest
  colab/train_lora.py # standalone T4 training + two GGUF exports
  tests/              # artifact/schema checks without loading weights
```

## Install and run on the Mac

Use an x86_64 Python 3.10–3.14 installation and Xcode Command Line Tools.
The setup creates a project-local virtual environment and builds the pinned
`llama-cpp-python==0.3.36` from source for this CPU.
Its upstream CMake file forcibly enables Metal on macOS. The setup patches only
that pinned source's Metal/AVX cache settings, then verifies the installed runtime
reports AVX2/FMA and contains no Metal backend. The modified source stays in the
ignored `.build/` directory; application code does not depend on a global install.

```bash
cd tools/zeus-local
bash setup-macos.sh
.venv/bin/python download_model.py
.venv/bin/python server.py \
  --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Open <http://127.0.0.1:8000>. Requests run one at a time to protect RAM and avoid
competing CPU decoders. Default context is 4096 tokens, batch 128, output at most
512 tokens. Base-only inference memory-maps the weights; llama-cpp-python disables
memory mapping when attaching a LoRA, so remeasure RAM with the adapter loaded. If memory or latency is poor, use
`--context 2048 --threads 4`. Tune threads to physical cores, not logical threads.
No fixed tokens/second claim is made; measure on the actual Mac.
Stop closes the connection and releases the generator after the current token.
Questions stay in browser memory and clear on reload/new conversation.

The standalone page is a model playground. Live Neon/PostHog tools belong to the
authenticated Admin app; the local model server holds no database credentials.

## Use it with Coinz Admin

After evaluating the adapter, run Admin **on the same Mac**. Merge these into
`apps/admin/.env`, preserving the existing database/auth/reporting configuration:

```dotenv
NEXT_PUBLIC_APP_ENV=dev
COINZ_ZEUS_DEV_ENABLED=true
COINZ_ZEUS_AI_ENABLED=true
COINZ_ZEUS_MODEL_PROVIDER=local-lora
ZEUS_LORA_BASE_URL=http://127.0.0.1:8000/v1
ZEUS_LORA_MODEL=zeus-local
```

Then `pnpm admin` and open `/overview` → **Ask Zeus**. The Node server sends bounded
question context to the local classifier, executes existing read-only tools,
then sends only aggregate facts for a short explanation. Generated fact tokens
are replaced with exact server values; invented numeric claims are rejected.
Charts are optional supporting visuals. No source names or evidence controls
appear in the conversation. Existing DEV/SUPER_ADMIN access restrictions remain.

Use `COINZ_ZEUS_MODEL_PROVIDER=groq` for the configured DEV deployment on Vercel.
A cloud deployment cannot reach your laptop's loopback server. No public tunnel
or hosted adapter is provisioned.

## Train on Colab T4, separately

The checked-in 30 training and 12 evaluation examples are **synthetic seeds**,
not a validated production training set. Add reviewed examples covering real
question styles, unsupported requests, partial/missing data, and follow-ups.
Keep scenario groups separate between training and evaluation. Never train live
totals, customer records, credentials, or raw event rows into the adapter.

Regenerate seed examples after changing the actual runtime prompts:

```bash
node tools/zeus-local/prepare-data.mjs
```

In a new Colab notebook select **T4 GPU**. Upload `train_lora.py` and the two JSONL
files. Training dependencies below are for Colab only; keep Colab's provided
PyTorch GPU runtime. No 4-bit training package is used. FP16 1.5B plus rank-8 LoRA
keeps the experiment small, with batch size 1, accumulation 8, gradient
checkpointing, assistant-only loss, and two epochs.

```python
%pip install transformers==4.57.6 peft==0.18.1 accelerate==1.12.0 safetensors sentencepiece
```

Use the converter revision bundled with the pinned Mac runtime:

```bash
git clone https://github.com/ggml-org/llama.cpp /content/llama.cpp
git -C /content/llama.cpp checkout 0c1e57098bba43ac29e6e3b677cdceebdd22334f
python -m pip install -r /content/llama.cpp/requirements/requirements-convert_legacy_llama.txt
cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build /content/llama.cpp/build --target llama-quantize -j 2
python /content/train_lora.py --train /content/train.jsonl --eval /content/eval.jsonl --llama-cpp /content/llama.cpp
```

Use the converter's legacy requirements here to preserve Colab's GPU PyTorch:
the full conversion requirements pin a CPU PyTorch build. The Qwen2.5 converter
uses the existing Colab PyTorch runtime; do not replace it with a CPU wheel before
training. If you change the base architecture, revalidate its converter needs.

The script trains the small LoRA on the Colab GPU, exports the frozen base as
Q4_K_M and the **unmerged** adapter as F16 GGUF, and records hashes, base revision,
training/evaluation hashes, and converter revision in `manifest.json`.
Keep adapters F16; only the base is quantized to four bits.
Download these three matching artifacts from `/content/zeus-export`:

- `zeus-base-q4_k_m.gguf` → `models/`
- `zeus-lora-f16.gguf` → `adapters/`
- `manifest.json` → `adapters/`

Do not pair that adapter with an unrelated GGUF download, even one with the same
marketing name. The runtime verifies the two hashes before loading it.

```bash
.venv/bin/python server.py --model models/zeus-base-q4_k_m.gguf \
  --lora adapters/zeus-lora-f16.gguf --manifest adapters/manifest.json
```

## Evaluate before choosing hosting

Run the exported base first **without** `--lora`, collect baseline results, stop
the server, then start the same base with the adapter and collect a second file.
Keep only one model process running. Both runs must use the same held-out set.

```bash
python evaluate.py --output artifacts/baseline.json
# Restart server with --lora and its matching --manifest.
python evaluate.py --output artifacts/adapter.json
```

Compare intent accuracy, invalid JSON, invented values, missing-data handling,
and latency. Review every narrative for correct interpretation and useful next
steps: automated fact-token checks alone cannot prove semantic accuracy.
Promote only if the adapter improves the held-out results without degrading
grounding. Training/evaluation has not been run on Colab by this repository setup.

On 12 November the actual Intel CPU baseline passed 6/12 synthetic held-out
scenarios. Do not activate it in Admin based on its successful smoke test alone.
It needs the Colab adapter and a stronger reviewed dataset before promotion.

Sources: [llama-cpp-python](https://llama-cpp-python.readthedocs.io/en/latest/),
[Qwen official GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF),
[PEFT](https://huggingface.co/docs/peft/index),
[llama.cpp LoRA conversion](https://github.com/ggml-org/llama.cpp/blob/0c1e57098bba43ac29e6e3b677cdceebdd22334f/convert_lora_to_gguf.py).
