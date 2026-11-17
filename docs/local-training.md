# Local translation workflow

Run commands from the project root. `torch` is the PyPI package name; `pytorch`
is a placeholder package. PyTorch 2.2.x was the last official Intel macOS wheel
series ([release announcement](https://pytorch.org/blog/pytorch2-2/)).

## Install and verify

```sh
.venv/bin/python -m pip install -r requirements-training.txt
.venv/bin/python translation.py check
.venv/bin/python translation.py data
.venv/bin/python -m unittest test_translation -v
```

The existing `.venv` inherits globally installed packages; the requirements put
compatible overrides in the project environment. A clean environment can instead
be created with `python3.12 -m venv .venv` in a fresh checkout before installation.
Always use `.venv/bin/python`, even when global `python3` happens to work.
NumPy stays below 2 for this older Intel PyTorch build.

The runtime detects MPS on this Mac's AMD GPU. The scripts support an explicit
`--device mps` before the subcommand; CPU is the default. They enable PyTorch's
CPU fallback for missing MPS operators, since this older backend cannot run
every generation operation on GPU. The offline test exercises a small model's
GPU training step and generation; real-model memory and speed still require a pilot.

DNS errors (`Failed to resolve pypi.org`) require a working network/DNS connection;
capitalizing the package name cannot fix them. Retry the same pinned install
after the connection is restored. Do not download unofficial binaries.

## Baseline and pilot

To run the entire small experiment in sequence:

```sh
.venv/bin/python -u run_translation_pilot.py --device mps
```

Use `--device cpu` instead if needed. The workflow waits for the model download,
evaluates 16 dev examples, performs 10 optimizer steps, then evaluates the same
dev examples. Status, predictions, adapter, and metric comparison are saved under
`outputs/pilot-workflow/`. A failed stage stops the workflow and is recorded in
`status.json`. A complete status means the pilot finished, not that quality improved.
If another process is already downloading the same pinned model, Hugging Face's
file locks make this workflow wait and reuse that download.

The first model load downloads several GB into the ignored `.cache/` directory.
The official base publishes `pytorch_model.bin`; the loader reads the pinned
upstream file with PyTorch's tensor-only `weights_only=True` option. Generated
adapters use safetensors. The scripts pin the base revision locally under
`outputs/base-revision.json` so baseline and training use the same base.

```sh
.venv/bin/python translation.py download
.venv/bin/python translation.py evaluate --split dev --limit 16 --output outputs/baseline-dev-smoke.json
.venv/bin/python translation.py train --samples 100 --steps 10 --output outputs/nllb-pilot
.venv/bin/python translation.py evaluate --adapter outputs/nllb-pilot --split dev --limit 16 --output outputs/pilot-dev-smoke.json
```

Each optimizer step uses one example unless `--accumulation` is set. Having 100
available examples and running 10 steps does not train on all 100 examples. The
pilot writes `run.json` with measured step times, settings, and actual data IDs.
Existing nonempty adapter output directories are never overwritten.

## Choose the training budget

Use measured step time to estimate runtime before a larger run. For example,
`--samples 0 --steps 5980 --accumulation 8` is approximately one pass over all
47,830 directional training examples, but may take a long time on CPU. It is an
example budget, not an instruction to launch it before reviewing the pilot.
Use a separate output directory for each experiment. Compare full-dev scores
(`--limit 0`) to choose settings, then reserve the complete test set for the final
comparison. To evaluate the base omit `--adapter`; to evaluate an adapter provide
its directory. Keep data hash, base revision, split, and selected IDs identical
when comparing reports. The current training script saves the final adapter;
it does not implement checkpoint resume or automatically choose a best checkpoint.

## Demonstrate

```sh
.venv/bin/python translation.py demo --adapter outputs/nllb-pilot
.venv/bin/python translation.py translate --adapter outputs/nllb-pilot --direction eng-lug "Farmers should grow more coffee."
.venv/bin/python translation.py translate --adapter outputs/nllb-pilot --direction lug-eng "Abalimi balina okukubirizibwa okwongera okulima emmwanyi"
```

A pilot output is only a technical demonstration until evaluation shows whether
it improves translation. The full fine-tuned model deliverable consists of the
adapter, tokenizer, matching base identifier/revision, and reproducible settings;
the adapter alone is not a standalone model. No cloud hosting is required.
