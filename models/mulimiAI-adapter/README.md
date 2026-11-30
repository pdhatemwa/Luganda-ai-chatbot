# Selected mulimiAI LoRA adapter

Portable copy of the completed school experiment's selected adapter. The original
checkpoint and weights remain preserved under the local `outputs` directory.

- Base: Qwen/Qwen2.5-1.5B-Instruct, fingerprint `local-dd924a11b4c220f3`.
- Selected training checkpoint: 24500, around epoch 4.098.
- Full run: 25,250 updates and 4.2232908 epochs, then early stopping.
- Development loss: 5.5459647 initially, 2.1343496 for the selected adapter.
- LoRA: rank 8, alpha 16, dropout 0.05, query/value projections, 1,089,536 weights.
- The base weights are not bundled. `run.json` contains portable run metadata.

The tensor file is copied unchanged from `best-adapter`. The copied configuration
uses the canonical base model name instead of a machine-specific absolute path.
This adapter was fine-tuned for English-to-Luganda translation, not agricultural
Q&A. It is used experimentally with SALT reference context in the school demo.

Base attribution and license: [Qwen2.5-1.5B-Instruct, Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
Training data attribution: [Sunbird/salt, CC BY-SA 4.0](https://huggingface.co/datasets/Sunbird/salt).
