# Luganda AI Chatbot

Local experimentation with an African language chatbot and Sunbird AI's SALT dataset.

## Inspect the dataset

Create a Python virtual environment and install the dataset inspection dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install datasets huggingface_hub
python inspect_sunbird.py
```

The script prompts for a Hugging Face token and streams the `multispeaker-lgg`,
`multispeaker-eng`, and `multispeaker-ach` configurations from
[Sunbird/salt](https://huggingface.co/datasets/Sunbird/salt), printing their splits
and feature schemas. Complete any required dataset access request on Hugging Face
before running it. Do not put tokens in source files.

## Existing model tools

`local-tool/local-ai/` contains the existing Qwen2.5 local inference tools,
synthetic training examples, evaluation scripts, and a Colab LoRA training template.
See its [README](local-tool/local-ai/README.md) for details. Those tools were copied
from an earlier Zeus/Coinz project, so some instructions still reference that
project's paths. Local training on SALT has not been implemented or run.

Virtual environments, model weights, build products, downloaded datasets, and
generated artifacts stay local and are excluded from version control.
