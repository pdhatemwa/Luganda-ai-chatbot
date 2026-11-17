# Luganda AI Chatbot

Local experimentation with an African language chatbot and Sunbird AI's SALT dataset.

## Luganda coffee-farming assistant

The course project targets a conversational agricultural advice assistant for
coffee farmers in Masaka, powered by Qwen2.5-1.5B-Instruct with LoRA. See the
[project concept](docs/project-concept.md) and
[Qwen training guide](docs/qwen-local-training.md) for scope and workflow.

```sh
.venv/bin/python -m pip install -r requirements-qwen-training.txt
.venv/bin/python qwen_local.py check
.venv/bin/python qwen_local.py download
```

SALT English/Luganda pairs support language adaptation, but the advice task also
requires reviewed coffee-farming conversations. Generated adapters, model caches,
datasets, and evaluation reports stay local.

## Inspect the dataset

Create a Python virtual environment and install the dataset inspection dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inspect_sunbird.py
```

The script prompts for a Hugging Face token and streams the `multispeaker-lgg`,
`multispeaker-eng`, and `multispeaker-ach` configurations from
[Sunbird/salt](https://huggingface.co/datasets/Sunbird/salt), printing their splits
and feature schemas. Complete any required dataset access request on Hugging Face
before running it. Do not put tokens in source files.

Virtual environments, model weights, build products, downloaded datasets, and
generated artifacts stay local and are excluded from version control.
