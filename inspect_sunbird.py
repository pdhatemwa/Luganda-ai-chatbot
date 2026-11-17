from huggingface_hub import login
from datasets import load_dataset

login()  # Enter your Hugging Face token privately when prompted.

configs = [
    "multispeaker-lgg",
    "multispeaker-eng",
    "multispeaker-ach",
]

datasets_by_config = {}

for config in configs:
    dataset = load_dataset(
        "Sunbird/salt",
        config,
        streaming=True,
        token=True,
    )
    datasets_by_config[config] = dataset

    print(f"\n{config}")
    for split, examples in dataset.items():
        print("Split:", split)
        print("Features:", examples.features)
