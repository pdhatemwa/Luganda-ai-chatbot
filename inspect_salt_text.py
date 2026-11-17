"""Inspect SALT parallel text using the existing Hugging Face login."""

import json
from itertools import islice

from datasets import load_dataset


def main():
    dataset = load_dataset(
        "Sunbird/salt",
        "text-all",
        streaming=True,
        token=True,
    )
    for split, examples in dataset.items():
        print(f"\nSplit: {split}")
        print("Features:", examples.features)

    print("\nFirst three training examples:")
    for row in islice(dataset["train"], 3):
        print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
