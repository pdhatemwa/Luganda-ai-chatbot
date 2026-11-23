"""Prepare SALT English/Luganda translation examples, without downloading audio."""

import json
import argparse
import re
import unicodedata
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi


OUTPUT = Path(__file__).resolve().parent / "datasets" / "salt-luganda"


def clean(value):
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise ValueError("Prepared data already exist. Use a new --output; original splits are never overwritten.")
    revision = HfApi().dataset_info("Sunbird/salt", token=True).sha
    dataset = load_dataset(
        "Sunbird/salt", "text-all", revision=revision, streaming=True, token=True
    )
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": "Sunbird/salt",
        "config": "text-all",
        "revision": revision,
        "task": "English/Luganda translation in both directions",
        "split_priority": ["test", "dev", "train"],
        "splits": {},
    }
    seen_ids, seen_english, seen_luganda = set(), set(), set()
    # Reserve evaluation sentences first. Never move them into training.
    for split in ("test", "dev", "train"):
        stats = {"source_rows": 0, "missing_text": 0, "overlap_or_duplicate": 0,
                 "kept_pairs": 0, "examples": 0}
        destination = output / f"{split}.jsonl"
        with destination.open("w", encoding="utf-8") as handle:
            for row in dataset[split]:
                stats["source_rows"] += 1
                english_source = clean(row.get("eng_source_text"))
                english_target = clean(row.get("eng_target_text"))
                luganda = clean(row.get("lug_text"))
                if not english_source or not english_target or not luganda:
                    stats["missing_text"] += 1
                    continue
                row_id = row["id"]
                english_keys = {english_source.casefold(), english_target.casefold()}
                luganda_key = luganda.casefold()
                if (row_id in seen_ids or english_keys & seen_english
                        or luganda_key in seen_luganda):
                    stats["overlap_or_duplicate"] += 1
                    continue
                seen_ids.add(row_id)
                seen_english.update(english_keys)
                seen_luganda.add(luganda_key)
                directions = (
                    ("eng-lug", "English", "Luganda", english_source, luganda),
                    ("lug-eng", "Luganda", "English", luganda, english_target),
                )
                for direction, source_lang, target_lang, source, target in directions:
                    example = {
                        "group": f"salt-{row_id}",
                        "source_id": row_id,
                        "direction": direction,
                        "messages": [
                            {"role": "system", "content": "You are a translator. Return only the translation."},
                            {"role": "user", "content": f"Translate from {source_lang} to {target_lang}:\n{source}"},
                            {"role": "assistant", "content": target},
                        ],
                    }
                    handle.write(json.dumps(example, ensure_ascii=False) + "\n")
                    stats["examples"] += 1
                stats["kept_pairs"] += 1
        if not stats["kept_pairs"]:
            raise ValueError(f"No usable examples in {split}; inspect the data before training.")
        summary["splits"][split] = stats
        print(f"{split}: {json.dumps(stats)}", flush=True)
    (output / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nPrepared files: {output}")
    print("Preparation complete. No model training has been started.")


if __name__ == "__main__":
    main()
