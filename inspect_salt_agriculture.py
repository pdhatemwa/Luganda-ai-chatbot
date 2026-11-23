"""Read-only agriculture-content screening of SALT train/dev translation pairs."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATTERNS = {
    "farming_general": r"\b(?:agricultur\w*|farm(?:er|ers|ing|land|s)?|smallholders?|agronom\w*|cultivat\w*|plantations?)\b",
    "crops_horticulture": r"\b(?:crops?|coffee|maize|cassava|bananas?|plantains?|matooke|beans?|peas|groundnuts?|peanuts?|eggplants?|tomato(?:es)?|sorghum|millet|wheat|rice|potatoes|sweet potatoes|mango(?:es)?|citrus|pineapples?|vegetables?|onions?|cabbages?|sugarcane|cotton|cocoa)\b",
    "livestock_poultry": r"\b(?:livestock|cattle|cows?|calves|bulls?|goats?|sheep|pigs?|piglets?|piggery|poultry|hens?|chickens?|broilers?|dairy|milking|animal husbandry|pastures?|fodder|silage|veterinar\w*|vets?)\b",
    "soil_water_inputs": r"\b(?:soils?|fertili[sz]ers?|manure|compost\w*|mulch\w*|irrigat\w*|seedlings?|seeds?|nurseries|seedbeds?|planting materials?)\b",
    "cultivation_harvest": r"\b(?:harvest\w*|weeding|plough\w*|plow\w*|sowing|pruning|intercrop\w*|crop rotation|crop spacing|tractors?|hoes?|tilling)\b",
    "crop_livestock_health": r"\b(?:pesticides?|insecticides?|herbicides?|fungicides?|aphids?|weevils?|armyworms?|crop diseases?|crop pests?|foot.and.mouth|swine fever|animal vaccination|cattle vaccination)\b",
    "aquaculture_apiculture": r"\b(?:aquacultur\w*|fish farms?|fish farming|fish ponds?|fishponds?|beekeep\w*|beehives?|apiar\w*)\b",
}
REGEX = {name: re.compile(pattern, re.I) for name, pattern in PATTERNS.items()}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scan(data_dir):
    records, summaries, hashes = [], {}, {}
    for split in ("train", "dev"):
        path = Path(data_dir) / f"{split}.jsonl"
        hashes[split] = digest(path)
        total, selected, topics, questions, ids = 0, 0, Counter(), 0, set()
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["direction"] != "eng-lug":
                continue
            if row["source_id"] in ids:
                raise ValueError("Duplicate source IDs would inflate the count")
            ids.add(row["source_id"])
            total += 1
            english = row["messages"][1]["content"].split("\n", 1)[1]
            luganda = row["messages"][2]["content"]
            matches = {name: sorted({m.group(0).casefold() for m in regex.finditer(english)})
                       for name, regex in REGEX.items()}
            matches = {name: terms for name, terms in matches.items() if terms}
            if not matches:
                continue
            selected += 1
            topics.update(matches.keys())
            is_question = english.rstrip().endswith("?")
            questions += is_question
            records.append({"split": split, "source_id": row["source_id"],
                "topics": "; ".join(matches), "matched_terms": json.dumps(matches, ensure_ascii=False),
                "english": english, "luganda_translation": luganda,
                "english_question": is_question, "verified_topic": "", "review_notes": ""})
        summaries[split] = {"unique_pairs_scanned": total, "keyword_candidates": selected,
            "candidate_percent": round(100 * selected / total, 2), "question_candidates": questions,
            "overlapping_topic_counts": dict(topics)}
        if hashes[split] != digest(path):
            raise ValueError("Source data changed during the read-only scan")
    return records, {"splits": summaries, "data_sha256": hashes,
        "test_split": "not opened or used", "method": "English keyword screening, one eng-lug row per source ID",
        "limitations": "Candidate counts are heuristic, not human-verified domain labels. "
                       "Food, wildlife or figurative uses can be false positives; implicit farming context can be missed.",
        "data_structure": "English sentence paired with its Luganda translation, not a question paired with its answer.",
        "patterns": PATTERNS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets/salt-luganda")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/salt-agriculture-audit")
    args = parser.parse_args()
    records, report = scan(args.data_dir)
    report["explicit_coffee_training_candidates"] = sum(
        row["split"] == "train" and bool(re.search(r"\bcoffee\b", row["english"], re.I)) for row in records)
    report["dataset_manifest"] = json.loads((args.data_dir / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (args.output / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ["# SALT agriculture content screening", "", report["method"], "", report["limitations"], "",
             "Test data were not opened. Original files and the running training job were not changed.", "",
             "## Candidate counts", ""]
    for split, stats in report["splits"].items():
        lines.append(f"- {split}: {stats['keyword_candidates']} candidates out of {stats['unique_pairs_scanned']} pairs "
                     f"({stats['candidate_percent']}%); {stats['question_candidates']} question translations.")
    examples = []
    for topic in PATTERNS:
        example = next((row for row in records if row["split"] == "train" and topic in row["topics"]
                        and row["source_id"] not in {r["source_id"] for r in examples}), None)
        if example:
            examples.append(example)
    question = next((row for row in records if row["split"] == "train" and row["english_question"]), None)
    if question:
        examples.append(question)
    lines += ["", "## Actual train examples (not endorsed agronomic recommendations)", ""]
    for row in examples:
        lines += [f"### Source {row['source_id']} — {row['topics']}", "",
                  f"English: {row['english']}", "", f"Luganda: {row['luganda_translation']}", ""]
    lines += ["## Interpretation", "", "Agricultural parallel text can support vocabulary and translation adaptation. "
        "A translated question is still a question, not its answer. Any derived agricultural Q&A must be "
        "grounded in the actual statements, reviewed for meaning and factual correctness, and kept in the original split. "
        "Do not infer diagnosis, pesticide dosage, local forecasts or complete crop instructions from topic membership.", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["splits"], indent=2))
    print(f"Report: {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
