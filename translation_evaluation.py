"""Paired NLLB baseline/adapter translation evaluation and human-review exports."""

import argparse
import contextlib
import csv
import json
import random
import re
import time
from pathlib import Path

import translation as tr


def categories(text):
    words = text.split()
    result = []
    if len(words) <= 8:
        result.append("short")
    if len(words) >= 15:
        result.append("long_or_complex_candidate")
    if text.rstrip().endswith("?"):
        result.append("question")
    if re.search(r"\b(not|no|never|cannot|neither|without)\b|n['’]t\b", text, re.I):
        result.append("negation")
    if re.search(r"\b(if|because|although|while|which|that|when)\b", text, re.I):
        result.append("subordinate_clause_candidate")
    return result or ["other"]


def review_subset(data, limit):
    """Stable selection with candidate sentence-structure coverage; no score-based cherry-picking."""
    ordered = sorted(data, key=lambda row: (row["direction"], str(row["source_id"])))
    random.Random(tr.SEED).shuffle(ordered)
    if limit <= 0:
        return ordered
    chosen = []
    for tag in ("short", "long_or_complex_candidate", "question", "negation", "subordinate_clause_candidate"):
        candidate = next((row for row in ordered if tag in categories(row["source"]) and row not in chosen), None)
        if candidate is not None and len(chosen) < limit:
            chosen.append(candidate)
    chosen.extend(row for row in ordered if row not in chosen)
    return chosen[:limit]


def score_predictions(predictions):
    from sacrebleu.metrics import BLEU, CHRF
    scores = {}
    for direction in tr.LANGS:
        selected = [row for row in predictions if row["direction"] == direction]
        if not selected:
            continue
        hypotheses = [row["prediction"] for row in selected]
        references = [[row["target"] for row in selected]]
        bleu, chrf = BLEU(), CHRF(word_order=2)
        scores[direction] = {"examples": len(selected),
            "BLEU": bleu.corpus_score(hypotheses, references).score,
            "chrF++": chrf.corpus_score(hypotheses, references).score,
            "BLEU_signature": str(bleu.get_signature()), "chrF++_signature": str(chrf.get_signature())}
    return scores


def evaluation_arguments(parser):
    parser.add_argument("--adapter", type=Path, required=True,
                        help="A checkpoint directory, or run directory containing best.json")
    parser.add_argument("--data-dir", type=Path, default=tr.DATA)
    parser.add_argument("--audit", type=Path, help="Use the training run's leakage audit")
    parser.add_argument("--direction", choices=["eng-lug", "lug-eng", "both"], default="eng-lug")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates the complete audited split")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)


def compare(args):
    from transformers import DataCollatorForSeq2Seq
    from sacrebleu.metrics import CHRF
    from nllb_training import validation, versions
    from salt_audit import file_hash

    if args.limit < 0 or min(args.num_beams, args.max_length, args.batch_size) < 1:
        raise ValueError("Invalid evaluation settings")
    torch = tr.runtime(args.threads)
    device = tr.device_for(torch, args.device)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Evaluation output is not empty; choose a new directory")
    adapter = args.adapter.resolve()
    if (adapter / "best.json").exists():
        adapter = adapter / json.loads((adapter / "best.json").read_text())["checkpoint"]
    audit_path = args.audit or adapter.parents[1] / "audit.json"
    if not audit_path.exists():
        raise ValueError("Supply the training leakage audit with --audit")
    audit_report = json.loads(audit_path.read_text())
    training_manifest = json.loads((adapter / "run.json").read_text())
    if training_manifest.get("audit_sha256") and file_hash(audit_path) != training_manifest["audit_sha256"]:
        raise ValueError("Evaluation audit differs from the checkpoint's training audit")
    data_hash = file_hash(args.data_dir / f"{args.split}.jsonl")
    if data_hash != audit_report["hashes"][args.split]:
        raise ValueError("Evaluation data do not match the audited data")
    allowed = set(audit_report["kept_ids"][args.split])
    data = [row for row in tr.rows(args.split, args.direction, args.data_dir)
            if str(row["source_id"]) in allowed]
    selected = review_subset(data, args.limit)
    if not selected:
        raise ValueError("Evaluation selection is empty")
    tokenizer, model, revision = tr.load_model(adapter)
    model.to(device)
    model.config.use_cache = True
    encoded = [tr.encode(tokenizer, row, args.max_length) for row in selected]
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)
    results = {}
    output.mkdir(parents=True, exist_ok=True)
    for name in ("base", "adapter"):
        # Disable LoRA on the *same* pinned base to avoid loading two large models.
        context = model.disable_adapter() if name == "base" else contextlib.nullcontext()
        with context:
            measured = validation(model, encoded, collator, device, args.batch_size)
            predictions = []
            for index, row in enumerate(selected, 1):
                tick = time.perf_counter()
                hypothesis = tr.predict(tokenizer, model, row["source"], row["direction"],
                                        args.max_length, args.num_beams)
                predictions.append({**row, "prediction": hypothesis, "tags": categories(row["source"]),
                                    "generation_seconds": time.perf_counter() - tick})
                print(f"{name}: translated {index}/{len(selected)}", flush=True)
            results[name] = {"loss": measured, "scores": score_predictions(predictions),
                             "predictions": predictions}
    paired = []
    chrf = CHRF(word_order=2)
    for before, after in zip(results["base"]["predictions"], results["adapter"]["predictions"]):
        a = chrf.sentence_score(before["prediction"], [before["target"]]).score
        b = chrf.sentence_score(after["prediction"], [after["target"]]).score
        paired.append({"source_id": before["source_id"], "direction": before["direction"],
            "source": before["source"], "reference": before["target"],
            "base_prediction": before["prediction"], "adapter_prediction": after["prediction"],
            "base_sentence_chrF++": a, "adapter_sentence_chrF++": b, "chrF++_change": b - a,
            "automatic_result": "improved" if b > a else "regressed" if b < a else "unchanged",
            "tags": ", ".join(before["tags"]), "semantic_accuracy_0_to_4": "",
            "grammar_0_to_4": "", "naturalness_0_to_4": "", "critical_meaning_error": "",
            "reviewer": "", "review_notes": ""})
    deltas = {direction: {key: results["adapter"]["scores"][direction][key] - base_scores[key]
                          for key in ("BLEU", "chrF++")}
              for direction, base_scores in results["base"]["scores"].items()}
    report = {"base_model": tr.BASE, "base_revision": revision, "adapter": str(adapter),
        "split": args.split, "full_audited_split": len(selected) == len(data),
        "data_sha256": data_hash, "audit_sha256": file_hash(audit_path), "versions": versions(),
        "training_smoke_only": training_manifest.get("smoke_only", "unknown for historical adapters"),
        "generation": {"seed": tr.SEED, "num_beams": args.num_beams, "do_sample": False,
            "max_new_tokens": args.max_length, "forced_target_language": args.direction},
        "selection": [{"source_id": row["source_id"], "direction": row["direction"]} for row in selected],
        "results": results, "metric_changes": deltas, "paired_examples": paired,
        "limitations": "BLEU/chrF++ and perplexity do not establish fluency or semantic correctness. "
                        "Structure tags are heuristic candidates; have a Luganda speaker review them."}
    tr.save_json(output / "comparison.json", report)
    with (output / "review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    lines = ["# Paired translation review", "", f"Split: {args.split}; examples: {len(paired)}.",
             "", "Automatic changes are reference-similarity changes, not human quality judgments.", ""]
    for row in paired:
        lines.extend([f"## {row['source_id']} — {row['tags']}", "", f"Input: {row['source']}", "",
            f"Reference: {row['reference']}", "", f"Base: {row['base_prediction']}", "",
            f"Adapter: {row['adapter_prediction']}", "",
            f"Sentence chrF++ change: {row['chrF++_change']:+.2f}", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"base": results["base"]["scores"], "adapter": results["adapter"]["scores"],
                      "changes": deltas}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    evaluation_arguments(parser)
    compare(parser.parse_args())
