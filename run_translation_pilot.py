"""Download the base, evaluate it, train a short pilot, and evaluate the adapter."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from translation import ROOT, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pilot-workflow")
    parser.add_argument("--eval-limit", type=int, default=16)
    parser.add_argument("--direction", choices=["eng-lug", "lug-eng", "both"], default="eng-lug")
    args = parser.parse_args()
    output = args.output.resolve()
    if (output / "baseline-dev.json").exists() or (output / "adapter").exists():
        raise ValueError("Existing pilot artifacts found. Choose a new --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    adapter = output / "adapter"
    command = [sys.executable, "-u", str(ROOT / "translation.py"), "--device", args.device]
    stages = [
        ("runtime_check", ["check"]),
        ("dataset_check_and_csv_export", ["data"]),
        ("download_base_model", ["download"]),
        ("baseline_dev_evaluation", ["evaluate", "--direction", args.direction, "--limit", str(args.eval_limit),
                                     "--output", str(output / "baseline-dev.json")]),
        ("pilot_training", ["train", "--direction", args.direction, "--samples", "100", "--steps", "10", "--output", str(adapter)]),
        ("adapter_dev_evaluation", ["evaluate", "--adapter", str(adapter), "--direction", args.direction, "--limit", str(args.eval_limit),
                                    "--output", str(output / "adapter-dev.json")]),
    ]
    status = {"pid": os.getpid(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "device": args.device, "completed_stages": [], "state": "running"}
    for name, arguments in stages:
        status["current_stage"] = name
        save_json(output / "status.json", status)
        print(f"\n=== {name} ===", flush=True)
        result = subprocess.run(command + arguments, cwd=ROOT)
        if result.returncode:
            status.update(state="failed", exit_code=result.returncode)
            save_json(output / "status.json", status)
            raise SystemExit(result.returncode)
        status["completed_stages"].append(name)
    baseline = json.loads((output / "baseline-dev.json").read_text())
    adapted = json.loads((output / "adapter-dev.json").read_text())
    keys = ("source_id", "direction", "source", "target")
    same_examples = [tuple(r[k] for k in keys) for r in baseline["predictions"]] == [
        tuple(r[k] for k in keys) for r in adapted["predictions"]]
    if (not same_examples or baseline["base_revision"] != adapted["base_revision"]
            or baseline["data_sha256"] != adapted["data_sha256"]):
        status.update(state="failed", error="Evaluation reports do not match")
        save_json(output / "status.json", status)
        raise ValueError(status["error"])
    comparison = {"note": "Small pilot only; full validation and final testing remain necessary.",
                  "directions": {}}
    for direction, before in baseline["scores"].items():
        after = adapted["scores"][direction]
        comparison["directions"][direction] = {"examples": before["examples"],
            "base_BLEU": before["BLEU"], "adapter_BLEU": after["BLEU"],
            "BLEU_change": after["BLEU"] - before["BLEU"],
            "base_chrF++": before["chrF++"], "adapter_chrF++": after["chrF++"],
            "chrF++_change": after["chrF++"] - before["chrF++"]}
    save_json(output / "comparison.json", comparison)
    status.update(state="complete", current_stage=None)
    save_json(output / "status.json", status)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
