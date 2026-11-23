"""Local English/Luganda NLLB LoRA training, evaluation, and translation."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Keep large public model downloads inside the ignored project cache.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
# Intel macOS PyTorch 2.2 lacks some MPS generation operators (for example isin).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("USE_TF", "0")
DATA = ROOT / "datasets" / "salt-luganda"
BASE = "facebook/nllb-200-distilled-600M"
PINNED_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
LANGS = {"eng-lug": ("eng_Latn", "lug_Latn"), "lug-eng": ("lug_Latn", "eng_Latn")}
SEED = 42


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(split, direction="both", data_dir=None):
    result = []
    with (Path(data_dir or DATA) / f"{split}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row_direction = row["direction"]
            if row_direction not in LANGS:
                raise ValueError(f"Unknown direction: {row_direction}")
            if direction != "both" and row_direction != direction:
                continue
            messages = row["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError("Invalid message roles")
            source = messages[1]["content"].split("\n", 1)[1].strip()
            target = messages[2]["content"].strip()
            if not source or not target:
                raise ValueError("Empty source or target")
            result.append({"source_id": row["source_id"], "direction": row_direction,
                           "source": source, "target": target})
    if not result:
        raise ValueError(f"Empty split: {split}")
    return result


def subset(data, limit, seed=SEED):
    """Deterministic, balanced selection, independent of input row order."""
    if limit <= 0:
        return data
    chosen = []
    available = [direction for direction in LANGS if any(r["direction"] == direction for r in data)]
    for index, direction in enumerate(available):
        candidates = sorted((r for r in data if r["direction"] == direction),
                            key=lambda r: str(r["source_id"]))
        random.Random(seed).shuffle(candidates)
        count = limit // len(available) + (1 if index < limit % len(available) else 0)
        chosen.extend(candidates[:count])
    random.Random(seed).shuffle(chosen)
    return chosen


def check_data():
    splits = {split: rows(split) for split in ("train", "dev", "test")}
    ids = {split: {r["source_id"] for r in data} for split, data in splits.items()}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if ids[a] & ids[b]:
            raise ValueError(f"Sentence IDs overlap between {a} and {b}")
    for split, data in splits.items():
        print(f"{split}: {len(data)} examples; {len(ids[split])} sentence groups", flush=True)
        with (DATA / f"{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["source_id", "direction", "source", "target"])
            writer.writeheader()
            writer.writerows(data)
    print("Group separation verified. CSV exports saved alongside JSONL files.")


def runtime(threads):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    return torch


def device_for(torch, requested):
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available in this runtime; use --device cpu")
    return torch.device(requested)


def check_runtime(args):
    torch = runtime(args.threads)
    report = {name: importlib.metadata.version(name) for name in
              ("torch", "numpy", "transformers", "peft", "accelerate", "sacrebleu")}
    report["mps_built"] = torch.backends.mps.is_built()
    report["mps_available"] = torch.backends.mps.is_available()
    report["cuda_available"] = torch.cuda.is_available()
    # Exercise autograd, optimizer, and NumPy interoperability.
    x = torch.tensor([1., 2.], requires_grad=True)
    optimizer = torch.optim.AdamW([x], lr=0.01)
    x.square().sum().backward()
    optimizer.step()
    assert x.detach().numpy().shape == (2,)
    report["cpu_optimizer_check"] = "passed"
    report["training_device"] = args.device
    report["mps_cpu_fallback_enabled"] = os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
    save_json(ROOT / "outputs" / "runtime.json", report)
    print(json.dumps(report, indent=2))


def base_revision():
    pin = ROOT / "outputs" / "base-revision.json"
    if pin.exists():
        saved = json.loads(pin.read_text())
        if saved["model"] != BASE:
            raise ValueError("The pinned base manifest belongs to another model")
        return saved["revision"]
    save_json(pin, {"model": BASE, "revision": PINNED_REVISION})
    return PINNED_REVISION


def download():
    from huggingface_hub import snapshot_download
    revision = base_revision()
    path = snapshot_download(BASE, revision=revision, token=False, max_workers=2,
        allow_patterns=["config.json", "generation_config.json", "pytorch_model.bin",
                        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                        "sentencepiece.bpe.model", "README.md", "LICENSE*"])
    print(f"Pinned model downloaded: {path}", flush=True)


def load_model(adapter=None, trainable=False):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
    if adapter:
        adapter = Path(adapter)
        if (adapter / "best.json").exists():
            adapter = adapter / json.loads((adapter / "best.json").read_text())["checkpoint"]
        manifest = json.loads((Path(adapter) / "run.json").read_text())
        if manifest.get("base_model") != BASE:
            raise ValueError("This adapter is not an NLLB-600M adapter")
        revision = manifest["base_revision"]
    else:
        revision = base_revision()
    print(f"Loading {BASE} at {revision} on CPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revision, src_lang="eng_Latn",
                                             tgt_lang="lug_Latn", local_files_only=True,
                                             clean_up_tokenization_spaces=False)
    # This official checkpoint publishes .bin weights, not safetensors. Load only
    # tensors from the pinned upstream file, then save our own adapters as safetensors.
    config = AutoConfig.from_pretrained(BASE, revision=revision, local_files_only=True)
    weights = hf_hub_download(BASE, "pytorch_model.bin", revision=revision, local_files_only=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = AutoModelForSeq2SeqLM.from_config(config, torch_dtype=torch.float32)
    model.name_or_path = BASE
    model.load_state_dict(state)
    del state
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return tokenizer, model, revision


def encode(tokenizer, row, max_length):
    tokenizer.src_lang, tokenizer.tgt_lang = LANGS[row["direction"]]
    example = tokenizer(row["source"], text_target=row["target"])
    if max(len(example["input_ids"]), len(example["labels"])) > max_length:
        raise ValueError(f"Sentence {row['source_id']} exceeds {max_length} tokens. Increase --max-length.")
    return example


def train(args):
    """Use the monitored NLLB pipeline; retain the public Python entry point."""
    from nllb_training import train as monitored_train
    return monitored_train(args)


def predict(tokenizer, model, text, direction, max_length=256, num_beams=1):
    import torch
    if direction not in LANGS:
        raise ValueError("Choose eng-lug or lug-eng")
    tokenizer.src_lang, tokenizer.tgt_lang = LANGS[direction]
    target_id = tokenizer.convert_tokens_to_ids(LANGS[direction][1])
    if target_id is None or target_id == tokenizer.unk_token_id:
        raise ValueError("Tokenizer does not recognize the target language identifier")
    inputs = tokenizer(text, return_tensors="pt").to(next(model.parameters()).device)
    if inputs["input_ids"].shape[1] > max_length:
        raise ValueError(f"Input exceeds {max_length} tokens; translate a shorter sentence.")
    model.eval()
    with torch.inference_mode():
        tokens = model.generate(**inputs, forced_bos_token_id=target_id,
                                max_new_tokens=max_length, num_beams=num_beams, do_sample=False)
    return tokenizer.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def evaluate(args):
    torch = runtime(args.threads)
    from sacrebleu.metrics import BLEU, CHRF
    selected = subset(rows(args.split, direction=args.direction), args.limit)
    tokenizer, model, revision = load_model(args.adapter)
    model.to(device_for(torch, args.device))
    predictions = []
    for index, row in enumerate(selected, 1):
        start = time.perf_counter()
        hypothesis = predict(tokenizer, model, row["source"], row["direction"])
        predictions.append({**row, "prediction": hypothesis, "seconds": time.perf_counter() - start})
        print(f"Translated {index}/{len(selected)}", flush=True)
    scores = {}
    for direction in LANGS:
        group = [r for r in predictions if r["direction"] == direction]
        if not group:
            continue
        hypotheses = [r["prediction"] for r in group]
        references = [[r["target"] for r in group]]
        bleu, chrf = BLEU(), CHRF(word_order=2)
        scores[direction] = {"examples": len(group),
            "BLEU": bleu.corpus_score(hypotheses, references).score,
            "chrF++": chrf.corpus_score(hypotheses, references).score,
            "BLEU_signature": str(bleu.get_signature()), "chrF++_signature": str(chrf.get_signature()),
            "mean_seconds": sum(r["seconds"] for r in group) / len(group)}
    result = {"base_model": BASE, "base_revision": revision, "adapter": args.adapter,
              "split": args.split, "seed": SEED, "data_sha256": digest(DATA / f"{args.split}.jsonl"),
              "scores": scores, "predictions": predictions}
    save_json(args.output, result)
    print(json.dumps(scores, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("data")
    commands.add_parser("download")
    training = commands.add_parser("train")
    from nllb_training import training_arguments
    training_arguments(training)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--adapter")
    evaluation.add_argument("--direction", choices=["both", *LANGS], default="eng-lug")
    evaluation.add_argument("--split", choices=["dev", "test"], default="dev")
    evaluation.add_argument("--limit", type=int, default=16, help="0 evaluates the complete split")
    evaluation.add_argument("--output", required=True)
    translation = commands.add_parser("translate")
    translation.add_argument("--adapter")
    translation.add_argument("--direction", choices=list(LANGS), default="eng-lug")
    translation.add_argument("text")
    demo = commands.add_parser("demo")
    demo.add_argument("--adapter", required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "check":
        check_runtime(args)
    elif args.command == "data":
        check_data()
    elif args.command == "download":
        download()
    elif args.command == "train":
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "demo":
        torch = runtime(args.threads)
        tokenizer, model, _ = load_model(args.adapter)
        model.to(device_for(torch, args.device))
        direction = "eng-lug"
        print("Luganda–English translation demo. /eng-lug, /lug-eng, /quit switch direction or exit.")
        while True:
            try:
                text = input(f"{direction}> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text == "/quit":
                break
            if text.lstrip("/") in LANGS and text.startswith("/"):
                direction = text[1:]
            elif text:
                try:
                    print(predict(tokenizer, model, text, direction))
                except ValueError as error:
                    print(error)
    else:
        torch = runtime(args.threads)
        tokenizer, model, _ = load_model(args.adapter)
        model.to(device_for(torch, args.device))
        print(predict(tokenizer, model, args.text, args.direction))


if __name__ == "__main__":
    main()
