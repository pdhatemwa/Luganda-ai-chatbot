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
DATA = ROOT / "datasets" / "salt-luganda"
BASE = "facebook/nllb-200-distilled-600M"
LANGS = {"eng-lug": ("eng_Latn", "lug_Latn"), "lug-eng": ("lug_Latn", "eng_Latn")}
SEED = 42


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(split):
    result = []
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            direction = row["direction"]
            if direction not in LANGS:
                raise ValueError(f"Unknown direction: {direction}")
            messages = row["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError("Invalid message roles")
            source = messages[1]["content"].split("\n", 1)[1].strip()
            target = messages[2]["content"].strip()
            if not source or not target:
                raise ValueError("Empty source or target")
            result.append({"source_id": row["source_id"], "direction": direction,
                           "source": source, "target": target})
    if not result:
        raise ValueError(f"Empty split: {split}")
    return result


def subset(data, limit):
    """Deterministic, balanced selection, independent of input row order."""
    if limit <= 0:
        return data
    chosen = []
    for index, direction in enumerate(LANGS):
        candidates = [r for r in data if r["direction"] == direction]
        random.Random(SEED).shuffle(candidates)
        count = limit // 2 + (1 if index == 0 and limit % 2 else 0)
        chosen.extend(candidates[:count])
    random.Random(SEED).shuffle(chosen)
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
    from huggingface_hub import model_info
    pin = ROOT / "outputs" / "base-revision.json"
    if pin.exists():
        return json.loads(pin.read_text())["revision"]
    revision = model_info(BASE, token=False).sha
    save_json(pin, {"model": BASE, "revision": revision})
    return revision


def download():
    from huggingface_hub import snapshot_download
    revision = base_revision()
    path = snapshot_download(BASE, revision=revision, token=False, max_workers=2,
        allow_patterns=["config.json", "generation_config.json", "pytorch_model.bin",
                        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                        "sentencepiece.bpe.model", "README.md", "LICENSE*"])
    print(f"Pinned model downloaded: {path}", flush=True)


def load_model(adapter=None):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
    if adapter:
        manifest = json.loads((Path(adapter) / "run.json").read_text())
        revision = manifest["base_revision"]
    else:
        revision = base_revision()
    print(f"Loading {BASE} at {revision} on CPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revision, src_lang="eng_Latn",
                                             tgt_lang="lug_Latn")
    # This official checkpoint publishes .bin weights, not safetensors. Load only
    # tensors from the pinned upstream file, then save our own adapters as safetensors.
    config = AutoConfig.from_pretrained(BASE, revision=revision)
    weights = hf_hub_download(BASE, "pytorch_model.bin", revision=revision)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = AutoModelForSeq2SeqLM.from_config(config, torch_dtype=torch.float32)
    model.name_or_path = BASE
    model.load_state_dict(state)
    del state
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model, revision


def encode(tokenizer, row, max_length):
    tokenizer.src_lang, tokenizer.tgt_lang = LANGS[row["direction"]]
    example = tokenizer(row["source"], text_target=row["target"])
    if max(len(example["input_ids"]), len(example["labels"])) > max_length:
        raise ValueError(f"Sentence {row['source_id']} exceeds {max_length} tokens. Increase --max-length.")
    return example


def train(args):
    torch = runtime(args.threads)
    device = device_for(torch, args.device)
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import DataCollatorForSeq2Seq
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Choose a new --output.")
    if args.steps < 1 or args.accumulation < 1:
        raise ValueError("Steps and accumulation must be positive")
    # Check all split groups before training, without using test text for tuning.
    check_data()
    all_training = rows("train")
    training = subset(all_training, args.samples)
    tokenizer, model, revision = load_model()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, revision=revision,
        r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
    model.to(device)
    model.print_trainable_parameters()
    encoded = [encode(tokenizer, row, args.max_length) for row in training]
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    model.train()
    order = list(range(len(encoded)))
    random.Random(SEED).shuffle(order)
    cursor = 0
    logs = []
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.
        step_start = time.perf_counter()
        for _ in range(args.accumulation):
            if cursor == len(order):
                random.Random(SEED + step).shuffle(order)
                cursor = 0
            batch = {k: v.to(device) for k, v in collator([encoded[order[cursor]]]).items()}
            cursor += 1
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            (loss / args.accumulation).backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.)
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()
        log = {"step": step, "loss": loss_sum / args.accumulation,
               "seconds": time.perf_counter() - step_start}
        logs.append(log)
        print(json.dumps(log), flush=True)
    elapsed = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    run = {"base_model": BASE, "base_revision": revision, "seed": SEED, "device": str(device),
           "steps": args.steps, "gradient_accumulation": args.accumulation,
           "learning_rate": args.learning_rate, "max_length": args.max_length,
           "training_examples_available": len(training), "seconds": elapsed,
           "mean_seconds_per_step": elapsed / args.steps,
           "estimated_seconds_per_epoch": elapsed / args.steps * math.ceil(len(training) / args.accumulation),
           "estimated_seconds_full_dataset_epoch": elapsed / args.steps * math.ceil(len(all_training) / args.accumulation),
           "train_sha256": digest(DATA / "train.jsonl"),
           "dataset_manifest": json.loads((DATA / "manifest.json").read_text()),
           "selected_examples": [{"source_id": r["source_id"], "direction": r["direction"]} for r in training],
           "logs": logs,
           "versions": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft")}}
    save_json(output / "run.json", run)
    print(f"Saved adapter to {output}. This run does not prove improved translation quality.", flush=True)


def predict(tokenizer, model, text, direction, max_length=256):
    import torch
    if direction not in LANGS:
        raise ValueError("Choose eng-lug or lug-eng")
    tokenizer.src_lang, tokenizer.tgt_lang = LANGS[direction]
    inputs = tokenizer(text, return_tensors="pt").to(next(model.parameters()).device)
    if inputs["input_ids"].shape[1] > max_length:
        raise ValueError(f"Input exceeds {max_length} tokens; translate a shorter sentence.")
    model.eval()
    with torch.inference_mode():
        tokens = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(LANGS[direction][1]),
                                max_new_tokens=max_length, num_beams=1, do_sample=False)
    return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]


def evaluate(args):
    torch = runtime(args.threads)
    from sacrebleu.metrics import BLEU, CHRF
    selected = subset(rows(args.split), args.limit)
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
    training.add_argument("--steps", type=int, default=10)
    training.add_argument("--samples", type=int, default=100, help="0 uses all training examples")
    training.add_argument("--accumulation", type=int, default=1)
    training.add_argument("--learning-rate", type=float, default=1e-4)
    training.add_argument("--max-length", type=int, default=256)
    training.add_argument("--output", default="outputs/nllb-pilot")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--adapter")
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
