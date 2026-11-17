"""Qwen2.5-1.5B local LoRA training and interactive inference."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 574


def read_rows(path):
    items = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if not items:
        raise ValueError(f"Empty JSONL file: {path}")
    groups = set()
    for item in items:
        messages = item.get("messages", [])
        if not item.get("group") or item["group"] in groups:
            raise ValueError("Each example needs a unique group ID within its split")
        groups.add(item["group"])
        if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError("Each row needs system/user/assistant messages")
        if any(not m.get("content", "").strip() for m in messages):
            raise ValueError("Message content cannot be empty")
    return items


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def runtime(args):
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; use --device cpu")
    return torch


def revision():
    from huggingface_hub import model_info
    path = ROOT / "outputs" / "qwen-base-revision.json"
    if path.exists():
        return json.loads(path.read_text())["revision"]
    value = model_info(BASE, token=False).sha
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": BASE, "revision": value}, indent=2) + "\n")
    return value


def download():
    from huggingface_hub import snapshot_download
    rev = revision()
    path = snapshot_download(BASE, revision=rev, token=False, max_workers=2,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"])
    print(f"Downloaded pinned base revision {rev}: {path}")


def load(adapter=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = revision()
    print(f"Loading {BASE} revision {rev} on CPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=rev, token=False)
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=rev,
        torch_dtype=torch.float32, use_safetensors=True, low_cpu_mem_usage=True,
        token=False)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model, rev


def answer(tokenizer, model, messages, max_new_tokens):
    import torch
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
    model.eval()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def encode(tokenizer, row, max_length):
    prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False,
                                           add_generation_prompt=True)
    full = tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                         add_generation_prompt=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if ids[:len(prompt_ids)] != prompt_ids or not full.startswith(prompt):
        raise ValueError("Chat template differs between prompt and full example")
    if len(ids) > max_length:
        raise ValueError(f"Example {row['group']} exceeds --max-length; curate it")
    labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]
    if not any(x != -100 for x in labels):
        raise ValueError("No assistant loss tokens")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq
    train_rows, dev_rows = read_rows(args.train), read_rows(args.dev)
    overlap = {r["group"] for r in train_rows} & {r["group"] for r in dev_rows}
    if overlap:
        raise ValueError(f"Train/dev scenario groups overlap: {sorted(overlap)[:5]}")
    if not 1 <= args.steps or args.accumulation < 1:
        raise ValueError("Steps and accumulation must be positive")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output is not empty: {output}")
    tokenizer, model, rev = load()
    device = torch.device(args.device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"))
    model.to(device)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    encoded = [encode(tokenizer, r, args.max_length) for r in train_rows]
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate)
    order = list(range(len(encoded)))
    random.Random(SEED).shuffle(order)
    cursor, logs = 0, []
    start = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses, tick = 0., time.perf_counter()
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
            losses += loss.item()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.)
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()
        log = {"step": step, "loss": losses / args.accumulation,
               "seconds": time.perf_counter() - tick}
        logs.append(log)
        print(json.dumps(log), flush=True)
    elapsed = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    run = {"base_model": BASE, "base_revision": rev, "device": str(device), "seed": SEED,
        "steps": args.steps, "gradient_accumulation": args.accumulation,
        "learning_rate": args.learning_rate, "max_length": args.max_length,
        "train_sha256": digest(args.train), "dev_sha256": digest(args.dev),
        "train_groups": [r["group"] for r in train_rows], "dev_groups": [r["group"] for r in dev_rows],
        "seconds": elapsed, "mean_seconds_per_step": elapsed / args.steps, "logs": logs}
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("download")
    t = sub.add_parser("train")
    t.add_argument("--train", required=True); t.add_argument("--dev", required=True)
    t.add_argument("--steps", type=int, default=10); t.add_argument("--accumulation", type=int, default=1)
    t.add_argument("--learning-rate", type=float, default=1e-4); t.add_argument("--max-length", type=int, default=1024)
    t.add_argument("--output", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--adapter"); e.add_argument("--data", required=True)
    e.add_argument("--output", required=True); e.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("chat")
    c.add_argument("--adapter", required=True); c.add_argument("--system", default=(
        "You are a cautious agricultural information assistant for coffee farmers in Masaka. "
        "Reply in clear Luganda. Ask follow-up questions when details matter. Do not invent "
        "pesticide doses or claim a definite diagnosis; recommend a local extension worker "
        for serious or uncertain cases."))
    c.add_argument("--max-new-tokens", type=int, default=300)
    args = p.parse_args()
    if args.command == "check":
        torch = runtime(args)
        x = torch.tensor([1., 2.], requires_grad=True); opt = torch.optim.AdamW([x])
        x.square().sum().backward(); opt.step()
        print(json.dumps({"torch": torch.__version__, "mps_available": torch.backends.mps.is_available(),
                          "device": args.device, "cpu_step": "passed"}, indent=2))
    elif args.command == "download":
        download()
    elif args.command == "train":
        runtime(args); train(args)
    elif args.command == "evaluate":
        import sacrebleu
        torch = runtime(args); data = read_rows(args.data)
        if args.limit:
            data = data[:args.limit]
        tok, model, rev = load(args.adapter); model.to(args.device)
        predictions = []
        for i, row in enumerate(data, 1):
            pred = answer(tok, model, row["messages"][:-1], 300)
            predictions.append({"group": row["group"], "source": row["messages"][1]["content"],
                                "reference": row["messages"][2]["content"], "prediction": pred})
            print(f"Evaluated {i}/{len(data)}", flush=True)
        report = {"base_model": BASE, "revision": rev, "adapter": args.adapter,
                  "data_sha256": digest(args.data), "predictions": predictions,
                  "note": "Automatic translation metrics supplement human agricultural safety review."}
        (Path(args.output)).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print("Saved predictions. Use a fluent Luganda speaker and agricultural reviewer for scoring.")
    else:
        runtime(args); tok, model, _ = load(args.adapter); model.to(args.device)
        messages = [{"role": "system", "content": args.system}]
        print("Type /quit to exit.")
        while True:
            try: question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt): break
            if question == "/quit": break
            if question:
                messages.append({"role": "user", "content": question})
                response = answer(tok, model, messages, args.max_new_tokens)
                messages.append({"role": "assistant", "content": response})
                print(f"Assistant: {response}")


if __name__ == "__main__":
    main()
