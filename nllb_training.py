"""Token-weighted NLLB LoRA training, immutable checkpoints, and paired evaluation."""

import argparse
import contextlib
import csv
import dataclasses
import datetime as dt
import fcntl
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import time
import uuid
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache/matplotlib"))

import translation as tr
from salt_audit import audit, file_hash


@dataclasses.dataclass
class EarlyStopping:
    patience: int = 5
    min_delta: float = 0.01
    best_loss: float = math.inf
    meaningful_best: float = math.inf
    bad_checks: int = 0

    def observe(self, loss):
        if not math.isfinite(loss):
            raise ValueError("Validation loss must be finite")
        best = loss < self.best_loss
        if best:
            self.best_loss = loss
        meaningful = loss < self.meaningful_best and self.meaningful_best - loss >= self.min_delta
        if meaningful:
            self.meaningful_best, self.bad_checks = loss, 0
        else:
            self.bad_checks += 1
        return best, meaningful, self.bad_checks >= self.patience


def resources():
    result = {}
    try:
        import psutil
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        result.update(available_memory_bytes=vm.available, total_memory_bytes=vm.total,
                      memory_used_percent=vm.percent, swap_used_bytes=swap.used)
        result["rss_bytes"] = psutil.Process().memory_info().rss
    except (ImportError, OSError):
        result["memory_measurement"] = "some OS memory queries unavailable (for example sandbox restrictions)"
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_rss_bytes"] = peak if platform.system() == "Darwin" else peak * 1024
    return result


def versions():
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "machine": platform.machine(), "logical_cpus": os.cpu_count()}
    for name in ("torch", "transformers", "peft", "numpy", "sacrebleu", "psutil", "matplotlib"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def source_hashes():
    return {name: file_hash(tr.ROOT / name) for name in (
        "translation.py", "nllb_training.py", "salt_audit.py", "translation_evaluation.py")}


def append_event(output, kind, state, **metrics):
    record = {"event": kind, "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "global_step": state["global_step"], "epoch": state["fractional_epoch"],
              "examples_processed": state["examples_processed"],
              "target_tokens_processed": state["target_tokens_processed"],
              "elapsed_seconds": state["elapsed_seconds"], **metrics}
    with (Path(output) / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()
    print(json.dumps(record, allow_nan=False), flush=True)
    return record


def batches(encoded, indices, batch_size, collator):
    for start in range(0, len(indices), batch_size):
        yield collator([encoded[index] for index in indices[start:start + batch_size]])


def token_count(labels):
    return int(labels.ne(-100).sum().item())


def validation(model, encoded, collator, device, batch_size=1):
    """Sum negative log-likelihood over *tokens*, with no parameter/gradient updates."""
    import torch
    was_training = model.training
    total_nll, total_tokens = 0.0, 0
    start = time.perf_counter()
    model.eval()
    try:
        with torch.inference_mode():
            for batch in batches(encoded, list(range(len(encoded))), batch_size, collator):
                count = token_count(batch["labels"])
                if count == 0:
                    raise ValueError("Validation batch contains no target tokens")
                batch = {key: value.to(device) for key, value in batch.items()}
                mean_loss = model(**batch, use_cache=False).loss
                if not torch.isfinite(mean_loss):
                    raise ValueError("Non-finite validation loss")
                total_nll += float(mean_loss.item()) * count
                total_tokens += count
    finally:
        model.train(was_training)
    if not total_tokens:
        raise ValueError("Validation set is empty")
    loss = total_nll / total_tokens
    return {"validation_loss": loss, "perplexity": math.exp(loss) if loss < 700 else None,
            "negative_log_likelihood_sum": total_nll, "target_tokens": total_tokens,
            "examples": len(encoded), "seconds": time.perf_counter() - start}


def valid_checkpoint(path):
    path = Path(path)
    try:
        marker = json.loads((path / "complete.json").read_text())
        required = {"training-state.pt", "adapter_model.safetensors", "run.json"}
        return required <= set(marker["hashes"]) and all((path / name).is_file()
            and file_hash(path / name) == value for name, value in marker["hashes"].items())
    except (OSError, ValueError, KeyError):
        return False


def latest_checkpoint(output):
    candidates = sorted((Path(output) / "checkpoints").glob("step-*"), reverse=True)
    return next((path for path in candidates if valid_checkpoint(path)), None)


def save_checkpoint(output, model, tokenizer, optimizer, scheduler, state, stopper, manifest, best=False):
    """Publish a complete immutable directory, then atomically update pointers."""
    import torch
    import numpy as np
    root = Path(output) / "checkpoints"
    root.mkdir(exist_ok=True)
    name = f"step-{state['global_step']:09d}"
    final = root / name
    if final.exists():
        raise ValueError(f"Refusing to overwrite checkpoint {final}")
    temporary = root / f".{name}-{uuid.uuid4().hex}.partial"
    temporary.mkdir()
    (temporary / "source").mkdir()
    for filename, expected in manifest["source_files_sha256"].items():
        source = tr.ROOT / filename
        if file_hash(source) != expected:
            raise ValueError("Training source changed during the run; refusing an irreproducible checkpoint")
        shutil.copy2(source, temporary / "source" / filename)
    # The vocabulary/embeddings are frozen and never resized. Avoid PEFT 0.12's
    # automatic online base-config lookup on every adapter save.
    model.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(temporary)
    tr.save_json(temporary / "run.json", manifest)
    rng = np.random.get_state()
    saved = {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "progress": state, "early_stopping": dataclasses.asdict(stopper),
             "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
             "numpy_rng": [rng[0], rng[1].tolist(), rng[2], rng[3], rng[4]]}
    if next(model.parameters()).device.type == "mps" and hasattr(torch.mps, "get_rng_state"):
        saved["mps_rng"] = torch.mps.get_rng_state()
    torch.save(saved, temporary / "training-state.pt")
    hashes = {str(path.relative_to(temporary)): file_hash(path)
              for path in temporary.rglob("*") if path.is_file()}
    tr.save_json(temporary / "complete.json", {"hashes": hashes,
        "selection_loss": stopper.best_loss if best else None, "global_step": state["global_step"]})
    temporary.rename(final)
    pointer = {"checkpoint": str(final.relative_to(output)), "global_step": state["global_step"],
               "validation_loss": stopper.best_loss if best else None}
    tr.save_json(Path(output) / "latest.json", pointer)
    if best:
        tr.save_json(Path(output) / "best.json", pointer)
    return final


def recover_pointers(output, checkpoint, stopper):
    """Recover a crash between publishing an immutable snapshot and its pointers."""
    candidates = []
    step = int(checkpoint.name.split("-")[-1])
    for path in (Path(output) / "checkpoints").glob("step-*"):
        try:
            marker = json.loads((path / "complete.json").read_text())
            if marker.get("selection_loss") is not None and marker["global_step"] <= step:
                candidates.append((marker["selection_loss"], marker["global_step"], path))
        except (OSError, ValueError, KeyError):
            continue
    best = next(((loss, number, path) for loss, number, path in sorted(candidates)
                 if valid_checkpoint(path)), None)
    if best is None or best[0] != stopper.best_loss:
        raise ValueError("The checkpoint's best validation state has no intact matching adapter")
    loss, number, path = best
    tr.save_json(Path(output) / "best.json", {"checkpoint": str(path.relative_to(output)),
        "global_step": number, "validation_loss": loss})
    tr.save_json(Path(output) / "latest.json", {"checkpoint": str(checkpoint.relative_to(output)),
        "global_step": step, "validation_loss": None})


def restore_training(path, model, optimizer, scheduler, device):
    import torch
    import numpy as np
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    if not valid_checkpoint(path):
        raise ValueError("Checkpoint is incomplete or its file hashes do not match")
    saved = torch.load(Path(path) / "training-state.pt", map_location="cpu", weights_only=True)
    set_peft_model_state_dict(model, load_file(str(Path(path) / "adapter_model.safetensors")))
    optimizer.load_state_dict(saved["optimizer"])
    # Optimizer tensors must follow parameters when resuming an accelerated run.
    for values in optimizer.state.values():
        for key, value in values.items():
            if isinstance(value, torch.Tensor) and key != "step":
                values[key] = value.to(device)
    scheduler.load_state_dict(saved["scheduler"])
    random.setstate(saved["python_rng"])
    rng = saved["numpy_rng"]
    np.random.set_state((rng[0], np.array(rng[1], dtype="uint32"), rng[2], rng[3], rng[4]))
    torch.set_rng_state(saved["torch_rng"])
    if "mps_rng" in saved:
        torch.mps.set_rng_state(saved["mps_rng"])
    return saved["progress"], EarlyStopping(**saved["early_stopping"])


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    train_points, dev_points = {}, {}
    for line in (output / "events.jsonl").read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        step = record["global_step"]
        if record["event"] == "resume":
            train_points = {k: v for k, v in train_points.items() if k <= step}
            dev_points = {k: v for k, v in dev_points.items() if k <= step}
        if record["event"] == "train":
            train_points[step] = record["training_loss"]
        if record["event"] == "validation":
            dev_points[step] = record["validation_loss"]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    if train_points:
        ax.plot(*zip(*sorted(train_points.items())), color="#2563eb", label="Training (token-weighted windows)")
    if dev_points:
        # Actual points only: no interpolation or smoothing between validations.
        ax.scatter(*zip(*sorted(dev_points.items())), color="#d65a15", s=35,
                   label="Development (measured evaluations)", zorder=3)
    ax.set(xlabel="Optimizer update (global step)\nTraining line joins observed window means; validation markers are measured points.", ylabel="Target-token cross-entropy",
           title="NLLB-600M LoRA: English/Luganda translation")
    ax.grid(alpha=0.2)
    ax.legend()
    temporary = output / "loss.partial.png"
    fig.savefig(temporary, dpi=160)
    plt.close(fig)
    temporary.replace(output / "loss.png")
    tr.save_json(output / "plot-data.json", {"events_sha256": file_hash(output / "events.jsonl"),
        "training": sorted(train_points.items()), "validation": sorted(dev_points.items()),
        "display": "Training line connects observed window means; validation scatter only. No smoothing or forecasts."})


def training_arguments(parser):
    parser.add_argument("--data-dir", type=Path, default=tr.DATA)
    parser.add_argument("--direction", choices=["eng-lug", "lug-eng", "both"], default="eng-lug")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=4)
    frequency = parser.add_mutually_exclusive_group()
    frequency.add_argument("--eval-steps", type=int)
    frequency.add_argument("--eval-fraction", type=float, help="Approximate fraction of an epoch between checks")
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=tr.SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reviewed-groups", type=Path, help="Optional source-ID → reviewed scenario-group JSON")
    parser.add_argument("--steps", "--max-steps", dest="max_steps", type=int, default=0,
                        help="Optional short smoke-test cap; 0 uses epochs and early stopping")
    parser.add_argument("--samples", type=int, default=0, help="0 uses the complete audited training split")
    parser.add_argument("--smoke-dev-limit", type=int, default=0,
                        help="Only for a capped <=10-step smoke test; never a quality assessment")


def train(args):
    import numpy as np
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import DataCollatorForSeq2Seq
    for key in ("epochs", "batch_size", "accumulation", "save_steps", "log_steps", "patience", "max_length"):
        if getattr(args, key) < 1:
            raise ValueError(f"{key} must be positive")
    if (args.min_delta < 0 or args.learning_rate <= 0 or args.warmup_steps < 0
            or args.samples < 0 or args.max_steps < 0 or args.smoke_dev_limit < 0
            or (args.eval_steps is not None and args.eval_steps < 1)
            or (args.eval_fraction is not None and not 0 < args.eval_fraction <= 1)):
        raise ValueError("Invalid training settings")
    if args.smoke_dev_limit and not (0 < args.max_steps <= 10 and 0 < args.samples <= 100):
        raise ValueError("Partial dev evaluation is restricted to explicitly capped small smoke tests")
    output = args.output.resolve()
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError("Output is not empty; choose a new directory or use --resume")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process holds this run's lock")
        _train_locked(args, output, np, torch, LoraConfig, TaskType, get_peft_model, DataCollatorForSeq2Seq)


def _train_locked(args, output, np, torch, LoraConfig, TaskType, get_peft_model, Collator):
    torch = tr.runtime(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = tr.device_for(torch, args.device)
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key not in ("resume", "command", "output")}
    audit_path = output / "audit.json"
    if args.resume:
        if (output / "summary.json").exists():
            raise ValueError("Run already completed; use its best checkpoint")
        original = json.loads((output / "manifest.json").read_text())
        if settings != original["settings"]:
            raise ValueError("Resume settings changed; use the original command plus --resume")
        report = json.loads(audit_path.read_text())
        for split, expected in report["hashes"].items():
            if file_hash(args.data_dir / f"{split}.jsonl") != expected:
                raise ValueError(f"{split} data changed since checkpoint creation")
        if args.reviewed_groups and file_hash(args.reviewed_groups) != report["reviewed_groups_sha256"]:
            raise ValueError("Reviewed scenario groups changed")
        checkpoint = latest_checkpoint(output)
        if checkpoint is None:
            raise ValueError("No complete, hash-verified checkpoint exists")
    else:
        report = audit(args.data_dir, args.reviewed_groups)
        tr.save_json(audit_path, report)
        checkpoint = None
    selected = {}
    for split in ("train", "dev"):
        allowed = set(report["kept_ids"][split])
        selected[split] = [row for row in tr.rows(split, args.direction, args.data_dir)
                           if str(row["source_id"]) in allowed]
    selected["train"] = tr.subset(selected["train"], args.samples, seed=args.seed)
    if args.smoke_dev_limit:
        selected["dev"] = tr.subset(selected["dev"], args.smoke_dev_limit)
    if not selected["train"] or not selected["dev"]:
        raise ValueError("Audit/direction selection left an empty train or development set")
    tokenizer, model, revision = tr.load_model()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,
        revision=revision, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
    model.to(device)
    encoded = {split: [tr.encode(tokenizer, row, args.max_length) for row in data]
               for split, data in selected.items()}
    steps_per_epoch = math.ceil(len(encoded["train"]) / (args.batch_size * args.accumulation))
    eval_steps = args.eval_steps or (max(1, math.ceil(steps_per_epoch * args.eval_fraction))
                                   if args.eval_fraction else 250)
    manifest = {"base_model": tr.BASE, "base_revision": revision, "settings": settings,
        "versions": versions(), "device": str(device), "resources_at_start": resources(),
        "source_files_sha256": source_hashes(), "audit_sha256": file_hash(audit_path),
        "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(),
        "selected_ids": {split: [{"source_id": row["source_id"], "direction": row["direction"]}
                                  for row in data] for split, data in selected.items()},
        "dataset_hashes": report["hashes"], "dataset_manifest": json.loads(
            (args.data_dir / "manifest.json").read_text()) if (args.data_dir / "manifest.json").exists() else None,
        "train_examples": len(encoded["train"]), "dev_examples": len(encoded["dev"]),
        "full_audited_dev": args.smoke_dev_limit == 0, "smoke_only": bool(args.samples or args.max_steps),
        "eval_steps": eval_steps, "steps_per_epoch": steps_per_epoch,
        "loss": "sum(target-token negative log likelihood) / count(non-padding target tokens)",
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8,
                      "weight_decay": 0.01, "max_grad_norm": 1.0},
        "lora": {"rank": 8, "alpha": 16, "dropout": 0.05, "targets": ["q_proj", "v_proj"]},
        "scheduler": "linear warmup to learning_rate, then constant",
        "parameters": {"total": sum(p.numel() for p in model.parameters()),
                       "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}}
    if checkpoint:
        if (revision != original["base_revision"] or versions() != original["versions"]
                or source_hashes() != original["source_files_sha256"]
                or file_hash(audit_path) != original["audit_sha256"]):
            raise ValueError("Base revision, source code, audit, or software changed; exact resume is not supported")
        manifest = original
    else:
        tr.save_json(output / "manifest.json", manifest)
    collator = Collator(tokenizer, model=model, label_pad_token_id=-100)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step: min(1.0, (step + 1) / max(1, args.warmup_steps)))
    state = {"global_step": 0, "epoch_index": 0, "cursor": 0, "fractional_epoch": 0.0,
        "examples_processed": 0, "target_tokens_processed": 0, "source_tokens_processed": 0,
        "elapsed_seconds": 0.0, "train_seconds": 0.0, "validation_seconds": 0.0,
        "validation_checks": 0, "window_nll": 0.0, "window_tokens": 0}
    stopper = EarlyStopping(args.patience, args.min_delta)
    start = time.perf_counter()
    elapsed_before = 0.0

    def elapsed():
        state["elapsed_seconds"] = elapsed_before + time.perf_counter() - start

    def check_validation():
        metrics = validation(model, encoded["dev"], collator, device, args.batch_size)
        state["validation_seconds"] += metrics["seconds"]
        state["validation_checks"] += 1
        best, meaningful, stop = stopper.observe(metrics["validation_loss"])
        elapsed()
        append_event(output, "validation", state, **metrics, meaningful_improvement=meaningful,
            best_loss=stopper.best_loss, patience_used=stopper.bad_checks, resources=resources())
        save_checkpoint(output, model, tokenizer, optimizer, scheduler, state, stopper, manifest, best=best)
        plot(output)
        return stop

    if checkpoint:
        state, stopper = restore_training(checkpoint, model, optimizer, scheduler, device)
        recover_pointers(output, checkpoint, stopper)
        elapsed_before = state["elapsed_seconds"]
        start = time.perf_counter()
        append_event(output, "resume", state, checkpoint=str(checkpoint))
    else:
        check_validation()  # Baseline checkpoint is recoverable and participates in best selection.
    stop = stopper.bad_checks >= stopper.patience
    try:
        while state["epoch_index"] < args.epochs and not stop:
            order = list(range(len(encoded["train"])))
            random.Random(args.seed + state["epoch_index"]).shuffle(order)
            while state["cursor"] < len(order) and not stop:
                if args.max_steps and state["global_step"] >= args.max_steps:
                    stop = True
                    break
                tick = time.perf_counter()
                indices = order[state["cursor"]:state["cursor"] + args.batch_size * args.accumulation]
                tokens = sum(sum(label != -100 for label in encoded["train"][i]["labels"]) for i in indices)
                if not tokens:
                    raise ValueError("Training window has no target tokens")
                optimizer.zero_grad(set_to_none=True)
                model.train()
                nll = 0.0
                lr_used = optimizer.param_groups[0]["lr"]
                for batch in batches(encoded["train"], indices, args.batch_size, collator):
                    count = token_count(batch["labels"])
                    batch = {key: value.to(device) for key, value in batch.items()}
                    loss = model(**batch).loss
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite training loss")
                    (loss * (count / tokens)).backward()
                    nll += loss.item() * count
                grad_norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0,
                                                          error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                if device.type == "mps":
                    torch.mps.synchronize()
                seconds = time.perf_counter() - tick
                state["global_step"] += 1
                state["cursor"] += len(indices)
                state["examples_processed"] += len(indices)
                state["target_tokens_processed"] += tokens
                state["source_tokens_processed"] += sum(len(encoded["train"][i]["input_ids"]) for i in indices)
                state["train_seconds"] += seconds
                state["fractional_epoch"] = state["epoch_index"] + state["cursor"] / len(order)
                state["window_nll"] += nll
                state["window_tokens"] += tokens
                end_epoch = state["cursor"] == len(order)
                end_budget = bool(args.max_steps and state["global_step"] >= args.max_steps)
                if state["global_step"] % args.log_steps == 0 or end_epoch or end_budget:
                    elapsed()
                    rate = state["examples_processed"] / state["train_seconds"]
                    epoch_train = len(order) / rate
                    validation_mean = state["validation_seconds"] / state["validation_checks"]
                    epoch_total = epoch_train + math.ceil(steps_per_epoch / eval_steps) * validation_mean
                    remaining_examples = max(0, args.epochs * len(order) - state["examples_processed"])
                    remaining_updates = math.ceil(remaining_examples / (args.batch_size * args.accumulation))
                    append_event(output, "train", state, training_loss=state["window_nll"] / state["window_tokens"],
                        window_target_tokens=state["window_tokens"], learning_rate=lr_used,
                        grad_norm_before_clipping=float(grad_norm), seconds_per_optimizer_step=seconds,
                        mean_seconds_per_optimizer_step=state["train_seconds"] / state["global_step"],
                        examples_per_second=rate,
                        tokens_per_second=(state["source_tokens_processed"] + state["target_tokens_processed"]) / state["train_seconds"],
                        tokens_definition="non-padding source + target tokens",
                        estimated_epoch_seconds=epoch_total,
                        remaining_max_epoch_budget_seconds=remaining_examples / rate + math.ceil(remaining_updates / eval_steps) * validation_mean,
                        eta_note="upper epoch-budget estimate at current speed; convergence time is unknown",
                        resources=resources())
                    state["window_nll"], state["window_tokens"] = 0.0, 0
                    plot(output)
                if state["global_step"] % eval_steps == 0 or end_epoch or end_budget:
                    stop = check_validation()
                elif state["global_step"] % args.save_steps == 0:
                    elapsed()
                    save_checkpoint(output, model, tokenizer, optimizer, scheduler, state, stopper, manifest)
                if end_budget:
                    stop = True
            if not stop:
                state["epoch_index"] += 1
                state["cursor"] = 0
    except KeyboardInterrupt:
        elapsed()
        append_event(output, "interrupted", state,
            note="Resume from the last complete checkpoint; in-flight gradients are not recoverable")
        raise
    elapsed()
    reason = "early_stopping" if stopper.bad_checks >= stopper.patience else (
        "smoke_step_cap" if args.max_steps and state["global_step"] >= args.max_steps else "maximum_epochs")
    summary = {"reason": reason, "best_validation_loss": stopper.best_loss,
        "stopping_evidence": "validation plateau/deterioration" if reason == "early_stopping"
                             else "budget reached; convergence is not established",
        "best_checkpoint": json.loads((output / "best.json").read_text())["checkpoint"],
        "last_progress": state, "model_quality": "requires paired translation evaluation and human review"}
    tr.save_json(output / "summary.json", summary)
    append_event(output, "complete", state, reason=reason, best_validation_loss=stopper.best_loss)
    plot(output)


def cost(watts, hours, tariff):
    if min(watts, hours, tariff) < 0 or not all(math.isfinite(x) for x in (watts, hours, tariff)):
        raise ValueError("Power, runtime, and tariff must be finite and non-negative")
    kwh = watts * hours / 1000
    return {"supplied_watts": watts, "supplied_hours": hours, "kWh": kwh,
            "cost_in_tariff_currency": kwh * tariff, "tariff_per_kWh": tariff,
            "note": "Power is user-supplied; this is not a hardware power measurement"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    training_arguments(commands.add_parser("train"))
    graph = commands.add_parser("plot")
    graph.add_argument("output", type=Path)
    audit_parser = commands.add_parser("audit")
    audit_parser.add_argument("--data-dir", type=Path, default=tr.DATA)
    audit_parser.add_argument("--reviewed-groups", type=Path)
    audit_parser.add_argument("--output", type=Path, required=True)
    costs = commands.add_parser("cost")
    costs.add_argument("--watts", type=float, required=True)
    costs.add_argument("--hours", type=float, required=True)
    costs.add_argument("--tariff", type=float, required=True)
    from translation_evaluation import evaluation_arguments, compare
    evaluation_arguments(commands.add_parser("compare"))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Threads must be positive")
    if args.command == "train":
        train(args)
    elif args.command == "plot":
        plot(args.output)
    elif args.command == "audit":
        result = audit(args.data_dir, args.reviewed_groups)
        tr.save_json(args.output, result)
        print(json.dumps(result["counts"], indent=2))
    elif args.command == "compare":
        compare(args)
    else:
        print(json.dumps(cost(args.watts, args.hours, args.tariff), indent=2))


if __name__ == "__main__":
    main()
