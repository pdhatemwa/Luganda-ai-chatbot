"""Train a Luganda-output LoRA adapter on SALT, with validation and early stopping."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path

# This job uses PyTorch; avoid importing installed TensorFlow/Keras integrations.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from qwen_local import BASE, ROOT, SEED, digest, encode, load, read_rows, runtime


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configuration(args):
    """Persist settings that must remain identical when resuming a checkpoint."""
    names = ("epochs", "min_epochs", "accumulation", "learning_rate", "max_length",
             "eval_every", "patience", "min_delta", "warmup_steps", "device", "threads")
    return {**{name: getattr(args, name) for name in names}, "seed": SEED,
            "base_model": BASE, "direction": "eng-lug",
            "train_path": str(Path(args.train).resolve()), "train_sha256": digest(args.train),
            "dev_path": str(Path(args.dev).resolve()), "dev_sha256": digest(args.dev)}


def check_args(args):
    if (args.epochs < 1 or not 0 <= args.min_epochs <= args.epochs
            or min(args.accumulation, args.eval_every, args.patience, args.max_length, args.threads) < 1
            or args.learning_rate <= 0 or args.min_delta < 0 or args.warmup_steps < 0):
        raise ValueError("Invalid epochs, patience, batch accumulation, or learning-rate settings")


def latest_checkpoint(output):
    """Ignore a checkpoint interrupted before all resume files were written."""
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                "adapter_model.safetensors", "adapter_config.json")
    candidates = [path for path in Path(output).glob("checkpoint-*")
                  if path.name.removeprefix("checkpoint-").isdigit()
                  and all((path / name).is_file() for name in required)]
    return str(max(candidates, key=lambda path: int(path.name.split("-")[-1]))) if candidates else None


def build_callbacks(min_epochs, patience, min_delta):
    from transformers import EarlyStoppingCallback, TrainerCallback

    class StopOnPlateau(EarlyStoppingCallback):
        def on_evaluate(self, args, state, control, metrics, **kwargs):
            loss = metrics.get("eval_loss")
            if loss is None or not math.isfinite(loss):
                raise ValueError("Validation loss is missing or non-finite; stopping the run")
            super().on_evaluate(args, state, control, metrics, **kwargs)
            if (state.epoch or 0) < min_epochs:
                self.early_stopping_patience_counter = 0
                # Preserve a maximum-step stop if this is the final scheduled update.
                control.should_training_stop = state.global_step >= state.max_steps

    class SaveAtEpochEnd(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            # An epoch can end on an already evaluated step. Do not count it twice.
            already_evaluated = any(log.get("step") == state.global_step and "eval_loss" in log
                                    for log in state.log_history[-3:])
            if not already_evaluated:
                control.should_evaluate = True
                control.should_save = True

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= state.max_steps:
                control.should_evaluate = True
                control.should_save = True

    return [StopOnPlateau(early_stopping_patience=patience,
                          early_stopping_threshold=min_delta), SaveAtEpochEnd()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROOT / "datasets/salt-luganda/train.jsonl"))
    parser.add_argument("--dev", default=str(ROOT / "datasets/salt-luganda/dev.jsonl"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--min-epochs", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=250,
                        help="Validate and save every N optimizer updates, and at epoch end")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=0.005)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume the latest complete checkpoint")
    args = parser.parse_args(argv)
    check_args(args)

    from peft import LoraConfig, get_peft_model
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
    from transformers.trainer_callback import ExportableState

    class SaltTrainer(Trainer):
        def _save_checkpoint(self, model, trial, metrics=None):
            # Transformers 4.44 snapshots callback state at initialization. Refresh
            # the patience counter before every save so resumes preserve it.
            for callback in self.callback_handler.callbacks:
                if isinstance(callback, ExportableState):
                    self.state.stateful_callbacks[type(callback).__name__] = callback.state()
            super()._save_checkpoint(model, trial, metrics)

    runtime(args)
    output = Path(args.output).resolve()
    settings = configuration(args)
    settings_path = output / "settings.json"
    if args.resume:
        if not settings_path.exists() or json.loads(settings_path.read_text()) != settings:
            raise ValueError("Resume settings/data differ from the original run; reuse the original command")
        checkpoint = latest_checkpoint(output)
        if checkpoint is None:
            raise ValueError("No checkpoint to resume. Use a new output directory to start again.")
        if (output / "summary.json").exists():
            raise ValueError("This run already completed; inspect summary.json and best-adapter")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output is not empty. Use --resume or choose a new output directory.")
        output.mkdir(parents=True, exist_ok=True)
        write_json(settings_path, settings)
        checkpoint = None

    train_rows = read_rows(args.train, direction="eng-lug")
    dev_rows = read_rows(args.dev, direction="eng-lug")
    if {r["group"] for r in train_rows} & {r["group"] for r in dev_rows}:
        raise ValueError("Train/dev source groups overlap")
    tokenizer, model, revision = load()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    print("Tokenizing every example; long examples cause an error, never silent truncation.", flush=True)
    training = [encode(tokenizer, row, args.max_length) for row in train_rows]
    development = [encode(tokenizer, row, args.max_length) for row in dev_rows]
    manifest = {"base_model": BASE, "base_revision": revision,
        "train_sha256": settings["train_sha256"], "dev_sha256": settings["dev_sha256"],
        "train_examples": len(training), "dev_examples": len(development),
        "max_tokens": max(len(row["input_ids"]) for row in training + development),
        "loss": "assistant-only next-token cross-entropy",
        "validation": "mean per-example assistant-token cross-entropy; batch size 1",
        "test_split": "not accessed", "input_example": train_rows[0]}
    manifest_path = output / "data.json"
    if checkpoint and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Base model or encoded data changed since this run started")
    write_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)

    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=args.epochs,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accumulation,
        learning_rate=args.learning_rate, lr_scheduler_type="constant_with_warmup",
        warmup_steps=args.warmup_steps, optim="adamw_torch", weight_decay=0.01,
        max_grad_norm=1.0, eval_strategy="steps", eval_steps=args.eval_every,
        save_strategy="steps", save_steps=args.eval_every, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        restore_callback_states_from_checkpoint=True,
        logging_steps=25, logging_first_step=True, report_to=[], disable_tqdm=True,
        seed=SEED, data_seed=SEED, use_cpu=args.device == "cpu",
        dataloader_num_workers=0, dataloader_pin_memory=False,
        prediction_loss_only=True, save_safetensors=True)
    trainer = SaltTrainer(model=model, args=training_args, train_dataset=training,
        eval_dataset=development, tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        callbacks=build_callbacks(args.min_epochs, args.patience, args.min_delta))

    baseline_path = output / "baseline.json"
    if not checkpoint:
        print("Measuring the untrained base on the entire development split...", flush=True)
        baseline = trainer.evaluate()
        write_json(baseline_path, baseline)
        # Zero-initialized LoRA produces the base-model predictions. Preserve it as fallback.
        trainer.save_model(str(output / "initial-adapter"))
    else:
        baseline = json.loads(baseline_path.read_text())
    print(f"Training up to {args.epochs} epochs; resume checkpoint: {checkpoint}", flush=True)
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
    except KeyboardInterrupt:
        print("Interrupted. Resume the latest saved checkpoint with the same command plus --resume.", flush=True)
        raise

    trained_metrics = trainer.evaluate()
    improved = trained_metrics["eval_loss"] < baseline["eval_loss"]
    final = output / "best-adapter"
    if improved:
        trainer.save_model(str(final))
    else:
        shutil.copytree(output / "initial-adapter", final)
    # qwen_local.load checks this before attaching the exported adapter.
    write_json(final / "run.json", {"base_model": BASE, "base_revision": revision,
        "settings": settings, "trained_adapter_selected": improved})
    trainer.save_state()
    summary = {"base_dev_loss": baseline["eval_loss"],
        "best_trained_dev_loss": trained_metrics["eval_loss"],
        "selected_dev_loss": min(baseline["eval_loss"], trained_metrics["eval_loss"]),
        "trained_adapter_selected": improved, "best_checkpoint": trainer.state.best_model_checkpoint,
        "optimizer_steps": trainer.state.global_step, "epochs_completed": trainer.state.epoch,
        "stopped_before_epoch_limit": (trainer.state.epoch or 0) < args.epochs,
        "adapter": str(final), "test_split": "not accessed"}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
