"""Check early stopping, split handling, and a real interrupted/resumed tiny-model run."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_salt
from qwen_local import ROOT, read_rows


class SaltTrainingTests(unittest.TestCase):
    def test_direction_filter_keeps_one_target_per_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            messages = [{"role": "system", "content": "Translate"},
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "target"}]
            path.write_text("".join(json.dumps({"group": "same-source", "direction": direction,
                "messages": messages}) + "\n" for direction in ("eng-lug", "lug-eng")))
            self.assertEqual(len(read_rows(path, direction="eng-lug")), 1)

    def test_patience_minimum_epoch_and_nonfinite_validation(self):
        from transformers import TrainerControl, TrainerState, TrainingArguments
        with tempfile.TemporaryDirectory() as directory:
            args = TrainingArguments(output_dir=directory, use_cpu=True, report_to=[],
                eval_strategy="steps", load_best_model_at_end=True,
                metric_for_best_model="eval_loss", greater_is_better=False)
            callback, epoch_callback = train_salt.build_callbacks(1, 3, 0.005)
            state = TrainerState(epoch=0.5, global_step=1, max_steps=100, best_metric=4.0)
            control = TrainerControl()
            for _ in range(4):
                callback.on_evaluate(args, state, control, {"eval_loss": 4.1})
            self.assertFalse(control.should_training_stop)
            state.epoch = 1.0
            for _ in range(2):
                callback.on_evaluate(args, state, control, {"eval_loss": 4.1})
            self.assertFalse(control.should_training_stop)
            callback.on_evaluate(args, state, control, {"eval_loss": 4.1})
            self.assertTrue(control.should_training_stop)
            restored = type(callback).from_state(callback.state())
            self.assertEqual(restored.early_stopping_patience_counter, 3)
            with self.assertRaises(ValueError):
                callback.on_evaluate(args, state, control, {"eval_loss": float("nan")})
            state.log_history = [{"step": 1, "eval_loss": 4.1}]
            control.should_evaluate = control.should_save = False
            epoch_callback.on_epoch_end(args, state, control)
            self.assertFalse(control.should_evaluate)

    def test_real_training_resumes_checkpoint_and_exports_adapter(self):
        import torch
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, TrainerCallback
        tokenizer = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
        model_config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=512)

        def tiny_load():
            return tokenizer, Qwen2ForCausalLM(model_config), "tiny-test-base"

        class InterruptOnce(TrainerCallback):
            interrupted = False

            def on_step_begin(self, args, state, control, **kwargs):
                if state.global_step == 2 and not self.interrupted:
                    self.interrupted = True
                    raise KeyboardInterrupt

        original_callbacks = train_salt.build_callbacks
        interruption = InterruptOnce()

        def callbacks(*args):
            return original_callbacks(*args) + [interruption]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, count in (("train", 4), ("dev", 2)):
                rows = read_rows(ROOT / f"datasets/salt-luganda/{split}.jsonl", direction="eng-lug")[:count]
                (root / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            argv = ["--train", str(root / "train.jsonl"), "--dev", str(root / "dev.jsonl"),
                "--output", str(root / "run"), "--epochs", "2", "--min-epochs", "0",
                "--eval-every", "1", "--accumulation", "2", "--patience", "10",
                "--warmup-steps", "0", "--threads", "2"]
            with patch.object(train_salt, "load", side_effect=tiny_load), \
                    patch.object(train_salt, "build_callbacks", side_effect=callbacks):
                with self.assertRaises(KeyboardInterrupt):
                    train_salt.main(argv)
                checkpoint = root / "run/checkpoint-2"
                self.assertTrue((checkpoint / "optimizer.pt").exists())
                self.assertTrue((checkpoint / "rng_state.pth").exists())
                state = json.loads((checkpoint / "trainer_state.json").read_text())
                self.assertEqual(state["stateful_callbacks"]["StopOnPlateau"]["attributes"]
                                 ["early_stopping_patience_counter"], 1)
                (root / "run/checkpoint-3").mkdir()
                self.assertEqual(Path(train_salt.latest_checkpoint(root / "run")), checkpoint)
                train_salt.main(argv + ["--resume"])
            summary = json.loads((root / "run/summary.json").read_text())
            self.assertEqual(summary["optimizer_steps"], 4)
            self.assertEqual(summary["epochs_completed"], 2)
            self.assertLessEqual(summary["selected_dev_loss"], summary["base_dev_loss"])
            self.assertTrue((root / "run/best-adapter/adapter_model.safetensors").exists())
            torch.set_num_threads(2)


if __name__ == "__main__":
    unittest.main()
