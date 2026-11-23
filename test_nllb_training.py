"""Offline correctness tests using tiny models; not evidence of Luganda fluency."""

import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nllb_training as nt
import translation as tr
from salt_audit import audit

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file
from transformers import BatchEncoding, M2M100Config, M2M100ForConditionalGeneration


class TinyTokenizer:
    """Explicit toy fixture: IDs and decoded numbers are not real translations."""
    pad_token_id, eos_token_id, unk_token_id, padding_side = 1, 2, 3, "right"
    src_lang, tgt_lang = "eng_Latn", "lug_Latn"

    def convert_tokens_to_ids(self, text):
        return {"eng_Latn": 4, "lug_Latn": 5}.get(text, 3)

    def __call__(self, text, text_target=None, return_tensors=None):
        ids = [self.convert_tokens_to_ids(self.src_lang)] + [ord(c) % 50 + 6 for c in text[:10]] + [2]
        result = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if text_target is not None:
            result["labels"] = [self.convert_tokens_to_ids(self.tgt_lang)] + [ord(c) % 50 + 6 for c in text_target[:10]] + [2]
        if return_tensors:
            return BatchEncoding({key: torch.tensor([value]) for key, value in result.items()})
        return result

    def pad(self, features, **kwargs):
        result = {}
        for key in features[0]:
            length = max(len(row[key]) for row in features)
            fill = -100 if key == "labels" else self.pad_token_id if key == "input_ids" else 0
            result[key] = torch.tensor([list(row[key]) + [fill] * (length - len(row[key])) for row in features])
        return result

    def save_pretrained(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "tokenizer_config.json").write_text('{"test_fixture": true}')

    def batch_decode(self, tokens, **kwargs):
        return [" ".join(str(int(n)) for n in row if int(n) not in (0, 1, 2, 4, 5)) for row in tokens]


def tiny_load(adapter=None, trainable=False):
    config = M2M100Config(vocab_size=64, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, max_position_embeddings=64, pad_token_id=1, bos_token_id=0,
        eos_token_id=2, decoder_start_token_id=2, dropout=0.1,
        encoder_layerdrop=0, decoder_layerdrop=0)
    model = M2M100ForConditionalGeneration(config)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return TinyTokenizer(), model, "offline-tiny-fixture"


def dataset(root):
    for split, pairs in {
        "train": [(1, "A red bird sings beautifully.", "Aka nnyonyi kayimba."),
                  (2, "She reads.", "Asoma."), (3, "Do they speak?", "Boogera?"),
                  (4, "The rain has stopped.", "Enkuba ekomye.")],
        "dev": [(5, "People study languages together.", "Abantu bayiga ennimi."),
                (6, "He will never arrive without his bag.", "Tajja kujja nga talina nsawo.")],
        "test": [(7, "Windows are open upstairs.", "Amadirisa maggule.")]
    }.items():
        records = []
        for key, english, luganda in pairs:
            for direction, source, target in (("eng-lug", english, luganda), ("lug-eng", luganda, english)):
                records.append({"group": f"salt-{key}", "source_id": key, "direction": direction,
                    "messages": [{"role": "system", "content": "Translate"},
                                 {"role": "user", "content": "Translate:\n" + source},
                                 {"role": "assistant", "content": target}]})
        (root / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))


def arguments(data, output):
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    nt.training_arguments(parser)
    return parser.parse_args(["--data-dir", str(data), "--output", str(output), "--epochs", "2",
        "--accumulation", "3", "--eval-steps", "1", "--save-steps", "1", "--log-steps", "1",
        "--warmup-steps", "0", "--patience", "20", "--max-length", "64"])


class MonitoringTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_token_weighted_validation_has_no_updates_or_gradients(self):
        class MeasuredModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(2.0))
                self.grad_enabled = []

            def forward(self, labels, **kwargs):
                self.grad_enabled.append(torch.is_grad_enabled())
                valid = labels[labels != -100].float()
                return argparse.Namespace(loss=valid.mean() * self.weight)

        model = MeasuredModel().train()
        before = model.weight.detach().clone()
        encoded = [{"input_ids": [4], "labels": [1]}, {"input_ids": [4], "labels": [3, 3, 3]}]
        result = nt.validation(model, encoded, TinyTokenizer().pad, torch.device("cpu"))
        self.assertAlmostEqual(result["validation_loss"], 5.0)  # (2*1 + 6*3)/4, not (2+6)/2
        self.assertEqual(result["target_tokens"], 4)
        torch.testing.assert_close(model.weight, before)
        self.assertIsNone(model.weight.grad)
        self.assertEqual(model.grad_enabled, [False, False])
        self.assertTrue(model.training)
        model.weight.grad = torch.tensor(7.0)
        batched = nt.validation(model, encoded, TinyTokenizer().pad, torch.device("cpu"), batch_size=2)
        self.assertAlmostEqual(batched["validation_loss"], result["validation_loss"])
        torch.testing.assert_close(model.weight.grad, torch.tensor(7.0))

    def test_early_stopping_keeps_raw_best_and_counts_meaningful_improvement(self):
        stopper = nt.EarlyStopping(patience=2, min_delta=0.01)
        self.assertEqual(stopper.observe(3.0), (True, True, False))
        self.assertEqual(stopper.observe(2.995), (True, False, False))
        self.assertEqual(stopper.observe(2.98), (True, True, False))
        self.assertFalse(stopper.observe(3.1)[2])
        self.assertTrue(stopper.observe(3.2)[2])
        self.assertEqual(stopper.best_loss, 2.98)
        with self.assertRaises(ValueError):
            stopper.observe(float("nan"))

    def test_audit_quarantines_duplicates_and_reviewed_paraphrases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset(root)
            lines = (root / "train.jsonl").read_text().splitlines()
            dev = json.loads((root / "dev.jsonl").read_text().splitlines()[0])
            dev["source_id"] = 100
            dev["group"] = "salt-100"
            lines.append(json.dumps(dev))
            near = copy.deepcopy(dev)
            near["source_id"] = 101
            near["messages"][1]["content"] = "Translate:\nHe will never arrive without his bags."
            near["messages"][2]["content"] = "Different target"
            lines.append(json.dumps(near))
            (root / "train.jsonl").write_text("\n".join(lines) + "\n")
            annotations = root / "groups.json"
            annotations.write_text(json.dumps({"2": "same-scene", "6": "same-scene"}))
            result = audit(root, annotations)
            self.assertTrue({"100", "101", "2"} <= set(result["excluded_ids"]["train"]))
            self.assertFalse(set(result["kept_ids"]["train"]) & set(result["kept_ids"]["dev"]))
            self.assertEqual(len((root / "train.jsonl").read_text().splitlines()), len(lines))

    def test_resume_is_numerically_identical_and_checkpoints_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            dataset(data)
            args_full = arguments(data, root / "full")
            with patch.object(tr, "load_model", side_effect=tiny_load), \
                    patch("peft.utils.save_and_load.check_file_exists_on_hf_hub",
                          side_effect=AssertionError("Checkpoint saving must stay offline")):
                nt.train(args_full)
            original_save = nt.save_checkpoint

            def interrupted_save(*args, **kwargs):
                path = original_save(*args, **kwargs)
                if args[5]["global_step"] == 1:
                    raise KeyboardInterrupt
                return path

            args_resume = arguments(data, root / "resumed")
            with patch.object(tr, "load_model", side_effect=tiny_load), \
                    patch.object(nt, "save_checkpoint", side_effect=interrupted_save):
                with self.assertRaises(KeyboardInterrupt):
                    nt.train(args_resume)
            checkpoint = nt.latest_checkpoint(root / "resumed")
            self.assertTrue(nt.valid_checkpoint(checkpoint))
            # Simulate a crash after snapshot publication but before pointer publication.
            (root / "resumed/best.json").unlink()
            (root / "resumed/latest.json").unlink()
            args_resume.resume = True
            with patch.object(tr, "load_model", side_effect=tiny_load):
                nt.train(args_resume)
            last_full, last_resumed = nt.latest_checkpoint(root / "full"), nt.latest_checkpoint(root / "resumed")
            expected, actual = load_file(str(last_full / "adapter_model.safetensors")), load_file(str(last_resumed / "adapter_model.safetensors"))
            for key in expected:
                torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
            summary = json.loads((root / "resumed/summary.json").read_text())
            self.assertEqual(summary["last_progress"]["examples_processed"], 8)
            self.assertEqual(summary["last_progress"]["global_step"], 4)
            checkpoint_values = []
            for path in (root / "resumed/checkpoints").glob("step-*"):
                saved = torch.load(path / "training-state.pt", weights_only=True)
                checkpoint_values.append(saved["early_stopping"]["best_loss"])
            self.assertEqual(summary["best_validation_loss"], min(checkpoint_values))
            self.assertTrue((root / "resumed/loss.png").is_file())
            plotted = json.loads((root / "resumed/plot-data.json").read_text())
            self.assertEqual(plotted["training"][-1][0], 4)
            self.assertAlmostEqual(plotted["validation"][-1][1], summary["best_validation_loss"])
            (last_resumed / "training-state.pt").write_bytes(b"corrupted")
            self.assertFalse(nt.valid_checkpoint(last_resumed))
            self.assertNotEqual(nt.latest_checkpoint(root / "resumed"), last_resumed)

    def test_best_checkpoint_survives_deterioration_and_evaluation_exports_metrics(self):
        from translation_evaluation import compare, evaluation_arguments
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            dataset(data)
            args = arguments(data, root / "run")
            args.patience = 2
            losses = iter([3.0, 2.0, 2.2, 2.4])

            def synthetic_validation(*args, **kwargs):
                loss = next(losses)
                return {"validation_loss": loss, "perplexity": math.exp(loss),
                        "negative_log_likelihood_sum": loss * 20, "target_tokens": 20,
                        "examples": 2, "seconds": 0.01}

            import math
            with patch.object(tr, "load_model", side_effect=tiny_load), \
                    patch.object(nt, "validation", side_effect=synthetic_validation):
                nt.train(args)
            summary = json.loads((root / "run/summary.json").read_text())
            self.assertEqual(summary["reason"], "early_stopping")
            self.assertEqual(summary["best_validation_loss"], 2.0)
            self.assertEqual(Path(summary["best_checkpoint"]).name, "step-000000001")
            self.assertTrue(nt.valid_checkpoint(root / "run" / summary["best_checkpoint"]))
            parser = argparse.ArgumentParser()
            parser.add_argument("--device", default="cpu")
            parser.add_argument("--threads", type=int, default=2)
            evaluation_arguments(parser)
            evaluation_args = parser.parse_args(["--adapter", str(root / "run"), "--data-dir", str(data),
                "--num-beams", "1", "--max-length", "20", "--output", str(root / "evaluation")])
            with patch.object(tr, "load_model", side_effect=tiny_load):
                report = compare(evaluation_args)
            self.assertEqual(len(report["paired_examples"]), 2)
            self.assertIn("BLEU", report["results"]["base"]["scores"]["eng-lug"])
            self.assertIn("chrF++", report["results"]["adapter"]["scores"]["eng-lug"])
            self.assertEqual(report["selection"], [{"source_id": row["source_id"], "direction": row["direction"]}
                                                   for row in report["results"]["base"]["predictions"]])
            self.assertTrue(all(row["source_id"] in (5, 6) for row in report["paired_examples"]))

    def test_cost_requires_supplied_values(self):
        self.assertEqual(nt.cost(100, 10, 30)["cost_in_tariff_currency"], 30)
        with self.assertRaises(ValueError):
            nt.cost(-1, 10, 30)


if __name__ == "__main__":
    unittest.main()
