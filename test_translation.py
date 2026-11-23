"""Offline checks for split isolation, LoRA gradients, and adapter reloading."""

import copy
import tempfile
import unittest

from translation import BASE, LANGS, base_revision, encode, rows, subset

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import M2M100Config, M2M100ForConditionalGeneration

class TranslationTests(unittest.TestCase):
    def test_cached_nllb_tokenizer_uses_correct_source_and_target_languages(self):
        from transformers import AutoTokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(BASE, revision=base_revision(), local_files_only=True,
                                                      clean_up_tokenization_spaces=False)
        except OSError:
            self.skipTest("Pinned tokenizer is not cached")
        for direction, (source_lang, target_lang) in LANGS.items():
            row = {"source_id": 1, "direction": direction, "source": "Hello", "target": "Hello"}
            result = encode(tokenizer, row, 256)
            self.assertEqual(result["input_ids"][0], tokenizer.convert_tokens_to_ids(source_lang))
            self.assertEqual(result["labels"][0], tokenizer.convert_tokens_to_ids(target_lang))
            self.assertEqual(result["labels"][-1], tokenizer.eos_token_id)

    def test_mps_translation_training_step_when_available(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")
        config = M2M100Config(vocab_size=64, d_model=16, encoder_layers=1,
            decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=32,
            pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2,
            encoder_layerdrop=0., decoder_layerdrop=0.)
        model = get_peft_model(M2M100ForConditionalGeneration(config),
            LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16,
                       target_modules=["q_proj", "v_proj"])).to("mps")
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
        loss = model(input_ids=torch.tensor([[4, 5, 2]], device="mps"),
                     labels=torch.tensor([[6, 7, 2]], device="mps")).loss
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        optimizer.step()
        torch.mps.synchronize()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0
                            for p in model.parameters() if p.requires_grad))
        model.eval()
        with torch.no_grad():
            generated = model.generate(input_ids=torch.tensor([[4, 5, 2]], device="mps"),
                                       attention_mask=torch.ones((1, 3), dtype=torch.long, device="mps"),
                                       forced_bos_token_id=4, max_new_tokens=3)
        self.assertGreater(generated.shape[1], 1)

    def test_prepared_splits_have_no_sentence_id_overlap(self):
        try:
            groups = {split: {r["source_id"] for r in rows(split)}
                      for split in ("train", "dev", "test")}
        except FileNotFoundError:
            self.skipTest("Prepare SALT locally before checking split isolation")
        self.assertTrue(all(groups.values()))
        self.assertFalse(groups["train"] & groups["dev"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["dev"] & groups["test"])

    def test_balanced_reproducible_evaluation_selection(self):
        data = [{"direction": direction, "source_id": i}
                for direction in LANGS for i in range(20)]
        selection = subset(data, 10)
        self.assertEqual(selection, subset(data, 10))
        for direction in LANGS:
            self.assertEqual(sum(r["direction"] == direction for r in selection), 5)

    def test_selection_is_independent_of_input_order_and_supports_one_direction(self):
        data = [{"direction": "eng-lug", "source_id": i} for i in range(20)]
        self.assertEqual(subset(data, 10), subset(list(reversed(data)), 10))
        self.assertEqual(len(subset(data, 10)), 10)

    def test_lora_updates_and_roundtrips_without_changing_frozen_weights(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        config = M2M100Config(vocab_size=64, d_model=16,
            encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
            decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
            max_position_embeddings=32, pad_token_id=1, bos_token_id=0,
            eos_token_id=2, decoder_start_token_id=2, dropout=0., attention_dropout=0.)
        base = M2M100ForConditionalGeneration(config)
        original = copy.deepcopy(base.state_dict())
        model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,
            r=8, lora_alpha=16, lora_dropout=0., target_modules=["q_proj", "v_proj"]))
        trainable = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        batch = {"input_ids": torch.tensor([[4, 5, 2]]),
                 "attention_mask": torch.tensor([[1, 1, 1]]),
                 "labels": torch.tensor([[6, 7, 2]])}
        model.train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
        loss = model(**batch).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(trainable[n], p) for n, p in model.named_parameters()
                            if p.requires_grad))
        for name, parameter in model.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(frozen[name], parameter), name)
        model.eval()
        with torch.no_grad():
            expected = model(**batch).logits
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory, safe_serialization=True)
            restored_base = M2M100ForConditionalGeneration(config)
            restored_base.load_state_dict(original)
            restored = PeftModel.from_pretrained(restored_base, directory).eval()
            with torch.no_grad():
                actual = restored(**batch).logits
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
