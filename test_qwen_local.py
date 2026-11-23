"""Offline checks for human feedback and assistant-only training targets."""

import json
import tempfile
import unittest
from pathlib import Path

from qwen_local import encode, read_rows, save_feedback


class CharacterTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode("utf-8"))}


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {"role": "system", "content": "Reply in Luganda."},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "incorrect answer"},
        ]

    def test_correction_preserves_prompt_and_replaces_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feedback.jsonl"
            row = save_feedback(path, self.messages, "Gyebale ko", "pilot")
            self.assertEqual(read_rows(path), [row])
            self.assertEqual(row["messages"][:-1], self.messages[:-1])
            self.assertEqual(row["messages"][-1]["content"], "Gyebale ko")
            self.assertEqual(row["rejected_response"], "incorrect answer")
            self.assertEqual(self.messages[-1]["content"], "incorrect answer")
            save_feedback(path, self.messages, "Revised greeting")
            self.assertEqual(len(read_rows(path)), 1)
            self.assertEqual(read_rows(path)[0]["messages"][-1]["content"], "Revised greeting")

    def test_multiturn_context_is_preserved_but_masked_from_loss(self):
        messages = self.messages + [
            {"role": "user", "content": "Greet Patrick"},
            {"role": "assistant", "content": "another wrong answer"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feedback.jsonl"
            row = save_feedback(path, messages, "User-reviewed greeting")
            self.assertEqual(read_rows(path)[0]["messages"][:-1], messages[:-1])
            encoded = encode(CharacterTokenizer(), row, 1024)
            target = [n for n in encoded["labels"] if n != -100]
            self.assertEqual(bytes(target).decode(), "User-reviewed greeting\n")
            self.assertIn(-100, encoded["labels"])

    def test_invalid_feedback_does_not_create_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feedback.jsonl"
            for messages, correction in [(self.messages[:1], "hello"), (self.messages, " ")]:
                with self.assertRaises(ValueError):
                    save_feedback(path, messages, correction)
            self.assertFalse(path.exists())

    def test_approval_records_no_rejected_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            row = save_feedback(Path(directory) / "feedback.jsonl", self.messages,
                                self.messages[-1]["content"], approved=True)
            self.assertEqual(row["source"], "human-approved")
            self.assertIsNone(row["rejected_response"])

    def test_unfinished_conversation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "feedback.jsonl"
            path.write_text(json.dumps({"group": "bad", "messages": self.messages[:-1]}) + "\n")
            with self.assertRaises(ValueError):
                read_rows(path)


if __name__ == "__main__":
    unittest.main()
