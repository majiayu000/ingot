"""Regression coverage for GGUF literal tokens in the Python decoder."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from strata_tokenizer import Tokenizer


class SpecialTokenBytes(unittest.TestCase):
    def test_user_defined_non_ascii_round_trip(self):
        tk = Tokenizer(["<系统>"], [], [4])
        ids = tk.encode("<系统>")
        self.assertEqual(ids, [0])
        self.assertEqual(tk.decode(ids), "<系统>")

    def test_control_latin1_round_trip(self):
        tk = Tokenizer(["café"], [], [3])
        ids = tk.encode("café", parse_special=True)
        self.assertEqual(ids, [0])
        self.assertEqual(tk.decode(ids), "café")
        self.assertEqual(tk.token_bytes(0), b"caf\xc3\xa9")

    def test_literal_and_ordinary_byte_mapping_differ(self):
        ordinary = Tokenizer(["Ġ", "Ã", "©"], [], [1, 1, 1])
        self.assertEqual(ordinary.decode([0, 1, 2]), " é")
        literal = Tokenizer(["Ġ"], [], [4])
        self.assertEqual(literal.decode([0]), "Ġ")

    def test_ascii_literal_and_invalid_ids(self):
        tk = Tokenizer(["<think>"], [], [4])
        self.assertEqual(tk.decode([0]), "<think>")
        for index in (-1, 1):
            with self.assertRaises(IndexError):
                tk.token_bytes(index)


if __name__ == "__main__":
    unittest.main()
