"""Regression coverage for the numeric answer extractor shared by Qwen and GLM."""
from decimal import Decimal
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quality_qwen import math_answer


class MathAnswerTests(unittest.TestCase):
    def test_exponent_and_existing_number_forms(self):
        cases = [
            ("#### 1e3", "1000", True),
            ("#### -2.5E-2", "-0.025", True),
            ("#### .75e+2", "75", True),
            ("I tried 2. Final answer: 5e-1.", "0.5", False),
            ("#### 0E10", "0", True),
            ("Earlier: 2. #### 1,250.50", "1250.50", True),
            ("I got 1 then -4.", "-4", False),
            ("No number", None, False),
        ]
        for text, expected, marker in cases:
            with self.subTest(text=text):
                self.assertEqual(math_answer(text),
                                 (Decimal(expected) if expected is not None else None, marker))


if __name__ == "__main__":
    unittest.main()
