"""CPU-only regressions for the FFN oracle's numerical acceptance gate."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_rust_moe import output_errors


class OutputErrors(unittest.TestCase):
    def test_large_finite_mismatch_fails_relative_gate(self):
        expected = np.array([2e20, -2e20], np.float32)
        actual = expected * np.float32(1.0001)
        with self.assertRaisesRegex(AssertionError, "relative L2"):
            output_errors(actual, expected)

    def test_small_finite_match_uses_reference_norm(self):
        expected = np.array([1e-25, -1e-25], np.float32)
        actual = expected * np.float32(1.00001)
        maximum, relative = output_errors(actual, expected)
        self.assertGreater(maximum, 0)
        self.assertGreater(relative, 9e-6)
        self.assertLess(relative, 11e-6)

    def test_matching_nonfinite_outputs_never_pass(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                output_errors(np.array([value]), np.array([value]))

    def test_shape_and_elementwise_gates_are_preserved(self):
        with self.assertRaises(AssertionError):
            output_errors(np.ones((1, 2)), np.ones(2))
        # Tiny aggregate error relative to the large second coordinate.
        with self.assertRaises(AssertionError):
            output_errors(np.array([1., 1e6]), np.array([0., 1e6]))

    def test_exact_and_zero_reference(self):
        for data in ([1., -2.], [0., 0.]):
            with self.subTest(data=data):
                expected = np.array(data, np.float32)
                self.assertEqual(output_errors(expected, expected), (0., 0.))


if __name__ == "__main__":
    unittest.main()
