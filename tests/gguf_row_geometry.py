"""Byte geometry for GGUF tensors; no weights, native runtime, or file I/O."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gguf_reader import BLOCK_GEOMETRY, TensorInfo


def size(kind, shape):
    return TensorInfo("fixture", shape, 0, kind, 0).expected_bytes()


class RowGeometry(unittest.TestCase):
    def test_complete_tensor_cannot_hide_a_partial_row(self):
        for kind, (block, _) in BLOCK_GEOMETRY.items():
            if block > 1:
                with self.subTest(kind=kind):
                    self.assertIsNone(size(kind, [block // 2, 2]))

    def test_complete_rows_keep_their_exact_byte_count(self):
        for kind, (block, nbytes) in BLOCK_GEOMETRY.items():
            with self.subTest(kind=kind):
                self.assertEqual(size(kind, [block]), nbytes)
                self.assertEqual(size(kind, [block * 2, 3, 5]), nbytes * 30)

    def test_empty_and_zero_extent_have_no_valid_byte_count(self):
        for shape in ([], [0], [32, 0], [32, 1, 0]):
            with self.subTest(shape=shape):
                self.assertIsNone(size("F32", shape))

    def test_unknown_format_still_has_no_estimate(self):
        self.assertIsNone(size("type999", [64, 2]))


if __name__ == "__main__":
    unittest.main()
