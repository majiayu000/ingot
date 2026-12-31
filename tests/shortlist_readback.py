"""Check the shortlist export's final readback, including optimized Python."""
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "tools" / "export_mtp_shortlist.py"


def run_export(optimize, fault, stdout, retained=None, large_head=False):
    width, vocab = (32768, 96) if large_head else (32, 3)
    ids = np.arange(89, -1, -1, dtype="<i4") if large_head else np.array([2, 0], dtype="<i4")
    row_bytes = width // 32 * 34
    rows = np.arange(vocab * row_bytes, dtype=np.uint8).reshape(vocab, row_bytes)
    rows[:, 0] = np.arange(vocab, dtype=np.uint8)
    src = MagicMock()
    out = MagicMock()
    for view in (src, out):
        values = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": width,
                  "tokenizer.ggml.tokens": [str(i) for i in range(vocab)]}
        if view is out:
            values["strata.draft_vocab_ids"] = [0, 2] if fault == "ids" else ids.tolist()
            if fault == "tokenizer":
                values["tokenizer.ggml.tokens"] = values["tokenizer.ggml.tokens"][::-1]
        view.fields = {k: SimpleNamespace(name=k, contents=lambda v=v: v, types=[1])
                       for k, v in values.items()}
        view.get_field.side_effect = view.fields.get
    data = rows[ids].copy()
    if fault == "bytes":
        data[0, 0] ^= 1
    if fault == "last byte":
        data[-1, -1] ^= 1
    src.tensors = [SimpleNamespace(name="output.weight", tensor_type=8, data=rows,
                                   shape=np.array([width, vocab]))]
    out.tensors = [SimpleNamespace(name="wrong" if fault == "name" else "output.weight",
                                   tensor_type=4 if fault == "type" else 8, data=data)]
    if retained is not None:
        for model, array in zip((src, out), retained):
            model.tensors.append(SimpleNamespace(name="token_embd.weight", tensor_type=8, data=array))
    if fault == "count":
        out.tensors.clear()

    gguf = MagicMock()
    gguf.GGMLQuantizationType.Q8_0 = 8
    gguf.GGMLQuantizationType.Q4_0 = 4
    gguf.GGUFReader.side_effect = [src, out]
    namespace = {"__name__": "shortlist_test"}
    exec(compile(SOURCE.read_text(), str(SOURCE), "exec", optimize=optimize), namespace)
    with patch.dict(sys.modules, gguf=gguf), patch.object(Path, "exists", return_value=False), \
         patch.object(Path, "read_bytes", return_value=ids.tobytes()), \
         patch.object(sys, "argv", ["export", "model.gguf", "ids", "out.gguf"]), \
         contextlib.redirect_stdout(stdout):
        namespace["main"]()


class ExportReadback(unittest.TestCase):
    def test_corruption_is_never_announced_as_exact(self):
        for opt in (0, 1, 2):
            for fault in ("ids", "count", "name", "type", "bytes", "tokenizer"):
                with self.subTest(opt=opt, fault=fault):
                    stdout = io.StringIO()
                    with self.assertRaisesRegex(ValueError, "export verification failed"):
                        run_export(opt, fault, stdout)
                    self.assertNotIn("Exported", stdout.getvalue())

    def test_large_head_and_retained_tensor_are_compared_in_bounded_blocks(self):
        retained = np.zeros((2, 3 * 1024 * 1024), dtype=np.uint8)
        written = retained.copy()
        checked = []
        original = np.array_equal

        def observe(a, b):
            checked.append(a.nbytes)
            return original(a, b)

        with patch.object(np, "array_equal", side_effect=observe):
            run_export(0, None, io.StringIO(), (retained, written), large_head=True)
        self.assertLessEqual(max(checked), 1 << 20)
        self.assertEqual(sum(checked), retained.nbytes + 90 * (32768 // 32 * 34))

        with self.assertRaisesRegex(ValueError, "tensor bytes differ for output.weight"):
            run_export(0, "last byte", io.StringIO(), large_head=True)
        written[-1, -1] = 1
        with self.assertRaisesRegex(ValueError, "tensor bytes differ for token_embd.weight"):
            run_export(0, None, io.StringIO(), (retained, written))
        with self.assertRaisesRegex(ValueError, "tensor bytes differ for token_embd.weight"):
            run_export(0, None, io.StringIO(), (retained, retained.T))

    def test_exact_rows_in_requested_order_pass(self):
        for opt in (0, 1, 2):
            with self.subTest(opt=opt):
                stdout = io.StringIO()
                run_export(opt, None, stdout)
                self.assertIn("Exported 2/3 exact quantized rows", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
