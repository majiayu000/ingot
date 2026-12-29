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


def run_export(optimize, fault, stdout):
    ids = np.array([2, 0], dtype="<i4")
    rows = np.arange(3 * 34, dtype=np.uint8).reshape(3, 34)
    src = MagicMock()
    out = MagicMock()
    for view in (src, out):
        values = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 32,
                  "tokenizer.ggml.tokens": ["a", "b", "c"]}
        if view is out:
            values["strata.draft_vocab_ids"] = [0, 2] if fault == "ids" else ids.tolist()
            if fault == "tokenizer":
                values["tokenizer.ggml.tokens"] = ["a", "c", "b"]
        view.fields = {k: SimpleNamespace(name=k, contents=lambda v=v: v, types=[1])
                       for k, v in values.items()}
        view.get_field.side_effect = view.fields.get
    data = rows[ids].copy()
    if fault == "bytes":
        data[0, 0] ^= 1
    src.tensors = [SimpleNamespace(name="output.weight", tensor_type=8, data=rows,
                                   shape=np.array([32, 3]))]
    out.tensors = [SimpleNamespace(name="wrong" if fault == "name" else "output.weight",
                                   tensor_type=4 if fault == "type" else 8, data=data)]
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

    def test_exact_rows_in_requested_order_pass(self):
        for opt in (0, 1, 2):
            with self.subTest(opt=opt):
                stdout = io.StringIO()
                run_export(opt, None, stdout)
                self.assertIn("Exported 2/3 exact quantized rows", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
