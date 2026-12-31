"""Exercise shortlist exports without a model download or third-party tokenizer."""
import contextlib
import io
from array import array
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
with patch.dict(sys.modules, {"strata_tokenizer": types.ModuleType("strata_tokenizer")}):
    import draft_vocab


class DraftVocabExport(unittest.TestCase):
    def run_tool(self, base, *args, literals=()):
        pieces = [b"a", "中".encode(), b"b", b"c"]
        pieces.extend(s.encode() for s in literals)
        tok = types.SimpleNamespace(tokens=[*pieces[:4], *literals],
                                    special_tokens={s: 4 + i for i, s in enumerate(literals)},
                                    token_bytes=pieces.__getitem__)
        stderr, write = io.StringIO(), Mock()
        argv = ["draft_vocab.py", "--gguf", "fixture", "--base", "base", *args]
        with patch.object(draft_vocab.ST, "Tokenizer", create=True) as loader, \
             patch.object(sys, "argv", argv), \
             patch.object(Path, "read_bytes", return_value=array("i", base).tobytes()), \
             patch.object(Path, "write_bytes", write), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            loader.from_gguf.return_value = tok
            try:
                code = draft_vocab.main()
            except SystemExit as exc:
                code = exc.code
        return code, stderr.getvalue(), write

    def test_invalid_exports_do_not_overwrite_destination(self):
        for base, options, message in [
            ([], ["--add", "cyrillic"], "empty"),
            ([2, 2], [], "duplicate"),
            ([0, 2, 3], ["--add", "han"], "smaller"),
        ]:
            with self.subTest(base=base):
                code, error, write = self.run_tool(base, *options, "--out", "base")
                self.assertNotEqual(code, 0)
                self.assertIn(message, error)
                write.assert_not_called()

    def test_valid_export_retains_base_order(self):
        code, _, write = self.run_tool([2, 0], "--add", "han", "--out", "subset")
        self.assertEqual(code, 0)
        write.assert_called_once_with(array("i", [2, 0, 1]).tobytes())

    def test_script_addition_skips_literal_tokens(self):
        for script in ("han", "cjk"):
            with self.subTest(script=script):
                code, _, write = self.run_tool([2], "--add", script, "--out", "subset",
                                               literals=("<控制>", "<系统>"))
                self.assertEqual(code, 0)
                write.assert_called_once_with(array("i", [2, 1]).tobytes())

    def test_explicit_base_keeps_literal_token(self):
        code, _, write = self.run_tool([4, 2], "--add", "han", "--out", "subset",
                                       literals=("<控制>", "<系统>"))
        self.assertEqual(code, 0)
        write.assert_called_once_with(array("i", [4, 2, 1]).tobytes())

    def test_stats_can_inspect_full_base(self):
        code, _, write = self.run_tool([0, 1, 2, 3], "--stats")
        self.assertEqual(code, 0)
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
