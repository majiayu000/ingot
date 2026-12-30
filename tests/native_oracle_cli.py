"""The native validator must address Ingot and the independent oracle differently."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_native.py"


class NativeOracleCli(unittest.TestCase):
    def check_commands(self, *, formats, output=None):
        model = Path("/fixtures/model.gguf")
        raw = struct.pack("<f", 1.25)
        tensor = SimpleNamespace(type_name="F32", shape=(1,), elements=1, offset=0,
                                 name="example", expected_bytes=lambda: len(raw))
        source = SimpleNamespace(open=lambda _: io.BytesIO(raw))
        shard = SimpleNamespace(path=source, data_start=0, metadata={"tokenizer.ggml.pre": "glm4"},
                                tensors=[tensor] if formats else [])
        calls = []
        def invoke(cmd, **_):
            calls.append(cmd)
            if cmd[0] == "independent-oracle":
                self.assertEqual(cmd[1:3], ["tokenize", str(model)])
                return SimpleNamespace(stdout="[7]")
            self.assertEqual(cmd[:2], ["ingot", "dev"])
            if cmd[2] == "dequant":
                self.assertEqual(cmd[3:6], [str(model), "example", "0"])
                Path(cmd[-1]).write_bytes(raw if output is None else output)
                return SimpleNamespace()
            self.assertEqual(cmd[2:4], ["tokenize", str(model)])
            return "[7]"

        with contextlib.ExitStack() as stack:
            def mock(target, **kw):
                return stack.enter_context(patch(target, **kw))

            stack.enter_context(patch.dict(sys.modules, {
                "gguf_reader": SimpleNamespace(GGUFFile=lambda _: shard),
                "strata_tokenizer": SimpleNamespace(Tokenizer=None),
            }))
            mock("sys.argv", new=["check_native", "--model", str(model), "--ggml", "lib",
                                  "--binary", "ingot", "--tokenizer-oracle", "independent-oracle",
                                  "--report", "report.json"])
            mock("pathlib.Path.glob", return_value=[model])
            mock("pathlib.Path.mkdir")
            report = mock("pathlib.Path.write_text")
            mock("ctypes.CDLL")
            mock("subprocess.run", side_effect=invoke)
            mock("subprocess.check_output", side_effect=invoke)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            runpy.run_path(str(TOOL), run_name="__main__")
        result = json.loads(report.call_args.args[0])
        self.assertEqual(len(result["formats"]), int(formats))
        native = [cmd[3:] for cmd in calls if cmd[:3] == ["ingot", "dev", "tokenize"]]
        oracle = [cmd[2:] for cmd in calls if cmd[0] == "independent-oracle"]
        self.assertEqual(native, oracle)
        self.assertEqual(len(native), len(result["tokenizer"]))
        self.assertTrue(any("--special" not in args for args in native))
        self.assertTrue(any("--special" in args for args in native))

    def test_dequant_uses_native_dev_namespace(self):
        self.check_commands(formats=True)

    def test_dequant_requires_exactly_one_float_per_column(self):
        raw = struct.pack("<f", 1.25)
        for output in (b"", raw[:3], raw + b"x", raw + b"xy", raw + b"xyz", raw * 2):
            with self.subTest(size=len(output)), self.assertRaisesRegex(
                ValueError, f"expected 4 dequantized bytes, got {len(output)}"
            ):
                self.check_commands(formats=True, output=output)

    def test_tokenizer_preserves_independent_oracle_namespace(self):
        self.check_commands(formats=False)


if __name__ == "__main__":
    unittest.main()
