"""Exercise extended calibration and prefix selection using synthetic process rows."""
import contextlib
import io
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / "tools" / "bench_qwen_extended.py"


class ExtendedRoundIdentity(unittest.TestCase):
    def setUp(self):
        self.runner = types.ModuleType("extended")
        self.runner.__file__ = str(SOURCE)
        with patch.dict(sys.modules, apple_process_memory=Mock(), bench_qwen_pair=Mock()):
            exec(compile(SOURCE.read_text(), str(SOURCE), "exec"), self.runner.__dict__)

    def exercise(self, mode, identities):
        outputs = {}

        def fake_execute(out, name, cmd, env, budget, *, native=True):
            if mode == "calibrate":
                bad_arm = name.startswith("slots32-")
                ids = identities if bad_arm else [0, 1]
                elapsed = 1 if bad_arm else (2 if name.startswith("slots24-") else 3)
            else:
                ids = identities if name == "pair0-A" else list(range(5))
                elapsed = 1
            samples = [{"round": rid, "stop": "Length", "tokens": [17],
                        "total_s": elapsed,
                        "prefix_reused_tokens": int(name.endswith("-B") and index >= 2)}
                       for index, rid in enumerate(ids)]
            return {"name": name, "exit": 0, "failure": None,
                    "seconds": 1, "samples": samples}

        def read(path):
            if path.name == "reference-linked-libraries.json":
                return '{"files": {}}'
            if path.name == "manifest.json":
                return json.dumps({"warmup": "warmup", "rounds":
                                   [{"file": str(i)} for i in range(4)]})
            raise AssertionError(path)

        def write(path, data):
            outputs[path.name] = json.loads(data)
            return len(data)

        argv = ["bench_qwen_extended.py", mode, "example-output", "--budget-gib", "8"]
        with patch.object(self.runner, "execute", fake_execute), patch.object(
                self.runner, "sha", return_value="fixture"), patch.object(
                Path, "mkdir"), patch.object(Path, "read_text", read), patch.object(
                Path, "write_text", write), patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            try:
                self.runner.main()
            except RuntimeError as exc:
                return outputs, str(exc)
        return outputs, None

    def test_calibration_excludes_incomplete_or_misordered_measurements(self):
        for ids in ([0, 0], [1, 0], [1, 1], [False, 1], [0, 1.0], [0, None]):
            with self.subTest(ids=ids):
                output, failure = self.exercise("calibrate", ids)
                self.assertIsNone(failure)
                summary = output["summary.json"]
                self.assertEqual(summary["selected"]["slots"], 24)
                self.assertFalse(summary["candidates"][0]["eligible"])
                self.assertTrue(all(row["failure"] for row in output["runs.json"][:2]))

    def test_valid_fast_measurement_still_wins(self):
        output, failure = self.exercise("calibrate", [0, 1])
        self.assertIsNone(failure)
        self.assertEqual(output["summary.json"]["selected"]["slots"], 32)

    def test_prefix_refuses_wrong_rounds_before_other_pairs_or_summary(self):
        for ids in ([0, 1, 1, 3, 4], [0, 1, 3, 2, 4], [0, True, 2, 3, 4]):
            with self.subTest(ids=ids):
                output, failure = self.exercise("prefix", ids)
                self.assertIn("ordered", failure or "")
                self.assertNotIn("summary.json", output)
                self.assertEqual(len(output["runs.json"]), 1)

    def test_valid_prefix_block_sequence_finishes(self):
        output, failure = self.exercise("prefix", list(range(5)))
        self.assertIsNone(failure)
        self.assertEqual(len(output["runs.json"]), 12)
        self.assertEqual(output["summary.json"]["geometric_total_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
