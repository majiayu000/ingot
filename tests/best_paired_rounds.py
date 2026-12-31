"""Exercise the paired benchmark entry with synthetic rows and in-memory artifacts."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "bench_qwen_best.py"

class PairedRounds(unittest.TestCase):
    def benchmark(self, labels, unequal=False, failure=None, *, optimize=0, drift=False, changed=False):
        files = self.files = {}
        def execute(*_args):
            # A true hot measurement is twice as slow as A. A warmup is faster.
            samples = []
            for i, key in enumerate(labels):
                row = dict(tokens=[12 + int(unequal and i == 1)], stop="EOS",
                           total_s=2 if key == 1 else .5, first_visible_s=.1)
                if key is not None:
                    row["round"] = key
                samples.append(row)
            return dict(failure=failure, seconds=3, samples=samples)
        with patch.dict(sys.modules, {"bench_qwen_extended": SimpleNamespace(execute=execute)}):
            scope = {"__file__": str(SCRIPT), "__name__": "synthetic_benchmark"}
            exec(compile(SCRIPT.read_bytes(), str(SCRIPT), "exec", optimize=optimize), scope)
            entry = scope["main"]
        def read(path, *_args, **_kwargs):
            if path.name == "formal-queue-complete.json":
                return '{"selected_config":{"draft":null,"vocabulary":null}}'
            if path.name.startswith("comparison"):
                return '{"summary":{}}'
            if drift and path.parent.name == "pair1-strata":
                return '{"total_s":1,"first_visible_s":0.1,"output_tokens":1,"stop":"EOS","text":"y"}'
            return '{"total_s":1,"first_visible_s":0.1,"output_tokens":1,"stop":"EOS","text":"x"}'
        def write(path, data, *_args, **_kwargs):
            files[path.name] = json.loads(data)
            return len(data)
        with (patch.object(Path, "exists", lambda p: p.name == "extended-queue-complete.json"),
              patch.object(Path, "mkdir", lambda *a, **k: None),
              patch.object(Path, "read_bytes", lambda p: b"changed" if changed and files.get("runs.json") else b"fixture"),
              patch.object(Path, "read_text", read), patch.object(Path, "write_text", write),
              patch.object(Path, "open", lambda *a, **k: io.StringIO()),
              patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0)),
              contextlib.redirect_stdout(io.StringIO())):
            entry()
        return files["summary.json"]["equal_weight_total"]

    def test_measured_round_one_used(self):
        result = self.benchmark([0,1])
        self.assertAlmostEqual(result["geometric_ratio"], 2)
        self.assertFalse(result["conditional_10pct_speed_target"])
        self.assertTrue(self.files["best-paired-complete.json"]["completed"])

    def test_invalid_rounds_never_publish(self):
        for labels in ([1,0], [0,0], [1,1], [0,None], [None,None], [0,True], [False,1],
                       [0,1.0], [0,"1"], [], [0], [0,1,2]):
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(RuntimeError, "warmup round 0"):
                    self.benchmark(labels)
                self.assertEqual(self.files["best-paired-jobs.json"][-1]["exit"], 98)
                self.assertNotIn("summary.json", self.files)
                self.assertNotIn("best-paired-complete.json", self.files)

    def test_output_and_input_drift_never_publish(self):
        for level in (0, 1, 2):
            for flag, message in (("drift", "Repeated greedy outputs changed"),
                                  ("changed", "paired benchmark inputs changed")):
                with self.subTest(level=level, flag=flag):
                    with self.assertRaisesRegex(RuntimeError, message):
                        self.benchmark([0,1], optimize=level, **{flag:True})
                    self.assertIn("runs.json", self.files)
                    self.assertNotIn("summary.json", self.files)
                    self.assertNotIn("best-paired-complete.json", self.files)

    def test_stable_evidence_still_completes_optimized(self):
        for level in (1, 2):
            with self.subTest(level=level):
                self.assertAlmostEqual(self.benchmark([0,1], optimize=level)["geometric_ratio"], 2)
                self.assertTrue(self.files["best-paired-complete.json"]["completed"])

    def test_existing_failures_preserved(self):
        for options, error in (({"unequal":True}, "repeated output mismatch"),
                               ({"failure":"budget exceeded"}, "budget exceeded")):
            with self.subTest(error=error):
                with self.assertRaisesRegex(RuntimeError, error):
                    self.benchmark([0,1], **options)
                self.assertNotIn("best-paired-complete.json", self.files)

if __name__ == "__main__":
    unittest.main()
