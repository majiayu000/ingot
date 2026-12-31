"""Offline regressions for selection in the local complete-logit comparison CLI."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_native_regression.py"


class NativeRegressionSelection(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.corpus = self.root / "corpus.json"
        self.output = self.root / "report"
        self.binary = self.root / "not-run"
        self.binary.write_text("a synthetic stand-in; not executed\n")
        self.argv = [str(TOOL), "--baseline", str(self.binary), "--candidate", str(self.binary),
                     "--model", str(self.root / "model.gguf"), "--corpus", str(self.corpus),
                     "--output", str(self.output), "--budget-gib", "4", "--prefix", "qwen"]

    def reject(self, corpus, message, *, include_long=False, raw=False):
        self.corpus.write_text(corpus if raw else json.dumps(corpus))
        command = [sys.executable, *self.argv]
        if include_long:
            command.append("--long")
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.output.exists())

    def test_duplicate_case_cannot_silently_replace_a_token_stream(self):
        self.reject('{"qwen-small":{"file":"first.u32","tokens":1},'
                    '"qwen-small":{"file":"second.u32","tokens":1}}',
                    "duplicate corpus key 'qwen-small'", raw=True)

    def test_ambiguous_case_metadata_fails_before_any_artifact(self):
        for key, attributes in (("file", '"file":"a.u32","file":"b.u32","tokens":1'),
                                ("tokens", '"file":"a.u32","tokens":2,"tokens":1')):
            with self.subTest(key=key):
                self.reject('{"qwen-small":{' + attributes + '}}',
                            f"duplicate corpus key '{key}'", raw=True)

    def test_empty_corpus_fails_before_writing_output(self):
        self.reject({}, "no runnable qwen cases")

    def test_other_family_does_not_produce_empty_success(self):
        self.reject({"glm-small": {"file": "not-read.u32", "tokens": 9}},
                    "no runnable qwen cases", include_long=True)

    def test_long_only_requires_explicit_flag(self):
        self.reject({"qwen-sample-long": {"file": "not-read.u32", "tokens": 2112}},
                    "pass --long")

    def test_non_object_does_not_create_output_directory(self):
        self.reject([], "corpus must be a JSON object")

    def successful_run(self, name, *, include_long, count, expected_positions, expected_grouped=None,
                       fragment=None):
        token_file = self.root / "tokens.u32"
        token_file.write_bytes(struct.pack(f"<{count}I", *([7] * count)))
        self.corpus.write_text(json.dumps({
            "glm-ignored": {"file": "not-read.u32", "tokens": 9},
            name: {"file": token_file.name, "tokens": count},
        }))
        spec = importlib.util.spec_from_file_location("native_regression", TOOL)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        calls = []

        def synthetic_compare(command, **kwargs):
            positions = list(map(int, command[-2].split(",")))
            # Mirror the native validator's checkpoint contract before emitting synthetic logits.
            self.assertTrue(all(a < b <= count for a, b in zip([0, *positions], positions)),
                            f"invalid checkpoints for {count} tokens: {positions}")
            # examples/validate.rs creates the logits file exclusively.
            with Path(command[-1]).open("xb") as logits:
                for n in positions:
                    logits.write(struct.pack("<ff", n, n + 0.25))
                if fragment and command[-1].endswith(f"-{fragment[0]}.f32"):
                    logits.write(fragment[1])
            print(f"stdout {len(calls)}", file=kwargs["stdout"])
            print(f"stderr {len(calls)}", file=kwargs["stderr"])
            calls.append(positions)
            return subprocess.CompletedProcess(command, 0)

        args = [*self.argv, "--long"] if include_long else self.argv
        with (patch.object(sys, "argv", args), patch.object(module.subprocess, "run", synthetic_compare),
              contextlib.redirect_stdout(io.StringIO())):
            module.main()
        report = json.loads((self.output / "report.json").read_text())
        self.assertEqual([r["case"] for r in report["runs"]], [name])
        row = report["runs"][0]
        self.assertTrue(row["bitwise_identical"])
        self.assertEqual(row["checkpoints"], expected_positions)
        self.assertEqual(calls[:2], [expected_positions, expected_positions])
        self.assertEqual(len(calls), 2 if include_long else 3)
        self.assertEqual("grouped" in row, not include_long)
        if not include_long:
            self.assertEqual(calls[2], expected_grouped)
            self.assertEqual(row["grouped"]["checkpoints"], expected_grouped)
            self.assertTrue(row["grouped"]["bitwise_identical"])

    def reject_fragment(self, stage, tail):
        with self.assertRaisesRegex(ValueError, "partial float32"):
            self.successful_run("qwen-small", include_long=False, count=1,
                                expected_positions=[1], expected_grouped=[1], fragment=(stage, tail))

    def test_rejects_trailing_fragment_in_baseline(self):
        self.reject_fragment("A", b"x")

    def test_rejects_trailing_fragment_in_candidate(self):
        self.reject_fragment("B", b"xx")

    def test_rejects_trailing_fragment_in_grouped_candidate(self):
        self.reject_fragment("B-grouped", b"xxx")

    def test_ordinary_cases_still_report_and_compare_grouped_output(self):
        self.successful_run("qwen-small", include_long=False, count=9,
                            expected_positions=list(range(1, 10)), expected_grouped=[1, 2, 4, 8, 9])

    def test_dotted_case_keeps_each_arms_logits_and_logs(self):
        name = "qwen-3.5-small"
        self.successful_run(name, include_long=False, count=5,
                            expected_positions=[1, 2, 3, 4, 5], expected_grouped=[1, 2, 4, 5])
        for index, stage in enumerate(("A", "B", "B-grouped")):
            stem = f"{name}-{stage}"
            for stream in ("stdout", "stderr"):
                self.assertEqual((self.output / f"{stem}.{stream}").read_text(), f"{stream} {index}\n")
            expected_rows = 4 if stage == "B-grouped" else 5
            self.assertEqual((self.output / f"{stem}.f32").stat().st_size, expected_rows * 8)

    def test_single_token_runs_one_grouped_checkpoint(self):
        self.successful_run("qwen-one", include_long=False, count=1,
                            expected_positions=[1], expected_grouped=[1])

    def test_short_case_stops_at_its_final_token(self):
        self.successful_run("qwen-five", include_long=False, count=5,
                            expected_positions=[1, 2, 3, 4, 5], expected_grouped=[1, 2, 4, 5])

    def test_boundary_case_does_not_repeat_the_final_token(self):
        self.successful_run("qwen-eight", include_long=False, count=8,
                            expected_positions=list(range(1, 9)), expected_grouped=[1, 2, 4, 8])

    def test_long_flag_runs_matching_long_cases(self):
        self.successful_run("qwen-sample-long", include_long=True, count=2112,
                            expected_positions=[1, 8, 64, 256, 512, 1024, 2047, 2048, 2052, 2055, 2112])


if __name__ == "__main__":
    unittest.main()
