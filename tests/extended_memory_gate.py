"""Budget evidence for synthetic native and C++ benchmark outputs. No models or Metal."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / "tools" / "bench_qwen_extended.py"
LIMIT = 1 << 30
FIELDS = ("reserved_bytes", "metal_peak_since_load")


def load_runner():
    spec = importlib.util.spec_from_file_location("bench_extended", SOURCE)
    runner = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, apple_process_memory=Mock(), bench_qwen_pair=Mock()):
        spec.loader.exec_module(runner)
    return runner


class MemoryEvidence(unittest.TestCase):
    def setUp(self):
        self.runner = load_runner()

    def execute(self, rows, *, rss=15, footprint=20, **options):
        # Emulate just the two output streams and /usr/bin/time's memory sampler.
        files = {"block.stdout": "\n".join(map(json.dumps, rows)),
                 "block.stderr": f"{rss} maximum resident set size\n"}
        class Output:
            def __truediv__(self, name):
                stream = Mock()
                stream.open.return_value = contextlib.nullcontext(io.StringIO())
                stream.read_text.return_value = files[name]
                return stream
        process = Mock(pid=42)
        process.wait.return_value = 0
        self.runner.MemoryMonitor.return_value.close.return_value = {
            "errors": [], "samples": [{}], "sampled_peak": {"phys_footprint": footprint}}
        with patch.object(self.runner.subprocess, "Popen", return_value=process):
            return self.runner.execute(Output(), "block", ["fixture"], {}, 1, **options)["failure"]

    def test_every_native_sample_must_have_both_measurements(self):
        valid = dict.fromkeys(FIELDS, 0)
        for field in FIELDS:
            row = valid.copy()
            del row[field]
            with self.subTest(field=field):
                self.assertEqual(self.execute([valid, row]), "native allocation measurements unavailable")
        self.assertEqual(self.execute([]), "native allocation measurements unavailable")

    def test_counts_must_be_nonnegative_integers(self):
        for field in FIELDS:
            for count in (-1, False, 0.5, None, "10"):
                with self.subTest(field=field, count=count):
                    row = dict.fromkeys(FIELDS, 0)
                    row[field] = count
                    self.assertEqual(self.execute([row]), "native allocation measurements unavailable")

    def test_boundary_and_over_budget_are_distinct(self):
        self.assertIsNone(self.execute([dict.fromkeys(FIELDS, LIMIT)]))
        for field in FIELDS:
            row = dict.fromkeys(FIELDS, 0)
            row[field] = LIMIT + 1
            with self.subTest(field=field):
                self.assertEqual(self.execute([row]), "native allocation exceeds budget")

    def test_cpp_calibration_oracle_still_uses_process_budget(self):
        self.assertIsNone(self.execute([{"round": 0}], native=False))
        for key in ("rss", "footprint"):
            with self.subTest(key=key):
                self.assertEqual(self.execute([{"round": 0}], native=False, **{key: LIMIT + 1}),
                                 "RSS or physical footprint exceeds budget")


if __name__ == "__main__":
    unittest.main()
