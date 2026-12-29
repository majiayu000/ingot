"""Validate timing repeats before any output or model/server work."""
import contextlib
import io
import pathlib
import runpy
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "tools" / "bench_qwen_api.py"


class OutputReached(Exception):
    pass


class TimingRepeats(unittest.TestCase):
    def invoke(self, *extra):
        memory = ModuleType("apple_process_memory")
        memory.MemoryMonitor = object
        argv = [str(SCRIPT), "strata", "never-created", *extra]
        with patch.dict(sys.modules, {"apple_process_memory": memory}), \
             patch.object(sys, "argv", argv), \
             patch.object(pathlib.Path, "mkdir", side_effect=OutputReached):
            runpy.run_path(str(SCRIPT), run_name="__main__")

    def test_empty_timing_runs_fail_before_creating_output(self):
        for count in ("-1", "0"):
            with self.subTest(count=count), contextlib.redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as caught:
                    self.invoke("--repeats", count)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--repeats must be at least 1", error.getvalue())

    def test_valid_timing_and_reference_only_paths_still_start(self):
        for args in ([], ["--repeats", "1"], ["--tasks-reference", "fixture", "--repeats", "0"]):
            with self.subTest(args=args), self.assertRaises(OutputReached):
                self.invoke(*args)


if __name__ == "__main__":
    unittest.main()
