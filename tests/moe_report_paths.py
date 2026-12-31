"""CLI guard for FFN report destinations. Run with python3 tests/moe_report_paths.py."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_rust_moe as moe


class ReachedOracle(Exception):
    pass


class ReportPaths(unittest.TestCase):
    files = {"model": (1, 10), "ggml": (1, 11), "binary": (1, 12)}

    def check(self, report, files, conflict=None):
        def stat(path, **_):
            try:
                dev, ino = files[str(path)]
            except KeyError:
                raise FileNotFoundError(str(path))
            return os.stat_result((0o100600, ino, dev, 1, 0, 0, 0, 0, 0, 0))

        argv = ["check_rust_moe", "--model", "model", "--ggml", "ggml",
                "--binary", "binary", "--report", report]
        stderr = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(Path, "stat", stat), \
                patch.object(moe, "Reference", side_effect=ReachedOracle) as start, \
                contextlib.redirect_stderr(stderr):
            if conflict:
                with self.assertRaises(SystemExit) as caught:
                    moe.main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(f"--report and --{conflict}", stderr.getvalue())
                start.assert_not_called()
            else:
                with self.assertRaises(ReachedOracle):
                    moe.main()
                start.assert_called_once()

    def test_direct_input_paths_are_rejected(self):
        for name in self.files:
            with self.subTest(name=name):
                self.check(name, self.files, name)

    def test_different_names_for_same_file_are_rejected(self):
        # stat follows symlinks; hard links have the same (device, inode) too.
        for name, identity in self.files.items():
            with self.subTest(name=name):
                self.check("alias", dict(self.files, alias=identity), name)

    def test_new_and_distinct_existing_reports_remain_allowed(self):
        self.check("new", self.files)
        self.check("existing", dict(self.files, existing=(1, 30)))
        self.check("other_volume", dict(self.files, other_volume=(2, 10)))

    def test_publish_checks_open_file_before_truncation(self):
        # This descriptor stands in for the path the OS actually opened at publication.
        with tempfile.TemporaryFile() as backing:
            backing.write(b"original model bytes")
            backing.flush()
            inode = os.fstat(backing.fileno())
            other = os.stat_result((0o100600, inode.st_ino + 1, inode.st_dev, 1, 0, 0, 0, 0, 0, 0))
            args = SimpleNamespace(**{name: Mock() for name in (*self.files, "report")})
            for name in self.files:
                getattr(args, name).stat.return_value = other
            args.report.open.side_effect = lambda *a, **kw: os.fdopen(os.dup(backing.fileno()), *a, **kw)
            parser = Mock()
            parser.error.side_effect = ValueError
            args.model.stat.return_value = inode
            with self.assertRaises(ValueError):
                moe.write_report(parser, args, {})
            backing.seek(0)
            self.assertEqual(backing.read(), b"original model bytes")
            args.model.stat.return_value = other
            moe.write_report(parser, args, {})
            backing.seek(0)
            self.assertEqual(backing.read(), b"{}\n")


if __name__ == "__main__":
    unittest.main()
