"""Run with python3 tests/process_memory_children.py; no macOS or models needed."""
import ctypes
import errno
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
with patch("ctypes.CDLL", return_value=Mock()):
    import apple_process_memory as memory


def child_result(count, error=None, pids=()):
    def call(parent, buffer, size):
        if error is not None:
            ctypes.set_errno(error)
        for i, pid in enumerate(pids):
            buffer[i] = pid
        return count
    return call


class ProcessMemoryChildren(unittest.TestCase):
    def setUp(self):
        prior = ctypes.get_errno()
        self.addCleanup(ctypes.set_errno, prior)

    def sample(self, replies):
        with patch.object(memory.MemoryMonitor, "_run", lambda self: None):
            monitor = memory.MemoryMonitor(100, True)
        usage = dict(wired_size=7, resident_size=8, phys_footprint=9)
        with patch.object(memory, "usage", return_value=usage):
            for reply in replies:
                with patch.object(memory.lib, "proc_listchildpids", side_effect=reply):
                    monitor._sample()
        return monitor.close()

    def test_enumeration_failure_after_a_good_sample_is_recorded(self):
        report = self.sample([child_result(1, pids=(42,)), child_result(0, errno.EPERM)])
        self.assertEqual([s["pid"] for s in report["samples"]], [42])
        self.assertEqual(report["sampled_peak"]["phys_footprint"], 9)
        self.assertEqual(len(report["errors"]), 1)
        self.assertIn("proc_listchildpids", report["errors"][0])

    def test_empty_result_is_not_an_error_even_after_stale_errno(self):
        ctypes.set_errno(errno.EPERM)
        report = self.sample([child_result(0)])
        self.assertEqual((report["errors"], report["samples"]), ([], []))

    def test_disappeared_child_is_expected(self):
        report = self.sample([child_result(0, errno.ESRCH)])
        self.assertEqual((report["errors"], report["samples"]), ([], []))

    def test_multiple_children_still_report_ambiguous_scope(self):
        report = self.sample([child_result(2, pids=(42, 43))])
        self.assertIn("multiple children", report["errors"][0])
        self.assertEqual(report["samples"], [])

    def test_explicit_negative_failure_still_recorded(self):
        self.assertEqual(len(self.sample([child_result(-1, errno.EIO)])["errors"]), 1)


if __name__ == "__main__":
    unittest.main()
