"""Round IDs must match the bench_tokens producer's ordered 0..=repeats stream."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "analyze_qwen_routes.py"


def row(round_id, seconds=1.0):
    return {"round": round_id, "cache_hits": 0, "cache_misses": 0,
            "read_s": 0.0, "total_s": seconds}


class RoundIdentity(unittest.TestCase):
    def analyze(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stdout, stderr, report = (root / name for name in ("out", "err", "report"))
            stdout.write_text("benchmark header\n" + "".join(json.dumps(x) + "\n" for x in rows))
            stderr.write_text("")
            report.write_text("prior report")
            result = subprocess.run([sys.executable, str(TOOL), str(stdout), str(stderr),
                                     str(report)], capture_output=True, text=True)
            return result, report.read_text()

    def test_invalid_rounds_do_not_replace_report(self):
        for ids in ([], [0, 0], [1], [0, 2], [0, 2, 1], [False], [0.0], ["0"]):
            with self.subTest(ids=ids):
                result, data = self.analyze([row(i, n + 1.0) for n, i in enumerate(ids)])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("benchmark round", result.stderr)
                self.assertEqual(data, "prior report")

    def test_complete_rounds_keep_measured_values(self):
        for ids in ([0], [0, 1, 2]):
            with self.subTest(ids=ids):
                result, data = self.analyze([row(i, i + 0.5) for i in ids])
                self.assertEqual(result.returncode, 0, result.stderr)
                rounds = json.loads(data)["rounds"]
                self.assertEqual(list(rounds), [str(i) for i in ids])
                self.assertEqual([r["measured_total_s"] for r in rounds.values()],
                                 [i + 0.5 for i in ids])


if __name__ == "__main__":
    unittest.main()
