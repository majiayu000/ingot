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
    def analyze(self, rows, stderr_text="", flags=()):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stdout, stderr, report = (root / name for name in ("out", "err", "report"))
            stdout.write_text("benchmark header\n" + "".join(json.dumps(x) + "\n" for x in rows))
            stderr.write_text(stderr_text)
            report.write_text("prior report")
            result = subprocess.run([sys.executable, *flags, str(TOOL), str(stdout), str(stderr),
                                     str(report)], capture_output=True, text=True)
            return result, report.read_text()

    def test_invalid_rounds_do_not_replace_report(self):
        for ids in ([], [0, 0], [1], [0, 2], [0, 2, 1], [False], [0.0], ["0"]):
            with self.subTest(ids=ids):
                result, data = self.analyze([row(i, n + 1.0) for n, i in enumerate(ids)])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("benchmark round", result.stderr)
                self.assertEqual(data, "prior report")

    def test_cache_checks_survive_python_optimization(self):
        def trace(count):
            lines = ["ROUND 0 START"]
            for layer in range(count):
                key = {"layer": layer, "shard": 0, "offset": layer}
                event = {**key, "slots": 1, "slot_bytes": 4, "count": 1, "groups": [[0, 1]]}
                lines.extend(("ROUTE_LAYER " + json.dumps(key), "ROUTE " + json.dumps(event)))
            return "\n".join(lines + ["ROUND 0 END"])

        for flags in ((), ("-O",), ("-OO",)):
            for rows, stderr, message in (
                ([{**row(0), "cache_misses": 1}], "", "cache accounting"),
                ([{**row(0), "cache_misses": 1}], trace(1), "route geometry"),
                ([{**row(0), "cache_hits": 48}], trace(48), "cache accounting"),
            ):
                with self.subTest(flags=flags, error=message):
                    result, data = self.analyze(rows, stderr, flags)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertEqual(data, "prior report")
            for count in (0, 48):
                with self.subTest(flags=flags, count=count):
                    result, data = self.analyze([{**row(0), "cache_misses": count}], trace(count), flags)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(data)["slot_budget_bytes"], count * 4)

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
