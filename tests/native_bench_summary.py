"""Offline regressions for paired native benchmark summaries (no model or Metal)."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench_native import samples, summarize


def benchmark_output(intervals, rounds=(0, 1)):
    stats = ("statistics=Statistics { load: 3ms, prefill: 2ms, first_token: 2ms, "
             "total: 4ms, read_time: 1ms, reserved_bytes: 4, metal_bytes: 3, "
             "file_bytes: 2, cache_hits: 1, cache_misses: 0, decode: [" + intervals + "] }")
    return "\n".join(f"round={i} stop=Length token_ids=[7]\n{stats}" for i in rounds)


def measured(intervals):
    return samples(benchmark_output(intervals))[1]


class NativeBenchmarkSummary(unittest.TestCase):
    def test_warmup_and_measured_round_identity(self):
        for rounds in [(1, 0), (0, 0), (1, 1), (0, 2), (2, 3)]:
            with self.subTest(rounds=rounds), self.assertRaisesRegex(ValueError, "expected round"):
                samples(benchmark_output("250ms", rounds))
        rows = samples(benchmark_output("250ms"))
        self.assertEqual([(r["round"], r["warmup"]) for r in rows], [(0, True), (1, False)])

    def test_no_decode_intervals(self):
        summary = summarize([measured("") for _ in range(3)])
        self.assertEqual((summary["requests"], summary["decode_steps"]), (3, 0))
        self.assertEqual(summary["first_token_seconds"]["median"], .002)
        self.assertIsNone(summary["weighted_decode_tokens_per_second"])
        self.assertEqual(summary["decode_tokens_per_second"], dict.fromkeys(
            ["median", "min", "max", "sample_variance"]))
        json.dumps(summary, allow_nan=False)

    def test_one_timed_request(self):
        summary = summarize([measured(""), measured("250ms"), measured("")])
        self.assertEqual(summary["weighted_decode_tokens_per_second"], 4)
        self.assertEqual(summary["decode_tokens_per_second"],
                         {"median": 4, "min": 4, "max": 4, "sample_variance": None})

    def test_ordinary_rates(self):
        summary = summarize([measured("1s"), measured("500ms"), measured("250ms")])
        self.assertAlmostEqual(summary["weighted_decode_tokens_per_second"], 12 / 7)
        self.assertEqual(summary["decode_steps"], 3)
        self.assertAlmostEqual(summary["decode_tokens_per_second"]["sample_variance"], 7 / 3)
        self.assertEqual(summary["decode_tokens_per_second"]["median"], 2)


if __name__ == "__main__":
    unittest.main()
