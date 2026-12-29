"""Offline regressions for rank-32 boundary ties in the macOS quality report."""
import json
from pathlib import Path
from runpy import run_path
import unittest
from unittest.mock import patch

import numpy as np


summarize = run_path(str(Path(__file__).resolve().parents[1] / "macos" / "evaluate-quality.py"))["summarize"]


def score(left, right):
    inputs = [{"id": c, "category": c} for c in ("chinese", "code", "math")]
    thresholds = {"ppl_ratio_max": 2, "kl_mean_max": 100, "kl_p95_max": 100,
                  "top1_min": 0, "top32_overlap_min": 1}
    plan = {"reference": "synthetic", "thresholds": thresholds, "inputs": inputs}
    teacher = "\n".join(json.dumps({"id": i["id"], "return": 0, "eligible": 1,
                                     "sampled": 1, "vocab": len(left)}) for i in inputs)
    texts = {"evaluation-freeze.json": json.dumps(plan),
             "A-teacher.txt": teacher, "B-teacher.txt": teacher}

    def binary(path, dtype):
        data = [1] if path.suffix == ".f64" else (left if path.parent.name == "A" else right)
        return np.asarray(data, dtype=dtype)

    with patch.object(Path, "read_text", lambda p: texts[p.name]), \
         patch.object(Path, "exists", return_value=False), \
         patch.object(np, "fromfile", side_effect=binary):
        return summarize(Path("synthetic"))["groups"]["overall"]


class Top32Report(unittest.TestCase):
    def test_lower_scores_cannot_change_boundary_membership(self):
        ids = np.arange(512)
        order = ids * 17 % 512
        left = -1. - (ids * 11 % 512) / 512
        right = -1. - (ids * 3 % 512) / 512
        for row in (left, right):
            row[order[:24]] = 50 - np.arange(24)
            row[order[24:42]] = 0
        result = score(left, right)
        self.assertEqual(result["top32_overlap"], 1)
        self.assertEqual(result["top32_order_agreement"], 1)
        self.assertTrue(result["numerical_gate_passed"])

    def test_all_ties_prefer_lowest_token_ids(self):
        result = score(np.zeros(64), -np.arange(64))
        self.assertEqual(result["top32_overlap"], 1)
        self.assertEqual(result["top32_order_agreement"], 1)

    def test_actual_membership_change_still_fails(self):
        left = -np.arange(64)
        right = left.copy()
        right[[31, 32]] = right[[32, 31]]
        result = score(left, right)
        self.assertEqual(result["top32_overlap"], 31 / 32)
        self.assertFalse(result["numerical_gate_passed"])

    def test_order_change_preserves_membership(self):
        left = -np.arange(64)
        right = left.copy()
        right[[0, 1]] = right[[1, 0]]
        result = score(left, right)
        self.assertEqual(result["top32_overlap"], 1)
        self.assertEqual(result["top32_order_agreement"], 0)


if __name__ == "__main__":
    unittest.main()
