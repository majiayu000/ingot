"""The macOS quality summary needs one teacher record per frozen input and arm."""
import json
from pathlib import Path
from runpy import run_path
import unittest
from unittest.mock import patch

import numpy as np


summarize = run_path(str(Path(__file__).resolve().parents[1] / "macos" / "evaluate-quality.py"))["summarize"]


def score(edit):
    inputs = [{"id": name, "category": name} for name in ("chinese", "code", "math")]
    rows = {arm: [{"id": item["id"], "return": 0, "eligible": 1, "sampled": 1, "vocab": 32}
                  for item in inputs] for arm in ("A", "B")}
    edit(inputs, rows)
    plan = {"reference": "fixture", "inputs": inputs,
            "thresholds": {"ppl_ratio_max": 1, "kl_mean_max": 0, "kl_p95_max": 0,
                           "top1_min": 1, "top32_overlap_min": 1}}
    texts = {"evaluation-freeze.json": json.dumps(plan)}
    for arm in rows:
        texts[arm + "-teacher.txt"] = "progress\n" + "\n".join(map(json.dumps, rows[arm]))

    def binary(path, dtype):
        return np.zeros(1 if path.suffix == ".f64" else 32, dtype=dtype)

    with patch.object(Path, "read_text", lambda p: texts[p.name]), \
         patch.object(Path, "exists", return_value=False), \
         patch.object(np, "fromfile", side_effect=binary):
        return summarize(Path("fixture"))


class TeacherRecords(unittest.TestCase):
    def test_reordered_complete_records_and_diagnostic_lines_are_allowed(self):
        report = score(lambda inputs, rows: rows["B"].reverse())
        self.assertTrue(report["numerical_gate_passed"])
        self.assertEqual(report["groups"]["overall"]["positions"], 3)

    def test_failed_attempt_followed_by_success_is_ambiguous(self):
        for arm in ("A", "B"):
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, f"{arm}: duplicate"):
                score(lambda inputs, rows: rows[arm].insert(0, dict(rows[arm][0], **{"return": 3})))

    def test_unexpected_record_is_not_ignored(self):
        with self.assertRaisesRegex(ValueError, "B: teacher record IDs"):
            score(lambda inputs, rows: rows["B"].append(dict(rows["B"][0], id="extra")))

    def test_missing_record_identifies_the_arm(self):
        with self.assertRaisesRegex(ValueError, "A: teacher record IDs"):
            score(lambda inputs, rows: rows["A"].pop())

    def test_duplicate_frozen_input_cannot_reweight_the_report(self):
        with self.assertRaisesRegex(ValueError, "Duplicate document ID"):
            score(lambda inputs, rows: inputs.append(inputs[0]))


if __name__ == "__main__":
    unittest.main()
