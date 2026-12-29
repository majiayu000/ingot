"""Offline GLM teacher-forcing score identities; no weights or model execution."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
import quality_glm


class DocumentIdentity(unittest.TestCase):
    def setUp(self):
        self.docs = [{"category": cat, "id": "expected", "full_logits_positions": [0]}
                     for cat in ("zh", "en", "code", "math", "rare")]
        self.rows = [{"category": doc["category"], "id": doc["id"], "tokens": 1, "nll_sum": 1.0}
                     for doc in self.docs]

    def compare(self, reference, candidate, docs=None):
        inputs = {Path("ref/scores.jsonl"): reference, Path("cand/scores.jsonl"): candidate}
        def read_scores(path):
            return "\n".join(json.dumps(row) for row in inputs[path])
        with (patch.object(Path, "read_text", read_scores),
              patch.object(np, "fromfile", return_value=np.zeros(154880, dtype="<f4")),
              patch.object(Path, "write_text", autospec=True) as written,
              contextlib.redirect_stdout(io.StringIO())):
            quality_glm.compare_tf({"teacher_forcing": self.docs if docs is None else docs},
                                   "ref", "cand", "out.json")
            return json.loads(written.call_args.args[1])

    def test_shuffled_scores_are_valid(self):
        report = self.compare(self.rows, self.rows[::-1])
        self.assertTrue(report["ppl_gate_passed"])
        self.assertEqual(report["samples"], 5)

    def test_identical_substitutions_in_both_reports_are_rejected(self):
        wrong = [dict(self.rows[0], id="stale"), *self.rows[1:]]
        with self.assertRaises(RuntimeError):
            self.compare(wrong, wrong)

    def test_duplicate_reference_score_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.compare([*self.rows, self.rows[0]], self.rows)

    def test_duplicate_candidate_score_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.compare(self.rows, [*self.rows, self.rows[0]])

    def test_duplicate_manifest_document_cannot_be_padded_by_a_stale_score(self):
        padded = [*self.rows, dict(self.rows[0], id="stale")]
        with self.assertRaises(RuntimeError):
            self.compare(padded, padded, [*self.docs, self.docs[0]])


if __name__ == "__main__":
    unittest.main()
