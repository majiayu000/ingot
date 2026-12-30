"""Offline regressions for paired task scores used by Qwen and GLM."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import quality_qwen as quality


class TaskScoreIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [dict(category=c, id='shared', answers=['1']) for c in ('math', 'zh')]
        self.arms = {arm: [dict(category=t['category'], id=t['id'], text='1', stop='Eos')
                           for t in self.tasks] for arm in ('ref', 'candidate')}
        self.report = {}

    def score(self):
        with patch.object(quality, 'read_rows', self.arms.__getitem__), \
             patch.object(quality, 'read_json', return_value={'fixtures': []}), \
             patch.object(Path, 'write_text', lambda path, data: self.report.update(json.loads(data))), \
             contextlib.redirect_stdout(io.StringIO()):
            quality.score_tasks({'tasks': self.tasks}, 'ref', 'candidate', 'fixtures', 'out')

    def test_duplicate_manifest_would_count_one_task_twice(self):
        self.tasks.append(dict(self.tasks[0]))
        with self.assertRaisesRegex(ValueError, 'manifest: duplicate task'):
            self.score()
        self.assertEqual(self.report, {})

    def reject_duplicate(self, arm):
        self.arms[arm].append(dict(self.arms[arm][0], text='0'))
        with self.assertRaisesRegex(ValueError, arm + ': duplicate task'):
            self.score()
        self.assertEqual(self.report, {})

    def test_duplicate_reference_cannot_replace_an_answer(self):
        self.reject_duplicate('ref')

    def test_duplicate_candidate_cannot_replace_an_answer(self):
        self.reject_duplicate('candidate')

    def test_matching_but_unknown_ids_are_rejected(self):
        for rows in self.arms.values():
            rows.append(dict(rows[0], id='typo'))
        with self.assertRaisesRegex(ValueError, 'absent from manifest'):
            self.score()
        self.assertEqual(self.report, {})

    def test_matching_subsets_still_score(self):
        for rows in self.arms.values():
            rows.pop()
        self.score()
        self.assertEqual(self.report['summary']['total']['n'], 1)
        self.assertEqual(self.report['summary']['zh']['n'], 0)

    def test_composite_ids_and_reordered_arms_still_score(self):
        self.arms['candidate'].reverse()
        self.score()
        self.assertEqual(self.report['summary']['total']['n'], 2)
        self.assertEqual(self.report['summary']['total']['candidate_accuracy'], 1)

    def test_different_arm_ids_still_rejected(self):
        self.arms['ref'].pop()
        with self.assertRaisesRegex(RuntimeError, 'task ID mismatch'):
            self.score()
        self.assertEqual(self.report, {})


if __name__ == '__main__':
    unittest.main()
