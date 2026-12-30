"""Regressions for long-context scorer input identity; no model or GPU required."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
SCRIPT = TOOLS / 'quality_qwen_long.py'
SOURCE = SCRIPT.read_text()


class InputIdentityTest(unittest.TestCase):
    def run_case(self, change=None, optimize=0):
        tasks = [dict(category=cat, id='same', answers=['1'], nominal_context=ctx)
                 for cat, ctx in zip(('zh', 'en', 'code', 'math'), (2048, 4096, 8192, 2048))]
        real = [dict(category=t['category'], id=t['id'], text='1', stop='Eos', tokens=[1])
                for t in tasks]
        arms = {arm: [dict(row) for row in real] for arm in ('ref', 'ar', 'mtp')}
        if change:
            change(tasks, arms)
        files = {'manifest': json.dumps({'tasks': tasks})}
        files.update({arm: '\n'.join(map(json.dumps, rows)) for arm, rows in arms.items()})
        output = {}
        read_text, read_bytes = Path.read_text, Path.read_bytes
        with patch.object(sys, 'argv', [str(SCRIPT), 'manifest', 'ref', 'ar', 'mtp', 'out']), \
             patch.object(Path, 'read_text', lambda p, *a, **kw: files[str(p)] if str(p) in files else read_text(p, *a, **kw)), \
             patch.object(Path, 'read_bytes', lambda p, *a, **kw: files[str(p)].encode() if str(p) in files else read_bytes(p, *a, **kw)), \
             patch.object(Path, 'write_text', lambda p, s: output.update({str(p): s})), \
             contextlib.redirect_stdout(io.StringIO()):
            exec(compile(SOURCE, str(SCRIPT), 'exec', optimize=optimize), {'__name__': '__main__'})
        return json.loads(output['out'])

    def test_unique_per_category_accepts_reordered_rows(self):
        report = self.run_case(lambda _, arms: arms['mtp'].reverse())
        self.assertEqual(report['summary']['total']['n'], 4)
        self.assertTrue(report['summary']['total']['mtp_exact'])

    def test_duplicate_generation_rejected_in_each_arm(self):
        for name in ('ref', 'ar', 'mtp'):
            with self.subTest(arm=name), self.assertRaisesRegex(ValueError, f'{name}: duplicate task'):
                self.run_case(lambda _, arms: arms[name].insert(0, dict(arms[name][0], tokens=[9])))

    def test_token_evidence_must_be_uint32_arrays_in_every_arm(self):
        # Python compares True and 1.0 equal to 1. Strings and objects have a length too.
        invalid = ([True], [1.0], ['1'], [-1], [2**32], '1', {'id': 1})
        for name in ('ref', 'ar', 'mtp'):
            for tokens in invalid:
                with self.subTest(arm=name, tokens=tokens), self.assertRaisesRegex(
                        ValueError, f'{name}: expected an array of uint32 token IDs'):
                    self.run_case(lambda _, arms: arms[name][0].update(tokens=tokens))

    def test_uint32_boundaries_and_empty_output_are_valid(self):
        def change(_, arms):
            for rows in arms.values():
                rows[0]['tokens'] = [0, 2**32 - 1]
                rows[1]['tokens'] = []
        report = self.run_case(change)
        self.assertTrue(report['summary']['total']['mtp_exact'])
        self.assertEqual([row['mtp']['output_tokens'] for row in report['rows']], [2, 0, 1, 1])

    def test_duplicate_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError, 'manifest: duplicate task'):
            self.run_case(lambda tasks, _: tasks.append(dict(tasks[0])))

    def test_extras_and_omissions_rejected_even_when_optimized(self):
        for change in (lambda _, arms: arms['mtp'].append(dict(arms['mtp'][0], id='extra')),
                       lambda _, arms: arms['mtp'].pop()):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'mtp: task IDs differ'):
                self.run_case(change, optimize=1)


if __name__ == '__main__':
    unittest.main()
