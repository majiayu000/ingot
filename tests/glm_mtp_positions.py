"""Regression tests for position coverage in the GLM NextN comparison."""
import array
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools' / 'compare_glm_mtp.py'
NAMES = ('mtp_tok_embd', 'mtp_enorm', 'mtp_hnorm', 'mtp_eh_proj', 'mtp_attn_norm',
         'mtp_attn_out', 'mtp_ffn_inp', 'mtp_ffn_norm', 'mtp_ffn_out', 'mtp_post_ffn')


class PositionCoverage(unittest.TestCase):
    def compare(self, native_positions, reference_positions, vocab_sizes=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = array.array('f', range(32)).tobytes()
            for side, positions in [('native', native_positions), ('reference', reference_positions)]:
                (root / side).mkdir()
                for pos in positions:
                    directory = root / side / str(pos)
                    directory.mkdir()
                    names = [name + '-45.bin' for name in NAMES]
                    names += (['mtp_shared_head_norm-45.bin', 'mtp_logits-45.bin'] if side == 'native'
                              else ['mtp_shared_head_norm.bin', 'result_output.bin'])
                    for name in names:
                        if vocab_sizes is not None and name in ('mtp_logits-45.bin', 'result_output.bin'):
                            (directory / name).write_bytes(array.array('f', range(vocab_sizes[pos])).tobytes())
                        else:
                            (directory / name).write_bytes(data)
            out = root / 'report.json'
            proc = subprocess.run([sys.executable, str(TOOL), str(root / 'native'),
                                   str(root / 'reference'), str(out)], capture_output=True, text=True)
            return proc, json.loads(out.read_text()) if out.exists() else None

    def test_reference_only_position_cannot_pass(self):
        proc, report = self.compare([0], [0, 1])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("reference-only=['1']", proc.stderr)
        self.assertIsNone(report)

    def test_native_only_position_is_named(self):
        proc, report = self.compare([0, 1], [0])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("native-only=['1']", proc.stderr)
        self.assertIsNone(report)

    def test_matching_arms_with_changing_vocabulary_do_not_pass(self):
        for first, second in ((64, 32), (32, 64)):
            with self.subTest(first=first, second=second):
                proc, report = self.compare([0, 1], [0, 1], {0: first, 1: second})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(f'position 1: expected {first}, got {second}', proc.stderr)
                self.assertIsNone(report)

    def test_stable_full_vocabulary_keeps_all_elements(self):
        proc, report = self.compare([0, 1], [0, 1], {0: 64, 1: 64})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(report['all_head_argmax_equal'])
        self.assertEqual([r['tensors']['logits']['elements'] for r in report['positions']], [64, 64])

    def test_complete_inputs_keep_numeric_order(self):
        proc, report = self.compare([10, 2], [2, 10])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([row['position'] for row in report['positions']], [2, 10])
        self.assertTrue(report['all_head_argmax_equal'])


if __name__ == '__main__':
    unittest.main()
