"""Exercise the paired benchmark's output gate without macOS, a GPU, or weights."""
import contextlib
import io
import json
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

TOOL = pathlib.Path(__file__).resolve().parents[1] / 'tools' / 'bench_qwen_pair.py'


class PairedBinaryIdentity(unittest.TestCase):
    def pair(self, *, different=False, reference=False, stop_only=False, implicit_reference=False):
        module = {'__file__': str(TOOL), '__name__': 'bench_pair_test'}
        with patch.dict(sys.modules, apple_process_memory=SimpleNamespace(MemoryMonitor=MagicMock())):
            exec(compile(TOOL.read_bytes(), str(TOOL), 'exec'), module)
        monitor = module['MemoryMonitor']
        monitor.return_value.close.return_value = {'errors': [], 'samples': [1], 'sampled_peak': {'phys_footprint': 1}}
        module['environment'] = lambda: {}
        captured = {'commands': {}}
        class HavePair(Exception):
            pass
        def write(path, value):
            if path.name == 'protocol.json':
                protocol = json.loads(value)
                captured['required'] = protocol['paired_output_exact_required']
                captured['candidate'] = protocol['candidate']
                captured['oracle'] = protocol.get('oracle')
            if path.name == 'runs.json':
                row = json.loads(value)[-1]
                captured['commands'][row['arm']] = row['command'][0]
                if 'paired_output_alignment' in row:
                    captured.update(row)
                    raise HavePair
        def read(path):
            if path.name.endswith('.stdout'):
                b = '-B-' in path.name
                row = {'tokens': [2 if b and not stop_only else 1], 'stop': 'Length' if b and stop_only else 'EOS'}
                return (json.dumps(row) + '\n') * 2
            if path.name.endswith('.stderr'):
                return '1 maximum resident set size'
            return '{"files":{}}'
        argv = [str(TOOL), 'fixtures', 'copy', 'out', '--long']
        if not implicit_reference:
            argv.extend(['--reference-binary' if reference else '--baseline-native', 'original'])
        with contextlib.ExitStack() as stack:
            for attr, mock in {
                'read_bytes': lambda p: b'other' if p.name == 'copy' and different else b'same',
                'read_text': read, 'write_text': write, 'mkdir': MagicMock(), 'open': MagicMock(),
                'stat': lambda *a, **kw: SimpleNamespace(st_size=4),
            }.items():
                stack.enter_context(patch.object(pathlib.Path, attr, mock))
            stack.enter_context(patch.object(sys, 'argv', argv))
            process = stack.enter_context(patch.object(module['subprocess'], 'Popen'))
            process.return_value.wait.return_value = 0
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            with self.assertRaises(HavePair):
                module['main']()
        return captured

    def test_bare_names_launch_the_files_named_in_the_protocol(self):
        for options, oracle in [({}, 'original'), ({'reference': True}, 'original'),
                                ({'implicit_reference': True}, 'fixtures/qwen-bench-oracle')]:
            with self.subTest(options=options):
                row = self.pair(**options)
                expected = {'A': str(pathlib.Path(oracle).resolve()),
                            'B': str(pathlib.Path('copy').resolve())}
                self.assertEqual(row['commands'], expected)
                self.assertEqual({'A': row['oracle'], 'B': row['candidate']}, expected)

    def test_identical_native_copies_reject_divergence(self):
        for stop_only in [False, True]:
            with self.subTest(stop_only=stop_only):
                row = self.pair(stop_only=stop_only)
                self.assertTrue(row['required'])
                self.assertFalse(row['paired_output_alignment']['equal'])
                self.assertEqual(row['failure'], 'AR/MTP token or stop mismatch for the same target binary')

    def test_different_native_builds_and_independent_reference_remain_diagnostic(self):
        for options in [dict(different=True), dict(reference=True)]:
            with self.subTest(options=options):
                row = self.pair(**options)
                self.assertFalse(row['required'])
                self.assertFalse(row['paired_output_alignment']['equal'])
                self.assertIsNone(row['failure'])


if __name__ == '__main__':
    unittest.main()
