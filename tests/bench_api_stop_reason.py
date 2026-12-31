"""Timing reports must record an actual EOS or token-limit finish for each sample."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'bench_qwen_api.py'


class TimingStops(unittest.TestCase):
    def timing(self, framework, reason):
        files = self.files = {}
        with patch.dict(sys.modules, apple_process_memory=Mock()):
            main = runpy.run_path(str(SCRIPT))['main']
        events = ([dict(content='x', stop=True, timings={'cache_n': 0},
                        tokens_predicted=2, tokens_evaluated=1)]
                  if framework == 'strata' else
                  [dict(choices=[{'text': 'x'}]),
                   dict(usage={'prompt_tokens': 1, 'completion_tokens': 1})])
        if reason is not None:
            if framework == 'strata':
                events[0]['stop_type'] = reason
            else:
                events[0]['choices'][0]['finish_reason'] = reason
        def urlopen(request, **kwargs):
            if isinstance(request, str):  # health check
                response = io.BytesIO()
                response.status = 200
                return response
            if request.full_url.endswith('/tokenize'):
                return io.BytesIO(b'{"tokens":[1]}')
            data = b''.join(b'data: ' + json.dumps(e).encode() + b'\n\n' for e in events)
            response = io.BytesIO(data + b'data: [DONE]\n\n')
            response.headers = {'Content-Type': 'text/event-stream'}
            return response
        process = Mock(pid=42)
        process.poll.return_value = None
        monitor = Mock()
        monitor.close.return_value = {'sampled_peak': {}, 'errors': []}
        def read_bytes(path):
            return b'\x01\x00\x00\x00' if path.suffix == '.u32' else b'fixture'
        def write(path, data):
            files[path.name] = json.loads(data)
            return len(data)
        with contextlib.ExitStack() as stack:
            for attr, fake in [('mkdir', Mock()), ('symlink_to', Mock()), ('iterdir', lambda p: []),
                               ('read_text', lambda *a: 'x'), ('read_bytes', read_bytes),
                               ('open', lambda *a: io.StringIO()), ('write_text', write)]:
                stack.enter_context(patch.object(Path, attr, fake))
            stack.enter_context(patch.dict(main.__globals__, snapshot=lambda: {},
                                           MemoryMonitor=lambda *a: monitor))
            for target, value in [('subprocess.run', Mock(return_value=Mock(returncode=1))),
                                  ('subprocess.Popen', Mock(return_value=process)),
                                  ('urllib.request.urlopen', urlopen),
                                  ('os.killpg', Mock())]:
                stack.enter_context(patch(target, value))
            stack.enter_context(patch.object(sys, 'argv', [str(SCRIPT), framework, 'out',
                                                           '--repeats', '1', '--short']))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            main()

    def test_missing_or_unexpected_stop_leaves_protocol_incomplete(self):
        for framework, reason in [('strata', None), ('strata', 'word'),
                                  ('omlx', None), ('omlx', 'content_filter')]:
            with self.subTest(framework=framework, reason=reason):
                with self.assertRaisesRegex(RuntimeError, 'Unexpected timing stop reason'):
                    self.timing(framework, reason)
                self.assertFalse(self.files['protocol.json']['completed'])
                self.assertNotIn('chinese-1024-0.json', self.files)

    def test_eos_and_token_limit_finish_normally(self):
        for framework, reason in [('strata', 'eos'), ('strata', 'limit'),
                                  ('omlx', 'stop'), ('omlx', 'length')]:
            with self.subTest(framework=framework, reason=reason):
                self.timing(framework, reason)
                self.assertTrue(self.files['protocol.json']['completed'])
                self.assertEqual(self.files['math-4096-1.json']['stop'], reason)


if __name__ == '__main__':
    unittest.main()
