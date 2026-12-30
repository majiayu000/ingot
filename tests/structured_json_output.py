"""Offline integration checks for the structured-output acceptance checker."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_structured as check


class StructuredJsonTests(unittest.TestCase):
    def check_run(self, answers, messages=None):
        cases = [("test", schema, 0) for schema, _ in answers]
        texts = iter(text for _, text in answers)
        if messages is None:
            messages = [[{"type": "text", "text": text}]
                        for text in ('{"city":"X","country":"Y"}', '{"steps":["one"]}')]
        messages = iter(messages)

        def post(_base, path, _body):
            if path == "/v1/messages":
                return {"content": next(messages), "stop_reason": "end_turn"}
            self.assertEqual(path, "/v1/chat/completions")
            return {"choices": [{"message": {"content": next(texts)}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1}}

        log = io.StringIO()
        with patch.object(check, "CASES", cases), patch.object(check, "post", post), \
             patch.object(sys, "argv", ["check_structured", "http://unused"]), \
             contextlib.redirect_stdout(log), self.assertRaises(SystemExit) as result:
            check.main()
        return result.exception.code, log.getvalue()

    def test_anthropic_validates_answer_text_after_thinking(self):
        messages = [[{"type": "thinking", "thinking": "plan"},
                     {"type": "text", "text": '{"city":"X",'},
                     {"type": "text", "text": '"country":"Y"}'}],
                    [{"type": "redacted_thinking", "data": "opaque"},
                     {"type": "text", "text": '{"steps":[]}'}]]
        code, log = self.check_run([(None, "{}")], messages)
        self.assertEqual(code, 0, log)
        self.assertIn("3/3 valid;", log)

    def test_anthropic_cannot_pass_on_a_valid_prefix(self):
        messages = [[{"type": "text", "text": '{"city":"X","country":"Y"}'},
                     {"type": "text", "text": ' extra'}],
                    [{"type": "text", "text": '{"steps":[]}'}]]
        code, log = self.check_run([(None, "{}")], messages)
        self.assertEqual(code, 1, log)
        self.assertIn("2/3 valid;", log)

    def test_anthropic_counts_missing_answers_and_finishes_summary(self):
        messages = [[{"type": "thinking", "thinking": "no answer"}], []]
        code, log = self.check_run([(None, "{}")], messages)
        self.assertEqual(code, 1, log)
        self.assertIn("1/3 valid;", log)

    def test_anthropic_rejects_unrequested_tool_block(self):
        messages = [[{"type": "text", "text": '{"city":"X","country":"Y"}'},
                     {"type": "tool_use", "name": "fixture", "input": {}}],
                    [{"type": "text", "text": '{"steps":[]}'}]]
        code, log = self.check_run([(None, "{}")], messages)
        self.assertEqual(code, 1, log)
        self.assertIn("2/3 valid;", log)

    def test_bare_non_json_constants_fail(self):
        schema = check.obj({"value": check.N})
        code, log = self.check_run([(None, '{"nested":[NaN]}'),
                                    (schema, '{"value":Infinity}'),
                                    (schema, '{"value":-Infinity}')])
        self.assertEqual(code, 1, log)
        self.assertIn("2/5 valid;", log)

    def test_quoted_spellings_and_json_numbers_pass(self):
        code, log = self.check_run([(None, '{"names":["NaN","Infinity","-Infinity"]}'),
                                    (check.obj({"value": check.N}), '{"value":-1.5e2}')])
        self.assertEqual(code, 0, log)
        self.assertIn("4/4 valid;", log)


if __name__ == "__main__":
    unittest.main()
