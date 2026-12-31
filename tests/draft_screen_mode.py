"""Check the draft selector against synthetic measurements. No models or GPU."""
from contextlib import ExitStack, nullcontext, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / "tools" / "bench_qwen_drafts.py"


def screen(change=lambda draft, row: None):
    spec = importlib.util.spec_from_file_location("draft_screen", SOURCE)
    runner = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, apple_process_memory=Mock(), bench_qwen_pair=Mock()):
        spec.loader.exec_module(runner)
    report = {}
    stdout = ""
    def process(cmd, *, env, **kw):
        nonlocal stdout
        draft = "QWEN_DRAFT" in env
        rows = []
        for i in range(2):
            row = dict(round=i, mtp=draft, tokens=[7], stop="Eos", mtp_rounds=[],
                       total_s=1 if env.get("DRAFT_TOKENS") == "1" else 2,
                       prefill_s=0.1, metal_peak_since_load=32, prefix_reused_tokens=0)
            change(draft, row)
            rows.append(json.dumps(row))
        stdout = "\n".join(rows)
        return Mock(pid=7, wait=Mock(return_value=0))
    def read(path):
        return stdout if path.suffix == ".stdout" else "64 maximum resident set size"
    def write(path, data):
        if path.name == "summary.json":
            report.update(json.loads(data))
    runner.MemoryMonitor.return_value.close.return_value = {
        "errors": [], "samples": [{}], "sampled_peak": {"phys_footprint": 16}}
    runner.environment.return_value = {}
    with ExitStack() as s:
        s.enter_context(patch.object(sys, "argv", ["screen", "evidence", "candidate", "out"]))
        s.enter_context(patch.object(runner, "sha", return_value="fixture"))
        s.enter_context(patch.object(runner.subprocess, "Popen", side_effect=process))
        s.enter_context(patch.object(Path, "mkdir"))
        s.enter_context(patch.object(Path, "open", return_value=nullcontext()))
        s.enter_context(patch.object(Path, "read_text", read))
        s.enter_context(patch.object(Path, "write_text", write))
        s.enter_context(redirect_stdout(io.StringIO()))
        runner.main()
    return report


class DraftMode(unittest.TestCase):
    def test_matching_modes_can_select_draft_head(self):
        self.assertEqual(screen()["selected_for_confirmation"], "q8-k1")

    def test_only_the_declared_hot_round_can_enter_the_ranking(self):
        # A fast duplicate warmup from q8-k1 would otherwise nominate it for confirmation.
        for name, ids in (("duplicate warmup", (0, 0)), ("reversed", (1, 0)),
                          ("missing", (0, None)), ("boolean", (False, True)),
                          ("float", (0, 1.0)), ("skipped", (0, 2))):
            def change(draft, row):
                if draft and row["total_s"] == 1:
                    value = ids[row["round"]]
                    if value is None:
                        del row["round"]
                    else:
                        row["round"] = value
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "warmup round 0"):
                screen(change)

    def test_conflicting_and_missing_modes_fail(self):
        for expected, round_, field in ((True, 1, False), (False, 0, True),
                                        (True, 0, None), (False, 1, 0), (True, 1, 1)):
            def change(draft, row):
                if draft == expected and row["round"] == round_:
                    if field is None:
                        del row["mtp"]
                    else:
                        row["mtp"] = field
            with self.subTest(expected=expected, round_=round_, field=field):
                with self.assertRaisesRegex(RuntimeError, "MTP mode"):
                    screen(change)


if __name__ == "__main__":
    unittest.main()
