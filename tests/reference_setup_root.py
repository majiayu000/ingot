#!/usr/bin/env python3
"""Offline regression for selecting the intended reference-engine checkout."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


def verify(source, parent, alternate, name):
    setup = ('uname() { case "$1" in -s) echo Darwin;; -m) echo arm64;; *) return 9;; esac; }; '
             'cmake() { printf "BUILD_AT=%s\\n" "$(pwd -P)"; return "${MOCK_CMAKE_EXIT:-0}"; }; '
             'export -f uname cmake; exec bash -c "$1" "$2"')
    failures = []
    for case, invocation, cdpath, rc in [
        ("relative collision", name + "/setup-macos.sh", str(alternate), 0),
        ("no CDPATH", name + "/setup-macos.sh", "", 0),
        ("explicit relative", "./" + name + "/setup-macos.sh", str(alternate), 0),
        ("absolute", str(parent / name / "setup-macos.sh"), str(alternate), 0),
        ("failed CMake", name + "/setup-macos.sh", str(alternate), 17),
    ]:
        env = dict(os.environ, CDPATH=cdpath, MOCK_CMAKE_EXIT=str(rc))
        p = subprocess.run(["bash", "-c", setup, "test", source, invocation], cwd=parent,
                           env=env, capture_output=True, text=True)
        want = [str((parent / name).resolve())] * (1 if rc else 3)
        got = [line.removeprefix("BUILD_AT=") for line in p.stdout.splitlines()
               if line.startswith("BUILD_AT=")]
        if (got != want or p.returncode != rc or
                ("Built and verified" in p.stdout) != (rc == 0)):
            failures.append(f"{case}: directories={got} exit={p.returncode} stderr={p.stderr!r}")
    if failures:
        raise AssertionError("; ".join(failures))


class ReferenceBuildRoot(unittest.TestCase):
    def test_inherited_cdpath_never_selects_another_checkout(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "setup-macos.sh").read_text()
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp) / "work"
            alternate = Path(temp) / "other"
            for directory in [parent, alternate]:
                (directory / "same checkout").mkdir(parents=True)
            verify(source, parent, alternate, "same checkout")


if __name__ == "__main__":
    unittest.main()
