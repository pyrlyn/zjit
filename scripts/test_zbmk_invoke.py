#!/usr/bin/env python3
"""Tests for scripts/zbmk_invoke.py."""

from __future__ import annotations

# Allow `python3 -m unittest discover -s scripts -p 'test_zbmk*.py'` from the repo root.
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))


import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
INVOKE = HERE / "zbmk_invoke.py"


class InvokeTests(unittest.TestCase):
    def test_usage_without_a_binary(self) -> None:
        result = subprocess.run(
            [sys.executable, str(INVOKE)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)

    def test_missing_binary_is_127(self) -> None:
        result = subprocess.run(
            [sys.executable, str(INVOKE), "/no/such/zbmk-invoke-binary"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 127)
        self.assertIn("not an executable file", result.stderr)

    def test_execs_the_binary_with_args_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "show.sh"
            script.write_text(
                "#!/bin/sh\nprintf '%s\\n' \"$1\" \"$MARK\"\n", encoding="utf-8"
            )
            script.chmod(script.stat().st_mode | stat.S_IEXEC)
            result = subprocess.run(
                [sys.executable, str(INVOKE), "--env", "MARK=ok", str(script), "hello"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "hello\nok\n")


if __name__ == "__main__":
    unittest.main()
