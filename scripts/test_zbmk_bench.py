#!/usr/bin/env python3
"""Tests for scripts/zbmk_bench.py helpers."""

from __future__ import annotations

# Allow `python3 -m unittest discover -s scripts -p 'test_zbmk*.py'` from the repo root.
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))


import shutil
import tempfile
import unittest
from pathlib import Path

import zbmk_bench


class PathWithoutMiseShimsTests(unittest.TestCase):
    def test_drops_shim_dir_and_puts_system_bindir_first(self) -> None:
        raw = "/Users/x/.local/share/mise/shims:/opt/homebrew/bin:/usr/bin:/bin"
        parts = zbmk_bench.path_without_mise_shims(raw).split(":")
        self.assertEqual(parts[0], "/usr/bin")
        self.assertEqual(parts[1], "/bin")
        self.assertIn("/opt/homebrew/bin", parts)
        self.assertFalse(any("mise/shims" in part for part in parts))

    def test_empty_path_still_has_system_bindirs(self) -> None:
        parts = zbmk_bench.path_without_mise_shims("").split(":")
        self.assertEqual(parts[0], "/usr/bin")
        self.assertEqual(parts[1], "/bin")


class PublishReportTests(unittest.TestCase):
    def test_copies_json_to_the_stable_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "suite-1.json"
            src.write_text('{"format_version": 5}\n', encoding="utf-8")
            dest = Path(tmp) / "docs" / "benchmarks" / "zbmk-report.json"
            result = zbmk_bench.publish_report(src, dest)
            self.assertEqual(result, dest)
            self.assertEqual(dest.read_text(encoding="utf-8"), src.read_text(encoding="utf-8"))

    def test_rejects_a_non_json_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "suite-1.html"
            src.write_text("<html></html>\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                zbmk_bench.publish_report(src, Path(tmp) / "out.json")


class ParseQuietOutputTests(unittest.TestCase):
    def test_picks_the_json_path_when_html_is_also_printed(self) -> None:
        output = "/tmp/out/suite-1.json\n/tmp/out/suite-1.html\n"
        self.assertEqual(
            zbmk_bench.parse_quiet_json_path(output),
            Path("/tmp/out/suite-1.json"),
        )

    def test_errors_when_there_is_no_json_path(self) -> None:
        with self.assertRaises(SystemExit):
            zbmk_bench.parse_quiet_json_path("/tmp/out/suite-1.html\n")


if __name__ == "__main__":
    unittest.main()
