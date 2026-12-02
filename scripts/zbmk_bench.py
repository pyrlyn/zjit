#!/usr/bin/env python3
"""Install the pinned zbmk and pyrlyn-charts tools, validate suites, run them, and draw charts.

This file is copied into each consumer repository. Repo-specific settings live in CONFIG
below (and only there). There are no third-party Python dependencies.

Subcommands:
  validate         Parse every suite in suites/ with `zbmk validate`
  install          Build the pinned zbmk into .tools/bin
  install-charts   Install the pinned pyrlyn-charts into .tools/charts-venv
  run              Run the default (or named) suite and copy the JSON report
  charts           Draw charts from the published report with pyrlyn-charts
  smoke            Run suites/smoke.toml briefly and draw charts into a temp directory

The published comparison numbers in docs/benchmarks/ stay on the existing harness until
a full campaign is run on the measurement VM and the new report is committed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Pinned tools. TODO: switch BENCHCHARTS_REV to the v0.1.0 tag once it exists.
# ---------------------------------------------------------------------------
ZBMK_GIT = "https://github.com/pyrlyn/zbmk"
ZBMK_REV = "985d0db469eb583807146893c127b0f641b2f8ae"
BENCHCHARTS_GIT = "https://github.com/pyrlyn/benchcharts"
BENCHCHARTS_REV = "185ae4578c3ce4db594e1494c71e60ecb1d8e8eb"

# Repo-specific: replaced when this file is copied into a consumer repository.
CONFIG = {
    "ours": "zjit",
    "default_suite": "vs-asmjit",
}



def repo_root() -> Path:
    """The repository root: this script lives in scripts/."""
    return Path(__file__).resolve().parent.parent


def tools_dir(root: Path) -> Path:
    return root / ".tools"


def zbmk_bin(root: Path) -> Path:
    return tools_dir(root) / "bin" / "zbmk"


def zbmk_stamp(root: Path) -> Path:
    return tools_dir(root) / "zbmk.rev"


def charts_venv(root: Path) -> Path:
    return tools_dir(root) / "charts-venv"


def charts_stamp(root: Path) -> Path:
    return tools_dir(root) / "pyrlyn-charts.rev"


def published_report(root: Path) -> Path:
    return root / "docs" / "benchmarks" / "zbmk-report.json"


def default_charts_dir(root: Path) -> Path:
    return root / "docs" / "benchmarks" / "charts"


def suite_path(root: Path, name: str) -> Path:
    path = root / "suites" / f"{name}.toml"
    if not path.is_file():
        raise SystemExit(f"suite not found: {path}")
    return path


def path_without_mise_shims(path: str | None = None) -> str:
    """A PATH that does not start a mise shim for `cc`.

    On a machine where `cc` is a mise shim, `cargo` linking inside a worktree whose
    `mise.toml` is not yet trusted fails with 'Config files ... are not trusted'.
    Putting the system bindir first and dropping `mise/shims` avoids that without
    changing mise settings.
    """
    raw = path if path is not None else os.environ.get("PATH", "")
    filtered = [
        part
        for part in raw.split(os.pathsep)
        if part and "mise/shims" not in part.replace("\\", "/")
    ]
    prefix = ["/usr/bin", "/bin"]
    out: list[str] = []
    for part in prefix + filtered:
        if part not in out:
            out.append(part)
    return os.pathsep.join(out)


def cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = path_without_mise_shims()
    env["MISE_AUTO_INSTALL"] = "false"
    env["MISE_EXEC_AUTO_INSTALL"] = "false"
    env["MISE_TASK_RUN_AUTO_INSTALL"] = "false"
    return env


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=kwargs.pop("check", True), text=True, **kwargs)


def ensure_zbmk(root: Path) -> Path:
    """Return .tools/bin/zbmk, installing the pinned revision if needed."""
    dest = zbmk_bin(root)
    stamp = zbmk_stamp(root)
    if dest.is_file() and stamp.is_file() and stamp.read_text().strip() == ZBMK_REV:
        return dest
    tools = tools_dir(root)
    tools.mkdir(parents=True, exist_ok=True)
    # A pre-built binary of the same revision (used by local smoke runs).
    preset = os.environ.get("ZBMK_BIN")
    if preset:
        src = Path(preset).expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f"ZBMK_BIN is not a file: {src}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        dest.chmod(0o755)
        stamp.write_text(ZBMK_REV + "\n")
        return dest
    print(f"installing zbmk {ZBMK_REV[:12]} into {tools} ...", file=sys.stderr)
    run(
        [
            "cargo",
            "install",
            "zbmk",
            "--git",
            ZBMK_GIT,
            "--rev",
            ZBMK_REV,
            "--root",
            str(tools),
            "--locked",
            "--force",
        ],
        env=cargo_env(),
    )
    if not dest.is_file():
        raise SystemExit(f"cargo install did not write {dest}")
    stamp.write_text(ZBMK_REV + "\n")
    return dest


def ensure_charts(root: Path) -> Path:
    """Return the pyrlyn-charts entry point inside .tools/charts-venv."""
    venv = charts_venv(root)
    entry = venv / "bin" / "pyrlyn-charts"
    stamp = charts_stamp(root)
    if entry.is_file() and stamp.is_file() and stamp.read_text().strip() == BENCHCHARTS_REV:
        return entry
    print(f"installing pyrlyn-charts {BENCHCHARTS_REV[:12]} into {venv} ...", file=sys.stderr)
    if venv.exists():
        shutil.rmtree(venv)
    run([sys.executable, "-m", "venv", str(venv)])
    pip = venv / "bin" / "pip"
    spec = f"pyrlyn-charts @ git+{BENCHCHARTS_GIT}@{BENCHCHARTS_REV}"
    run([str(pip), "install", "--disable-pip-version-check", spec])
    if not entry.is_file():
        raise SystemExit(f"pip install did not write {entry}")
    stamp.write_text(BENCHCHARTS_REV + "\n")
    return entry


def list_suites(root: Path) -> list[Path]:
    suites = sorted((root / "suites").glob("*.toml"))
    if not suites:
        raise SystemExit(f"no suite files in {root / 'suites'}")
    return suites


def cmd_validate(root: Path, args: argparse.Namespace) -> int:
    zbmk = ensure_zbmk(root)
    status = 0
    for path in list_suites(root):
        result = subprocess.run([str(zbmk), "validate", str(path)], text=True)
        if result.returncode != 0:
            status = result.returncode
    return status


def cmd_install(root: Path, args: argparse.Namespace) -> int:
    path = ensure_zbmk(root)
    print(path)
    return 0


def cmd_install_charts(root: Path, args: argparse.Namespace) -> int:
    path = ensure_charts(root)
    print(path)
    return 0


def publish_report(json_path: Path, dest: Path) -> Path:
    """Copy a zbmk JSON report to the stable path docs/benchmarks/zbmk-report.json."""
    if json_path.suffix != ".json":
        raise ValueError(f"not a JSON report: {json_path}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(json_path, dest)
    return dest


def parse_quiet_json_path(output: str) -> Path:
    """Pick the JSON report path from `zbmk run --quiet` output (one path per line)."""
    paths = [Path(line.strip()) for line in output.splitlines() if line.strip()]
    json_paths = [path for path in paths if path.suffix == ".json"]
    if not json_paths:
        raise SystemExit(f"zbmk --quiet printed no JSON path:\n{output}")
    return json_paths[0]


def run_suite(
    root: Path,
    name: str,
    out_dir: Path,
    extra: list[str],
    publish: Path | None,
) -> Path:
    zbmk = ensure_zbmk(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(zbmk),
        "run",
        str(suite_path(root, name)),
        "-o",
        str(out_dir),
        "--format",
        "json,html",
        "--quiet",
        *extra,
    ]
    print(" ".join(command), file=sys.stderr)
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        sys.stderr.write(result.stdout)
        raise SystemExit(result.returncode)
    json_path = parse_quiet_json_path(result.stdout)
    if not json_path.is_file():
        raise SystemExit(f"zbmk reported a missing file: {json_path}")
    if publish is not None:
        publish_report(json_path, publish)
        print(publish)
    else:
        print(json_path)
    return json_path if publish is None else publish


def cmd_run(root: Path, args: argparse.Namespace) -> int:
    name = args.suite or CONFIG["default_suite"]
    out_dir = Path(args.out) if args.out else root / "zbmk-out"
    publish = None if args.no_publish else published_report(root)
    run_suite(root, name, out_dir, args.zbmk_args, publish)
    return 0


def cmd_charts(root: Path, args: argparse.Namespace) -> int:
    report = Path(args.report) if args.report else published_report(root)
    if not report.is_file():
        raise SystemExit(
            f"no report at {report}; run `mise run bench` (or this script's `run`) first"
        )
    out = Path(args.out) if args.out else default_charts_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    entry = ensure_charts(root)
    ours = args.ours or CONFIG["ours"]
    command = [str(entry), "zbmk", str(report), str(out), "--ours", ours]
    print(" ".join(command), file=sys.stderr)
    run(command)
    return 0


def cmd_smoke(root: Path, args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="zbmk-smoke-") as tmp:
        tmp_path = Path(tmp)
        report = run_suite(
            root,
            "smoke",
            tmp_path / "reports",
            ["--runs", "1", "--warmups", "0"],
            publish=None,
        )
        charts = tmp_path / "charts"
        charts.mkdir()
        entry = ensure_charts(root)
        run([str(entry), "zbmk", str(report), str(charts), "--ours", CONFIG["ours"]])
        svgs = sorted(charts.glob("*.svg"))
        if not svgs:
            raise SystemExit("pyrlyn-charts wrote no SVG for the smoke report")
        print(f"smoke ok: {report}")
        for svg in svgs:
            print(svg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="zbmk validate every suite in suites/")
    sub.add_parser("install", help="install the pinned zbmk into .tools/bin")
    sub.add_parser("install-charts", help="install the pinned pyrlyn-charts into .tools/charts-venv")

    run_p = sub.add_parser("run", help="run a suite and copy docs/benchmarks/zbmk-report.json")
    run_p.add_argument("--suite", help="suite name without .toml (default: the repo's main suite)")
    run_p.add_argument("--out", help="zbmk -o directory (default: zbmk-out/)")
    run_p.add_argument(
        "--no-publish",
        action="store_true",
        help="do not copy the JSON report to docs/benchmarks/zbmk-report.json",
    )
    run_p.add_argument(
        "zbmk_args",
        nargs="*",
        help="extra arguments passed to zbmk run (after --)",
    )

    charts_p = sub.add_parser("charts", help="draw pyrlyn-charts from the published zbmk report")
    charts_p.add_argument("--report", help="JSON report (default: docs/benchmarks/zbmk-report.json)")
    charts_p.add_argument("--out", help="output directory (default: docs/benchmarks/charts/)")
    charts_p.add_argument("--ours", help="runtime drawn in the brand accent")

    sub.add_parser("smoke", help="run suites/smoke.toml once and draw charts in a temp directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = repo_root()
    commands = {
        "validate": cmd_validate,
        "install": cmd_install,
        "install-charts": cmd_install_charts,
        "run": cmd_run,
        "charts": cmd_charts,
        "smoke": cmd_smoke,
    }
    return commands[args.cmd](root, args)


if __name__ == "__main__":
    sys.exit(main())
