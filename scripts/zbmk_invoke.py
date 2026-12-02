#!/usr/bin/env python3
"""Run a workload binary for zbmk.

zbmk's CLI adapter takes the first `command` item as the program and does not
expand `{module}` there, so a suite can use this wrapper:

    command = ["../scripts/zbmk_invoke.py", "{module}", "{args}"]

Usage: zbmk_invoke.py [--env NAME=VALUE]... [--] BINARY [ARGS...]
"""

from __future__ import annotations

import os
import sys


def main(argv: list[str]) -> int:
    args = list(argv)
    if args and args[0] == "--":
        args = args[1:]
    while args and args[0] == "--env":
        if len(args) < 2 or "=" not in args[1]:
            sys.stderr.write("zbmk_invoke: expected --env NAME=VALUE\n")
            return 2
        name, value = args[1].split("=", 1)
        os.environ[name] = value
        args = args[2:]
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        sys.stderr.write("usage: zbmk_invoke.py [--env NAME=VALUE]... [--] BINARY [ARGS...]\n")
        return 2
    binary = args[0]
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        sys.stderr.write(f"zbmk_invoke: not an executable file: {binary}\n")
        return 127
    os.execv(os.path.abspath(binary), args)
    return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
