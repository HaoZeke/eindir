#!/usr/bin/env python3
"""Run the examples of the manual and compare what they print.

    python tools/check_org_examples.py [FILE.org ...]

An example is a ``#+BEGIN_SRC python`` block in docs/orgmode or a program
from examples/ that a page includes. A block runs in a fresh interpreter,
the one that runs this script, so eindir must be importable. A program runs
with ``cargo run --example``. Both start in the repository root.

If the block after an example is a ``#+BEGIN_EXAMPLE``, the example must
print exactly that. Every ``#+INCLUDE`` must name a file. Reports every
failure and exits 1 if there was one, or if there was no example at all.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORG = ROOT / "docs" / "orgmode"

BEGIN = re.compile(r"\s*#\+begin_(\w+)\s*(.*)", re.I)
INCLUDE = re.compile(r"\s*#\+include:\s*(.*)", re.I)


def blocks(path: Path):
    """The line, the kind, the argument and the body of each block and include."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        number = i + 1
        if m := INCLUDE.match(lines[i]):
            yield number, "include", shlex.split(m[1])[0], ""
        elif m := BEGIN.match(lines[i]):
            end = re.compile(rf"\s*#\+end_{m[1]}\b", re.I)
            i += 1
            while i < len(lines) and not end.match(lines[i]):
                i += 1
            yield number, m[1].lower(), m[2], "\n".join(lines[number:i])
        i += 1


def command(path: Path, kind: str, argument: str, body: str) -> list[str] | None:
    """How to run a block or an include, or None if it is no example."""
    if kind == "src" and argument.split()[:1] == ["python"]:
        return [sys.executable, "-c", body]
    if kind == "include":
        program = (path.parent / argument).resolve()
        if program.parent == ROOT / "examples":
            return ["cargo", "run", "--quiet", "--example", program.stem]
    return None


def check(path: Path):
    """The examples of a page, each with a message if it failed."""
    page = list(blocks(path))
    for index, (line, kind, argument, body) in enumerate(page):
        where = f"{path.relative_to(ROOT)}:{line}"
        if kind == "include" and not (path.parent / argument).is_file():
            yield where, f"{argument} does not exist"
            continue
        run = command(path, kind, argument, body)
        if run is None:
            continue
        result = subprocess.run(run, cwd=ROOT, capture_output=True, text=True, timeout=600)
        printed = result.stdout.rstrip("\n")
        following = page[index + 1] if index + 1 < len(page) else None
        if result.returncode != 0:
            yield where, f"exit status {result.returncode}\n{result.stderr.rstrip()}"
        elif following and following[1] == "example" and printed != following[3]:
            yield where, f"the page says\n{following[3]}\nbut it prints\n{printed}"
        else:
            yield where, None


def main(argv: list[str]) -> int:
    paths = [Path(a).resolve() for a in argv] or sorted(ORG.rglob("*.org"))
    results = [result for path in paths for result in check(path)]
    failures = [(where, message) for where, message in results if message]
    for where, message in failures:
        print(f"{where}: {message}\n")
    print(f"{len(results)} examples, {len(failures)} failures")
    return 1 if failures or not results else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
