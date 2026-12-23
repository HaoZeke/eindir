"""The tables of the manual's Python API page against the installed package."""

import inspect
import re
from pathlib import Path

import pytest

import eindir
from eindir import _core

PAGE = Path(__file__).parents[1] / "docs" / "orgmode" / "reference" / "api-primitives.org"


def parameters(function):
    return [(p.name, p.kind, p.default) for p in inspect.signature(function).parameters.values()]


@pytest.mark.parametrize("module", [eindir, _core], ids=lambda module: module.__name__)
def test_api_page_has_every_name_with_its_parameters(module):
    section = PAGE.read_text(encoding="utf-8").split(f"\n* {module.__name__}\n")[1].split("\n* ")[0]
    rows = dict(re.findall(r"^\| [=~](\w+)(?:\((.*?)\))?[=~] +\|", section, re.M))

    assert set(rows) == set(module.__all__)
    for name, arguments in rows.items():
        if callable(getattr(module, name)):
            assert parameters(getattr(module, name)) == parameters(eval(f"lambda {arguments}: None")), name
