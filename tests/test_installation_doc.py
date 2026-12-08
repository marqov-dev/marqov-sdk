"""docs/installation.md lists every extra, and says correctly which ones [all] includes."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "installation.md"

# One table row per extra: | `name` | what it adds | Yes/No | limits |
ROW = re.compile(r"^\|\s*`([a-z0-9-]+)`\s*\|[^|]*\|\s*(Yes|No)\s*\|", re.MULTILINE)
NAME = re.compile(r"^[A-Za-z0-9_.-]+")


def _extras() -> dict[str, list[str]]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return project["optional-dependencies"]


def _provided(requirements: list[str]) -> set[str]:
    """Package names a list of requirements installs, including bracketed extras.

    `azure-quantum[qiskit,cirq]` counts as providing `cirq`, which is how [all]
    covers the azure extra's own `cirq` requirement.
    """
    names: set[str] = set()
    for requirement in requirements:
        spec = requirement.split(";")[0].strip()
        names.add(NAME.match(spec).group(0).lower())
        bracket = re.search(r"\[([^\]]+)\]", spec)
        if bracket:
            names.update(part.strip().lower() for part in bracket.group(1).split(","))
    return names


def _table() -> dict[str, str]:
    return dict(ROW.findall(DOC.read_text()))


def test_every_extra_has_one_row() -> None:
    documented = ROW.findall(DOC.read_text())
    names = [name for name, _ in documented]
    assert len(names) == len(set(names)), "an extra is listed twice"
    assert set(names) == set(_extras()) - {"dev", "all"}


def test_the_all_column_matches_pyproject() -> None:
    extras = _extras()
    in_all = _provided(extras["all"])
    for name, column in _table().items():
        expected = "Yes" if _provided(extras[name]) <= in_all else "No"
        assert column == expected, f"`{name}` says {column}, pyproject says {expected}"


def test_all_has_no_platform_limited_packages() -> None:
    """The rule the page states: [all] installs on every supported platform."""
    limited = [requirement for requirement in _extras()["all"] if ";" in requirement]
    assert limited == []
