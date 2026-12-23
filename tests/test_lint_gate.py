"""Lint is a required check, and runs pinned tool versions."""

import tomllib
from importlib import import_module
from pathlib import Path

yaml = import_module("yaml")

ROOT = Path(__file__).resolve().parents[1]


def test_lint_is_required_by_the_ci_success_gate() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    assert "lint" in jobs["ci-success"]["needs"]
    assert not jobs["lint"].get("continue-on-error", False)
    steps = " ".join(step.get("run", "") for step in jobs["lint"]["steps"])
    assert "ruff check ." in steps
    assert "mypy marqov" in steps


def test_ruff_and_mypy_are_pinned_exactly() -> None:
    dev = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["dev"]
    pins = {spec.split("==")[0]: spec for spec in dev if spec.startswith(("ruff", "mypy"))}
    assert set(pins) == {"ruff", "mypy"}
    assert all("==" in spec for spec in pins.values()), pins
