"""The Python 3.13 watch check passes only while pyQuil fails to install in the known way."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
check = runpy.run_path(str(ROOT / "tools/check_python313_restriction.py"))["check"]

KNOWN_ERROR = (
    "error: the configured Python interpreter version (3.13) is newer than PyO3's "
    "maximum supported version (3.12)\n"
    "hint: `quil` (v0.18.0) was included because `marqov[pyquil]` (v0.12.0) depends on "
    "`pyquil` (v4.23.0) which depends on `quil`\n"
)


def _report(tmp_path: Path, **result: object) -> Path:
    path = tmp_path / "report.json"
    row = {"profile": "pyquil", "install": "failed", "probe": "not_run", "tests": "not_run"}
    row.update(result)
    path.write_text(json.dumps({"results": [row]}))
    return path


def test_the_known_pyquil_install_failure_passes(tmp_path: Path) -> None:
    assert check(_report(tmp_path, install_error=KNOWN_ERROR)) == []


def test_a_successful_install_fails_and_says_to_qualify_it(tmp_path: Path) -> None:
    problems = check(_report(tmp_path, install="passed"))
    assert len(problems) == 1
    assert "now installs on Python 3.13" in problems[0]


def test_an_install_failure_from_another_cause_fails(tmp_path: Path) -> None:
    problems = check(_report(tmp_path, install_error="error: No solution found for numpy"))
    assert len(problems) == 1
    assert "not the known pyQuil" in problems[0]


def test_a_runner_error_fails(tmp_path: Path) -> None:
    problems = check(_report(tmp_path, install="not_run", runner_error="venv creation failed: 2"))
    assert len(problems) == 1
    assert "venv creation failed" in problems[0]


def test_an_empty_report_fails(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"results": []}))
    assert check(path) == ["report.json has no results"]


@pytest.mark.parametrize("missing", [True, False])
def test_main_exit_code(tmp_path: Path, missing: bool) -> None:
    main = runpy.run_path(str(ROOT / "tools/check_python313_restriction.py"))["main"]
    path = _report(tmp_path, install="passed" if missing else "failed", install_error=KNOWN_ERROR)
    assert main([str(path)]) == (1 if missing else 0)
