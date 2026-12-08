"""Check that a Python 3.13 profile still fails only on the known pyQuil restriction.

Reads a ``report.json`` written by ``tools/qualify_python.py`` for the pyquil,
rigetti or all profile. Passes while every install fails because pyQuil pulls
in a ``quil`` release that cannot build on Python 3.13 (see
docs/python-compatibility.md). Fails when an install succeeds, so the profile
can be qualified and moved into the required gate, and when it fails for any
other reason, so a new problem is not hidden behind the known one.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# uv's resolution hint for the known chain: marqov[...] -> pyquil -> quil.
KNOWN_FAILURE = re.compile(r"`quil` \(v[^)]*\) was included because .* depends on `pyquil`")


def check(report_path: Path) -> list[str]:
    """Return one problem per profile that is not in the known restricted state."""
    results = json.loads(Path(report_path).read_text())["results"]
    if not results:
        return [f"{Path(report_path).name} has no results"]
    problems = []
    for row in results:
        profile = row["profile"]
        if row.get("runner_error"):
            problems.append(f"{profile}: the qualification runner failed: {row['runner_error']}")
        elif row["install"] == "passed":
            problems.append(
                f"{profile}: now installs on Python 3.13. Qualify it and move it into the "
                "required gate (docs/python-compatibility.md)."
            )
        elif not KNOWN_FAILURE.search(row.get("install_error", "")):
            problems.append(
                f"{profile}: the install failed, but not the known pyQuil failure. "
                "See install_error in the evidence artifact."
            )
    return problems


def main(argv: list[str]) -> int:
    problems = check(Path(argv[0]))
    for problem in problems:
        print(f"::error::{problem}")
    if not problems:
        print("Still restricted by pyQuil on Python 3.13, as documented.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
