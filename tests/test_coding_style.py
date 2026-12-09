"""
Coding style: Pylint score of the package, scripts and tests.

Pylint runs with the project configuration ([tool.pylint.*] in pyproject.toml), which encodes
the toolbox's notation (see "Coding style and principles" in CODE_STYLE.md). The combined score of
src/inversion_toolbox, scripts and tests must not drop below MIN_SCORE.

Skipped when pylint is not installed (it comes with the test extra: pip install -e ".[test]").
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pylint")

REPO_ROOT = Path(__file__).resolve().parents[1]
LINTED_PATHS = ["src/inversion_toolbox", "scripts", "tests"]
MIN_SCORE = 9.0


def test_pylint_score_meets_minimum():
    """The Pylint score with the project configuration is at least MIN_SCORE."""
    result = subprocess.run(
        [sys.executable, "-m", "pylint", *LINTED_PATHS, "--rcfile=pyproject.toml", "--score=y"],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )

    match = re.search(r"rated at (-?\d+(?:\.\d+)?)/10", result.stdout)
    assert match is not None, f"Pylint did not report a score:\n{result.stdout}\n{result.stderr}"

    score = float(match.group(1))
    # the full Pylint report shows which messages pulled the score down
    assert score >= MIN_SCORE, f"Pylint score {score:.2f} is below {MIN_SCORE}:\n{result.stdout}"
