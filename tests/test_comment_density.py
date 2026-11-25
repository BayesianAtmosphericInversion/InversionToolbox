"""
Comment density of the models, general utilities and scripts.

Density = (comment + docstring lines) / (code + comment + docstring lines), counted over
src/inversion_toolbox/models, src/inversion_toolbox/general_utils and scripts together. Every line counts once: a line with code and
a trailing comment is a code line; blank lines are left out, except blank lines inside a
docstring, which count as docstring. The density must lie within [MIN_DENSITY, MAX_DENSITY]:
enough documentation to audit the equations against the articles, but not so much that the
code gets buried in it.
"""

import io
import tokenize
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MEASURED_DIRS = ["src/inversion_toolbox/models", "src/inversion_toolbox/general_utils", "scripts"]
MIN_DENSITY = 0.30
MAX_DENSITY = 0.60

# tokens that only carry layout, not content
LAYOUT_TOKENS = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}


def is_standalone_string(tokens, index, previous_type):
    """True if tokens[index] is a string that forms a whole statement, i.e. a docstring."""
    if previous_type not in (None, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
        return False
    following = next((t for t in tokens[index + 1:] if t.type not in (tokenize.NL, tokenize.COMMENT)), None)
    return following is not None and following.type in (tokenize.NEWLINE, tokenize.ENDMARKER)


def count_lines(source):
    """Return (code lines, comment + docstring lines) of Python source text."""
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    code_rows, documentation_rows = set(), set()
    previous_type = None

    for index, token in enumerate(tokens):
        rows = range(token.start[0], token.end[0] + 1)
        if token.type == tokenize.COMMENT:
            documentation_rows.add(token.start[0])
        elif token.type == tokenize.STRING and is_standalone_string(tokens, index, previous_type):
            documentation_rows.update(rows)
        elif token.type not in LAYOUT_TOKENS:
            code_rows.update(rows)
        if token.type not in (tokenize.NL, tokenize.COMMENT):
            previous_type = token.type

    # a line holding code and a trailing comment is a code line
    return len(code_rows), len(documentation_rows - code_rows)


def count_lines_in(directories):
    """Sum of (code lines, comment + docstring lines) over all .py files in the directories."""
    code, documentation = 0, 0
    for directory in directories:
        for path in sorted((REPO_ROOT / directory).rglob("*.py")):
            file_code, file_documentation = count_lines(path.read_text(encoding="utf-8"))
            code += file_code
            documentation += file_documentation
    return code, documentation


EXAMPLE = '''"""Module docstring."""

# own-line comment
def f(x):
    """
    Function docstring.

    """
    y = x + 1  # trailing comment: still a code line
    s = "a string value is code, not documentation"
    return y, s
'''


def test_count_lines_classifies_code_comments_and_docstrings():
    """The counter splits a small example into its code and documentation lines."""
    # code: def, y = ..., s = ..., return; documentation: module docstring, comment, 4 docstring lines
    assert count_lines(EXAMPLE) == (4, 6)


def test_comment_density_of_models_utils_and_scripts():
    """The comment density of models + general_utils + scripts lies within [MIN_DENSITY, MAX_DENSITY]."""
    code, documentation = count_lines_in(MEASURED_DIRS)
    density = documentation / (code + documentation)

    assert MIN_DENSITY <= density <= MAX_DENSITY, (
        f"Comment density {density:.2%} ({documentation} of {code + documentation} lines) of "
        f"{', '.join(MEASURED_DIRS)} is outside [{MIN_DENSITY:.0%}, {MAX_DENSITY:.0%}]"
    )
