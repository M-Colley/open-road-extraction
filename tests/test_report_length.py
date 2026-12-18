"""Length limits of `docs/report.md` (`docs/progress.md`, Phase 6 decision 2).

The main text runs from the title through the acknowledgments, tables included, and holds at
most 12,000 words. A word is a run of non-space characters. HTML comments (the table markers) and
table separator rows are not counted. The references and the appendices follow `## References`
and are outside the limit. The abstract and the conclusion hold at most 150 words each.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPORT = Path(__file__).resolve().parents[1] / "docs" / "report.md"


def words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def main_text(text: str) -> str:
    body = re.sub(r"<!--.*?-->", " ", text[: text.index("## References")], flags=re.S)
    rows = body.splitlines()
    return "\n".join(x for x in rows if not re.fullmatch(r"\|?[\s:|-]+\|?", x.strip() or "x"))


def paragraph_after(text: str, heading: str) -> str:
    return text.split(f"{heading}\n\n", 1)[1].split("\n", 1)[0]


@pytest.fixture(scope="module")
def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def test_main_text_has_at_most_12000_words(report):
    n = words(main_text(report))
    assert n <= 12_000, f"the main text has {n} words"


@pytest.mark.parametrize("heading", ["## Abstract", "## 7 Conclusion"])
def test_abstract_and_conclusion_have_at_most_150_words(report, heading):
    n = words(paragraph_after(report, heading))
    assert n <= 150, f"{heading} has {n} words"


def test_markers_separator_rows_and_references_are_not_counted():
    text = (
        "# Title\n\n<!-- table: x -->\n| a | b |\n|---|:---:|\n| c | d |\n<!-- /table -->\n\n"
        "## References\n\nx y z\n"
    )
    # "# Title" gives 2 words and each table row 5 (the pipes count as words).
    assert words(main_text(text)) == 2 + 5 + 5
