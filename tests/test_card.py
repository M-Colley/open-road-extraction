from pathlib import Path

import pandas as pd

from orx.data.card import MARKER, class_tables, fill, md, tables

ROOT = Path(__file__).resolve().parents[1]


def test_md():
    out = md(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
    assert out.splitlines() == ["| a | b |", "|---|---|", "| 1 | x |", "| 2 | y |"]


def test_fill_replaces_known_tables_only():
    text = (
        "intro\n<!-- table: A -->\nold\n<!-- /table -->\nmiddle\n"
        "<!-- table: B -->\nkeep\n<!-- /table -->\nend\n"
    )
    out = fill(text, {"A": "| new |"})
    assert out == text.replace("old", "| new |")
    assert fill(out, {"A": "| new |"}) == out


def test_class_tables_ignore_row_order():
    cl = pd.read_csv(ROOT / "results" / "data" / "noise_by_class.csv")
    assert class_tables(cl) == class_tables(cl.sample(frac=1, random_state=0))


def test_card_matches_committed_results():
    """The tables of docs/data_card.md equal the tables built from results/data."""
    bodies = tables(ROOT / "results" / "data")
    text = (ROOT / "docs" / "data_card.md").read_text(encoding="utf-8")
    titles = [m.group(2) for m in MARKER.finditer(text)]
    assert set(bodies) <= set(titles)
    assert set(titles) - set(bodies) <= {"Sizes"}  # needs processed.parquet under ORX_DATA_DIR
    assert fill(text, bodies) == text
