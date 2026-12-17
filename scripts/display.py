"""Small formatting helpers for the notebook. All plots are drawn in its cells."""
from pathlib import Path
import json

from IPython.display import Markdown


def result(filename):
    return json.loads((Path("results") / filename).read_text(encoding="utf-8"))


def table(headings, rows):
    """Render a compact Markdown table with numeric columns right aligned."""
    rows = list(rows)
    if any(len(row) != len(headings) for row in rows):
        raise ValueError("Inconsistent row length")
    alignment = [":---"] + ["---:"] * (len(headings) - 1)
    return Markdown("\n".join("| " + " | ".join(map(str, row)) + " |"
                              for row in [headings, alignment, *rows]))


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"
