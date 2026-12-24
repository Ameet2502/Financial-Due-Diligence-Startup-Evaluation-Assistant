"""Finds borderless financial tables (income statements, balance sheets) from
word positions alone.

Filings usually print statements without ruled lines. PyMuPDF finds those with
an ML layout model that needs about 300 MB of RAM, too much for a small server,
and its model-free text mode merges the table with the prose around it. The
shape we need is simple: consecutive lines that start with a label and
continue with numbers lined up in columns.
"""

from __future__ import annotations

import re

import pymupdf

BBox = tuple[float, float, float, float]
Cell = tuple[float, float, str]  # x0, x1, text

NUMERIC_CELL = re.compile(
    r"^[$\u20ac\u00a3\u20b9(+\u2212-]*\s*\d[\d,.]*\s*(?:%|x|bps|m|bn|k)?\)?%?$|^[-\u2013\u2014]$", re.I)
_CURRENCY = re.compile(r"^\(?[$\u20ac\u00a3\u20b9]$")
_LABEL = re.compile(r"[A-Za-z]{3}")
_MIN_ROWS = 3


class _Line:
    def __init__(self, words: list[tuple]) -> None:
        words = sorted(words, key=lambda w: w[0])
        self.y0 = min(w[1] for w in words)
        self.y1 = max(w[3] for w in words)
        gap = 0.7 * (self.y1 - self.y0)  # wider than a space, narrower than a column gap
        self.cells: list[Cell] = []
        for x0, _, x1, _, text, *_ in words:
            last = self.cells[-1] if self.cells else None
            if last and (x0 - last[1] < gap or _CURRENCY.match(last[2])):
                self.cells[-1] = (last[0], x1, f"{last[2]} {text}")
            else:
                self.cells.append((x0, x1, text))

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def is_data(self) -> bool:
        return (len(self.cells) >= 2 and bool(_LABEL.search(self.cells[0][2]))
                and all(NUMERIC_CELL.match(c[2]) for c in self.cells[1:]))


def _lines(page: pymupdf.Page, exclude: list[BBox]) -> list[_Line]:
    rows: list[list[tuple]] = []
    for w in sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        mid_x, mid_y = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if any(b[0] <= mid_x <= b[2] and b[1] <= mid_y <= b[3] for b in exclude):
            continue
        if rows and abs(mid_y - (rows[-1][0][1] + rows[-1][0][3]) / 2) < 3:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [_Line(r) for r in rows]


def _columns(rows: list[_Line]) -> list[list[float]]:
    """Merge the x-ranges of all numbers into columns."""
    columns: list[list[float]] = []
    for x0, x1, _ in sorted(c for row in rows for c in row.cells[1:]):
        if columns and x0 <= columns[-1][1]:
            columns[-1][1] = max(columns[-1][1], x1)
        else:
            columns.append([x0, x1])
    return columns


def _place(line: _Line, columns: list[list[float]], label_first: bool) -> list[str] | None:
    """Put a line's cells in the table's columns; None if they do not fit."""
    row = [""] * (len(columns) + 1)
    for i, (x0, x1, text) in enumerate(line.cells):
        if i == 0 and (label_first or x1 < columns[0][0]):
            row[0] = text
            continue
        overlap = [min(x1, c[1]) - max(x0, c[0]) for c in columns]
        best = max(range(len(columns)), key=overlap.__getitem__)
        if overlap[best] <= 0 or row[best + 1]:
            return None
        row[best + 1] = text
    return row


def find_borderless_tables(page: pymupdf.Page, exclude: list[BBox]) -> list[tuple[list[list[str]], BBox]]:
    """(rows, bbox) for each table, skipping the areas in `exclude`."""
    lines = _lines(page, exclude)
    tables = []
    i = 0
    while i < len(lines):
        if not lines[i].is_data():
            i += 1
            continue
        block, last = [lines[i]], i
        for j in range(i + 1, len(lines)):
            if lines[j].y0 - lines[j - 1].y1 > 1.8 * lines[j].height or j - last > 2:
                break  # a real gap, or too many lines without numbers
            if lines[j].is_data():
                block += lines[last + 1 : j + 1]  # keeps sub-headings between the rows
                last = j
        data = [ln for ln in block if ln.is_data()]
        start = i
        i = last + 1
        if len(data) < _MIN_ROWS:
            continue
        columns = _columns(data)
        rows = [_place(ln, columns, label_first=True) for ln in block]
        top = block[0].y0
        above: list[list[str]] = []
        for header in reversed(lines[max(start - 2, 0) : start]):  # column names, maybe over a sub-heading
            placed = _place(header, columns, label_first=False) if header.y1 >= top - 2.5 * header.height else None
            if placed is None:
                break
            above.insert(0, placed)
            top = header.y0
            if any(placed[1:]):
                rows = above + rows
                break
        else:
            top = block[0].y0
        if any(r is None for r in rows):
            continue
        x0 = min(c[0] for ln in block for c in ln.cells)
        x1 = max(c[1] for ln in block for c in ln.cells)
        tables.append(([r for r in rows if r], (x0, top, x1, block[-1].y1)))
    return tables
