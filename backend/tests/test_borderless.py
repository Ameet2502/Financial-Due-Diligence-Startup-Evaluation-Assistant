"""Borderless financial tables, found without the ML layout model."""

from __future__ import annotations

import pymupdf
import pytest

from app.ingestion.borderless import find_borderless_tables


def _page(rows: list[tuple[str, ...]], right_edges=(72, 330, 400, 470)) -> pymupdf.Page:
    page = pymupdf.open().new_page()
    for n, row in enumerate(rows):
        for i, cell in enumerate(row):
            x = right_edges[i] - (pymupdf.get_text_length(cell, fontsize=10) if i else 0)
            page.insert_text((x, 100 + 15 * n), cell, fontsize=10)
    return page


def _tables(rows: list[tuple[str, ...]]) -> list[list[list[str]]]:
    return [t for t, _ in find_borderless_tables(_page(rows), [])]


def test_statement_with_headers_subheading_negatives_and_split_currency() -> None:
    [table] = _tables([
        ("", "FY25", "FY24"), ("Operating expenses:",), ("Salaries", "$ 1,200", "$ 900"),
        ("Rent", "(35)", "-"), ("Margin", "(5.2)%", "12%"), ("Total", "1,165", "900"),
    ])
    assert table == [["", "FY25", "FY24"], ["Operating expenses:", "", ""], ["Salaries", "$ 1,200", "$ 900"],
                     ["Rent", "(35)", "-"], ["Margin", "(5.2)%", "12%"], ["Total", "1,165", "900"]]


def test_missing_cells_stay_in_their_column() -> None:
    [table] = _tables([("Revenue", "100", "90", "80"), ("Grants", "", "5"), ("Costs", "60", "50", "40")])
    assert table[1] == ["Grants", "", "5", ""]


@pytest.mark.parametrize("rows", [
    [("Revenue in 2025 was 45 crore against 38 crore in 2024, up 18",),
     ("percent. Net burn fell to 12 lakh and the runway is 14 months.",),
     ("The company raised 20 crore in 2023 at a valuation of 100 crore.",)],
    [("Revenue", "100"), ("Costs", "60")],
])
def test_prose_and_short_lists_are_not_tables(rows) -> None:
    assert _tables(rows) == []


def test_ruled_areas_are_skipped() -> None:
    page = _page([("Revenue", "100"), ("Costs", "60"), ("Profit", "40")])
    assert find_borderless_tables(page, []) and not find_borderless_tables(page, [tuple(page.rect)])
