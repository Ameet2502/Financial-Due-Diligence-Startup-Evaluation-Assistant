"""Checks a finished answer against its sources, with plain code.

A second model could be asked "is this answer right?", but it would cost
another call and could be wrong in the same way. For due diligence the
expensive mistake is a wrong figure, and figures can be checked exactly:

* every number in the answer must appear in a source (or the question), or be
  the result of a calculation whose inputs appear in a source;
* every [n] citation must point at a source that exists;
* an answer that states something must cite something.

The result is shown to the user ("all figures found in the sources" or "check
these: ..."). It does not prove the sentence around the number is right, so
the exact pages are always shown as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.answering.calculator import Calculation

NOT_FOUND_SENTENCE = "The provided documents don't contain enough information to answer that."
_NOT_FOUND = re.compile(
    r"\b(?:documents?|sources?)\b[^.]{0,40}\b(?:do(?:es)?\s?n[o']t|do(?:es)? not|did not)\b[^.]{0,30}"
    r"\b(?:contain|include|provide|mention|disclose|specify|state)", re.I)

_SCALE = {
    "k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9,
    "billion": 1e9, "tn": 1e12, "trillion": 1e12, "lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7,
}
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<currency>[$€£₹]|US\$|Rs\.?\s?)?\s?(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>%|percent\b|bps\b|x\b)|[\s-]?(?P<scale>thousand|million|billion|trillion|crores?|lakhs?|"
    r"mm|mn|bn|tn|cr|k|m|b)\b)?", re.I)
_CITATION = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_LIST_MARKER = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*])\s+", re.M)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE = re.compile(rf"\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b", re.I)
_PAGE_REF = re.compile(r"\b(?:pages?|pp?\.)\s?\d+(?:\s?[-\u2013]\s?\d+)?", re.I)
_TABLE_UNITS = {
    1e3: re.compile(r"\bin thousands\b|\$000|\b000s\b|'000", re.I),
    1e6: re.compile(r"\bin millions\b", re.I),
    1e7: re.compile(r"\bin crores?\b", re.I),
    1e5: re.compile(r"\bin lakhs?\b", re.I),
}
_FREE_CONSTANTS = {1.0, 2.0, 3.0, 4.0, 12.0, 52.0, 100.0, 360.0, 365.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e9}
_SMALL_COUNT = 10
_UNITS = (1.0, 1e3, 1e6, 1e9)  # a calculation may be written in thousands or millions


@dataclass
class Figure:
    text: str
    value: float
    tolerance: float  # half a unit in the last digit shown: 18.1 matches 18.095
    bare: bool  # no currency, percent or scale: may be a count or a year


@dataclass
class AnswerChecks:
    status: str  # "verified" | "review" | "not_found" | "no_figures"
    unverified_numbers: list[str] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    uncited: bool = False
    calculations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "unverified_numbers": self.unverified_numbers,
                "invalid_citations": self.invalid_citations, "uncited": self.uncited,
                "calculations": self.calculations}


def find_figures(text: str) -> list[Figure]:
    figures = []
    for m in _NUMBER.finditer(text):
        raw = m["num"].replace(",", "")
        scale = _SCALE.get((m["scale"] or "").lower(), 1.0)
        decimals = len(raw.partition(".")[2])
        figures.append(Figure(
            text=m.group(0).strip(), value=float(raw) * scale, tolerance=0.5 * 10.0**-decimals * scale,
            bare=not (m["currency"] or m["pct"] or m["scale"]),
        ))
    return figures


def _is_year(fig: Figure) -> bool:
    return fig.bare and fig.value == int(fig.value) and 1900 <= fig.value <= 2100 and "," not in fig.text


class SourceNumbers:
    """Every number in the sources, including table values given 'in thousands'."""

    def __init__(self, texts: list[str]) -> None:
        self.values: set[float] = set()
        for text in texts:
            units = [u for u, pattern in _TABLE_UNITS.items() if pattern.search(text)]
            for fig in find_figures(text):
                self.values.add(fig.value)
                if fig.bare or "," in fig.text or "$" in fig.text:
                    self.values.update(fig.value * u for u in units)

    def contains(self, value: float, tolerance: float) -> bool:
        slack = tolerance * (1 + 1e-9) + abs(value) * 1e-9
        return any(abs(abs(value) - v) <= slack for v in self.values)


def is_not_found(answer: str) -> bool:
    """The model declined: it says the documents lack the answer and cites nothing."""
    return bool(_NOT_FOUND.search(answer.replace("\u2019", "'"))) and not _CITATION.search(answer)


def check_answer(answer: str, question: str, source_texts: list[str],
                 calculations: list[Calculation]) -> AnswerChecks:
    if is_not_found(answer):
        return AnswerChecks("not_found")
    known = SourceNumbers([*source_texts, question])
    calc_rows, results = [], []
    for calc in calculations:
        ok = calc.result is not None and all(
            abs(v) in _FREE_CONSTANTS or any(known.contains(v * u, abs(v * u) * 1e-6) for u in _UNITS)
            for v in calc.inputs)
        calc_rows.append({"expression": calc.expression, "result": calc.text, "inputs_verified": ok})
        if ok and calc.result is not None:
            results.append(abs(calc.result))

    cited = [int(n) for group in _CITATION.findall(answer) for n in group.split(",")]
    invalid = sorted({n for n in cited if not 1 <= n <= len(source_texts)})
    body = _PAGE_REF.sub(" ", _DATE.sub(" ", _LIST_MARKER.sub("", _CITATION.sub(" ", answer))))
    unverified: list[str] = []
    checked = 0
    for fig in find_figures(body):
        if _is_year(fig) or (fig.bare and fig.value <= _SMALL_COUNT and fig.value == int(fig.value)):
            continue
        checked += 1
        # "25 + 95 = $120 million" and "52,462 (thousand) = $52.5 million" are both fine
        from_calc = any(abs(fig.value - r * u) <= fig.tolerance * (1 + 1e-6) + 1e-9 for r in results for u in _UNITS)
        if not from_calc and not known.contains(fig.value, fig.tolerance) and fig.text not in unverified:
            unverified.append(fig.text)
    uncited = not cited and bool(source_texts)
    failed_calc = any(c.result is None for c in calculations)
    if unverified or invalid or uncited or failed_calc or not all(r["inputs_verified"] for r in calc_rows):
        status = "review"
    else:
        status = "verified" if checked or calc_rows else "no_figures"
    return AnswerChecks(status, unverified, invalid, uncited, calc_rows)
