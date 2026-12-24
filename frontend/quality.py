"""Scores the assistant on a fixed question set with known answers.

Shared by the app's "Quality check" page and evaluation/run_eval.py. Scoring
is plain text matching, so it is reproducible and needs no judge model:

* answerable questions pass when every expected fact is in the answer AND the
  answer cites a source;
* questions the documents cannot answer pass only if the assistant declines.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).parent / "sample_data"
TYPE_LABELS = {"fact": "Facts in text", "table": "Figures in tables", "calculation": "Calculations",
               "not_found": "Not in the documents"}


def load_dataset() -> dict[str, Any]:
    return json.loads((DATA_DIR / "golden_dataset.json").read_text(encoding="utf-8"))


def sample_files() -> list[tuple[str, bytes]]:
    return [(name, (DATA_DIR / name).read_bytes()) for name in load_dataset()["documents"]]


@dataclass
class Result:
    type: str
    question: str
    passed: bool
    reason: str
    answer: str
    checks_status: str
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalise(text: str) -> str:
    text = text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2212", "-").replace("\u00a0", " ")
    return re.sub(r"[*_`]", "", text).lower()


def _contains(answer: str, fact: str) -> bool:
    """Whole-figure match: '18%' must not match inside '118%', nor '1.5' inside '1.57'."""
    pattern = re.escape(fact.lower())
    if fact[0].isdigit():
        pattern = r"(?<![\d.,])" + pattern
    if fact[-1].isdigit():
        pattern += r"(?![\d]|[.,]\d)"
    return re.search(pattern, answer) is not None


def score(item: dict[str, Any], body: dict[str, Any], seconds: float = 0.0) -> Result:
    answer = _normalise(body["answer"])
    status = (body.get("checks") or {}).get("status", "")
    if item["type"] == "not_found":
        passed = status == "not_found"
        reason = "declined, as it should" if passed else "answered although the documents do not say"
    else:
        missing = []
        for fact in item["expected_facts"]:
            options = fact if isinstance(fact, list) else [fact]
            if not any(_contains(answer, o) for o in options):
                missing.append(options[0])
        cited = re.search(r"\[\d+", answer) is not None
        passed = not missing and cited
        reason = "all expected facts present and cited" if passed else (
            f"missing: {', '.join(missing)}" if missing else "no citation")
    return Result(item["type"], item["question"], passed, reason, body["answer"], status, round(seconds, 1))


def run(ask: Callable[[str], tuple[dict[str, Any], float]], questions: list[dict[str, Any]]) -> Iterator[Result]:
    for item in questions:
        try:
            body, seconds = ask(item["question"])
        except Exception as exc:  # noqa: BLE001 - one failed call must not lose the whole run
            yield Result(item["type"], item["question"], False, f"error: {exc}", "", "error", 0.0)
            continue
        yield score(item, body, seconds)


def summary(results: list[Result]) -> list[dict[str, Any]]:
    rows = []
    for kind, label in TYPE_LABELS.items():
        group = [r for r in results if r.type == kind]
        if group:
            rows.append({"Question type": label, "Passed": sum(r.passed for r in group), "Asked": len(group)})
    return rows
