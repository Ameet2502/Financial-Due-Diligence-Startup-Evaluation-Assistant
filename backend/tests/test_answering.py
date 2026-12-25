"""Calculator, figure checks and the not-found path."""

from __future__ import annotations

import json

import pytest

from app.answering.calculator import CALC_FAILED_TEXT, CalcStream, CalculationError, evaluate, run_marker
from app.answering.verify import NOT_FOUND_SENTENCE, check_answer, is_not_found
from app.ingestion.chunking import ParentChildChunker
from app.ingestion.pdf import extract_blocks
from app.llm.prompts import ANSWER_SYSTEM
from app.models import ContentType
from tests.conftest import FIXTURES
from tests.test_integration import _ready_memo

# ------------------------------------------------------------------------ calculator


@pytest.mark.parametrize(("expr", "value"), [
    ("620000 - 410000", 210000), ("(8.4 - 4.1) / 4.1 * 100", 104.878), ("$1,200,000 / 4", 300000),
    ("-5 + 2", -3), ("(412600 / 331200) ** (1/2) - 1", 0.11614), ("3,800,000 ÷ 210,000", 18.095),
])
def test_evaluate(expr: str, value: float) -> None:
    assert evaluate(expr)[0] == pytest.approx(value, rel=1e-4)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('id')", "abs(1)", "1/0", "9**9**9", "a+1", "1 if 1 else 2", "", "2**99", "[1][0]",
    "True + 1", "1e300*1e300", "(" * 300 + "1" + ")" * 300,
])
def test_evaluate_rejects_everything_else(expr: str) -> None:
    with pytest.raises(CalculationError):
        evaluate(expr)


@pytest.mark.parametrize(("marker", "text"), [
    ("{{calc: 3800000 / 210000 | 1}}", "18.1"), ("{{calc: 620000-410000}}", "210,000"), ("{{calc: 1/3}}", "0.33"),
    ("{{calc: 2.5 | 0}}", "3"), ("{{calc: 0 - 0.001 | 1}}", "0.0"), ("{{calc: 1/0 | 1}}", CALC_FAILED_TEXT),
    ("{{something else}}", CALC_FAILED_TEXT),
])
def test_run_marker(marker: str, text: str) -> None:
    assert run_marker(marker).text == text


@pytest.mark.parametrize("size", [1, 2, 3, 7, 500])
def test_stream_is_the_same_however_tokens_are_cut(size: int) -> None:
    raw = "Net burn is ${{calc: 620000 - 410000 | 0}} [1]. Runway {{ calc : 3800000/210000|1 }} months. {ok}"
    calc = CalcStream()
    out = "".join(calc.feed(raw[i:i + size]) for i in range(0, len(raw), size)) + calc.finish()
    assert out == "Net burn is $210,000 [1]. Runway 18.1 months. {ok}"
    assert [c.text for c in calc.calculations] == ["210,000", "18.1"]


def test_unclosed_marker_never_leaks_or_hangs() -> None:
    calc = CalcStream()
    assert calc.feed("A {{calc: 1+") + calc.finish() == f"A {CALC_FAILED_TEXT}"
    calc = CalcStream()
    out = calc.feed("{{" + "x" * 1000) + calc.finish()
    assert "{{" not in out and len(calc.calculations) == 1


def test_prompt_shows_the_marker_syntax_the_parser_accepts() -> None:
    examples = [line for line in ANSWER_SYSTEM.splitlines() if "{{calc:" in line and "EXPRESSION" not in line]
    assert len(examples) == 3
    calc = CalcStream()
    text = calc.feed("\n".join(examples))
    assert "$210,000 a month" in text and "104.9%" in text and "3.0x EBITDA" in text


# ------------------------------------------------------------------------ figure checks

SOURCE = ["Gross burn is $620,000 against MRR of $410,000. Cash is $3.8 million. Margin was 61.4%."]


@pytest.mark.parametrize("size", [1, 2, 3, 7, 500])
@pytest.mark.parametrize(("raw", "expected"), [
    ("Coverage is ${{calc: 35112 / 9840 | 2}}x [2].", "Coverage is 3.57x [2]."),
    ("They own ${{calc: 25 / 120 * 100 | 2}}% [1]", "They own 20.83% [1]"),
    ("₹ {{calc: 1 / 4 * 100 | 0}} percent", "25 percent"),
    ("${{calc: 7 / 2 | 1}}x", "3.5x"),
    ("EBITDA is ${{calc: 35112 + 17350 | 0}} thousand [1].", "EBITDA is $52,462 thousand [1]."),
    ("$5 {{calc: 1 + 1 | 0}} ${{calc: 2 + 2 | 0}}", "$5 2 $4"),
    ("Net ${{calc: 9 - 2 | 0}}{{calc: 1 + 1 | 0}}%", "Net $72%"),
    ("Costs ${{calc: 9 - 2 | 0}} xylophones, $", "Costs $7 xylophones, $"),
    ("Broken ${{calc: 1+", f"Broken ${CALC_FAILED_TEXT}"),
])
def test_ratios_lose_a_stray_currency_sign_and_money_keeps_it(raw: str, expected: str, size: int) -> None:
    calc = CalcStream()
    assert "".join(calc.feed(raw[i:i + size]) for i in range(0, len(raw), size)) + calc.finish() == expected


def _calc(raw: str) -> tuple[str, list]:
    calc = CalcStream()
    return calc.feed(raw) + calc.finish(), calc.calculations


def test_correct_answer_is_verified() -> None:
    answer, calcs = _calc("Net burn is $620,000 - $410,000 = ${{calc: 620000 - 410000 | 0}} [1]. "
                          "With $3.8M in cash [1], runway is {{calc: 3800000 / (620000 - 410000) | 1}} months.")
    checks = check_answer(answer, "Runway?", SOURCE, calcs)
    assert checks.status == "verified", checks
    assert [c["result"] for c in checks.calculations] == ["210,000", "18.1"]


@pytest.mark.parametrize(("answer", "bad"), [
    ("Gross burn is $630,000 [1].", "$630,000"), ("Margin was 64% [1].", "64%"),
    ("Cash is $3.8 billion [1].", "$3.8 billion"), ("There are 47 customers [1].", "47"),
])
def test_wrong_figures_are_flagged(answer: str, bad: str) -> None:
    checks = check_answer(answer, "?", SOURCE, [])
    assert checks.status == "review" and checks.unverified_numbers == [bad]


@pytest.mark.parametrize("answer", [
    "Margin was 61% [1].", "Cash is $3.80 million [1].", "Cash is $3,800,000 [1].",
    "1. Burn is $620K [1]\n2. As of June 30, 2026 [1]", "In FY2025 the 3 main points, see page 14 [1].",
])
def test_harmless_formatting_is_not_flagged(answer: str) -> None:
    assert check_answer(answer, "?", SOURCE, []).unverified_numbers == []


def test_calculation_with_invented_input_is_flagged() -> None:
    answer, calcs = _calc("Runway is {{calc: 5000000 / 210000 | 1}} months [1].")
    checks = check_answer(answer, "?", SOURCE, calcs)
    assert checks.status == "review" and checks.calculations[0]["inputs_verified"] is False


def test_calculations_written_in_millions_or_thousands() -> None:
    deal = ["Proceeds of $25.0 million at a pre-money valuation of $95.0 million."]
    answer, calcs = _calc("Post-money is ${{calc: 25 + 95 | 0}} million [1].")
    assert check_answer(answer, "?", deal, calcs).status == "verified"
    table = ["($ in thousands)\nOperating income | 35,112\nD&A | 17,350"]
    for text in ("EBITDA is ${{calc: 35112 + 17350 | 0}} thousand, or $52.5 million [1].",
                 "EBITDA is ${{calc: (35112 + 17350) / 1000 | 1}} million [1]."):
        answer, calcs = _calc(text)
        assert check_answer(answer, "?", table, calcs).status == "verified", text


def test_tables_in_thousands_match_millions() -> None:
    table = ["Income statement ($ in thousands)\n | FY2025\nRevenue | 412,600\nD&A | 17,350"]
    assert check_answer("Revenue was $412.6 million [1].", "?", table, []).status == "verified"
    assert check_answer("Revenue was $412.6 million [1].", "?", ["Revenue | 412,600"], []).status == "review"


def test_citations_must_exist() -> None:
    assert check_answer("Burn is $620,000 [4].", "?", SOURCE, []).invalid_citations == [4]
    assert check_answer("Burn is $620,000.", "?", SOURCE, []).uncited is True


def test_not_found_detection() -> None:
    assert is_not_found(NOT_FOUND_SENTENCE)
    assert is_not_found("The documents do not mention a CEO.")
    assert not is_not_found("Revenue was $8.4 million [1]. The documents do not mention FY2028.")
    assert not is_not_found("Burn is $620,000 [1].")


# ------------------------------------------------------------------------ tables


def test_borderless_statement_keeps_rows_caption_and_units() -> None:
    blocks, pages = extract_blocks((FIXTURES / "sample_annual_report.pdf").read_bytes())
    assert pages == 3
    tables = [b for b in blocks if b.content_type == ContentType.TABLE]
    income = next(b for b in tables if "Net income" in b.text)
    assert "Operating income | 35,112 | 26,298 | 18,900" in income.text
    assert "Income Statement ($ in thousands)" in income.caption
    assert any("Goodwill | 48,000 | 48,000" in b.text for b in tables)
    _, children = ParentChildChunker(child_tokens=60, child_overlap=10, parent_tokens=200).split([income])
    assert len(children) > 1 and all("in thousands" in c.content for c in children)


def test_no_text_is_lost_and_table_cells_are_not_duplicated() -> None:
    import re

    import pymupdf

    for name in ("sample_annual_report.pdf", "sample_startup_memo.pdf", "sample_term_sheet.pdf"):
        content = (FIXTURES / name).read_bytes()
        blocks, _ = extract_blocks(content)
        extracted = " ".join(f"{b.caption} {b.text}" for b in blocks)
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            original = " ".join(page.get_text() for page in doc)
        assert set(re.findall(r"[\w,.%$]+", original)) <= set(re.findall(r"[\w,.%$]+", extracted)), name
    narrative = " ".join(b.text for b in blocks if b.content_type == ContentType.NARRATIVE)
    assert "Working capital" not in narrative  # lives in the table chunk only


def test_prose_is_not_mistaken_for_a_table() -> None:
    blocks, _ = extract_blocks((FIXTURES / "sample_startup_memo.pdf").read_bytes())
    assert sum(b.content_type == ContentType.TABLE for b in blocks) == 1


# ------------------------------------------------------------------------ whole pipeline


def _answer_with(client, text: str):  # noqa: ANN001, ANN202
    client.app.state.services.chat.stream = lambda messages: iter([text[i:i + 5] for i in range(0, len(text), 5)])
    return client.post("/api/v1/query", json={"question": "What is the net burn and runway?"}).json()


def test_api_computes_and_verifies(client, memo_pdf: bytes) -> None:  # noqa: ANN001
    _ready_memo(client, memo_pdf)
    body = _answer_with(client, "Net burn is ${{calc: 620000 - 410000 | 0}} a month [1].")
    assert body["answer"] == "Net burn is $210,000 a month [1]."
    assert body["checks"]["status"] == "verified"
    assert body["checks"]["calculations"][0]["expression"] == "620000 - 410000"
    body = _answer_with(client, "Net burn is $999,000 a month [1].")
    assert body["checks"]["status"] == "review" and body["checks"]["unverified_numbers"] == ["$999,000"]


def test_streamed_done_event_carries_checks(client, memo_pdf: bytes) -> None:  # noqa: ANN001
    _ready_memo(client, memo_pdf)
    client.app.state.services.chat.stream = lambda messages: iter(["Burn {{calc: 1", "+1 | 0}} [1]"])
    with client.stream("POST", "/api/v1/query/stream", json={"question": "Burn?"}) as resp:
        events = [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]
    assert "{{" not in "".join(e["text"] for e in events if e["type"] == "token")
    assert events[-1]["answer"] == "Burn 2 [1]" and events[-1]["checks"]["calculations"]


def test_model_refusal_is_audited_as_no_context(client, memo_pdf: bytes, clean_db: str) -> None:  # noqa: ANN001
    import psycopg

    _ready_memo(client, memo_pdf)
    assert _answer_with(client, NOT_FOUND_SENTENCE)["checks"]["status"] == "not_found"
    with psycopg.connect(clean_db) as conn:
        assert conn.execute("select status from public.query_log").fetchone()[0] == "no_context"


def test_off_topic_question_never_reaches_the_model(client, memo_pdf: bytes) -> None:  # noqa: ANN001
    _ready_memo(client, memo_pdf)
    services = client.app.state.services
    services.reranker.calibrated = True  # the fake scores by word overlap
    services.settings.min_relevance_score = 1.0
    services.chat.stream = lambda messages: pytest.fail("the model was called")
    try:
        body = client.post("/api/v1/query", json={"question": "sourdough bread"}).json()
        assert body["sources"] == [] and body["checks"]["status"] == "not_found"
    finally:
        services.reranker.calibrated = False
