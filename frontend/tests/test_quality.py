from __future__ import annotations

import quality


def _item(**kw):  # noqa: ANN003, ANN202
    return {"type": "fact", "question": "q", "expected_facts": ["18%", ["1.50", "1.5"]], **kw}


def test_dataset_is_well_formed() -> None:
    data = quality.load_dataset()
    assert len(data["questions"]) >= 40
    assert len({q["question"] for q in data["questions"]}) == len(data["questions"])
    assert {q["type"] for q in data["questions"]} == set(quality.TYPE_LABELS)
    assert all(content.startswith(b"%PDF") for _, content in quality.sample_files())
    for q in data["questions"]:
        assert q["type"] == "not_found" or (q["expected_facts"] and q["source"])


def test_scoring_needs_all_facts_and_a_citation() -> None:
    ok = {"answer": "**18%** and 1.5x [1]", "checks": {"status": "verified"}}
    assert quality.score(_item(), ok).passed
    assert not quality.score(_item(), {"answer": "18% and 1.5x"}).passed
    assert "missing: 18%" in quality.score(_item(), {"answer": "118% and 1.5x [1]"}).reason
    assert not quality.score(_item(), {"answer": "18% and 1.57x [1]"}).passed


def test_unanswerable_question_passes_only_when_declined() -> None:
    item = {"type": "not_found", "question": "q"}
    assert quality.score(item, {"answer": "no", "checks": {"status": "not_found"}}).passed
    assert not quality.score(item, {"answer": "The CEO is Bob [1]", "checks": {"status": "verified"}}).passed


def test_one_failed_call_does_not_stop_the_run() -> None:
    def ask(question: str):  # noqa: ANN202
        raise RuntimeError("busy")

    results = list(quality.run(ask, [_item(), _item()]))
    assert len(results) == 2 and not any(r.passed for r in results)
    assert quality.summary(results) == [{"Question type": "Facts in text", "Passed": 0, "Asked": 2}]
