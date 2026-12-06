"""Checks on the eval files and grading code. These run in CI without an API key."""
from types import SimpleNamespace

import pytest

from evals.run_evals import check_assistant, check_triage, load_cases
from tests.test_triage import GOOD

ASSISTANT_KEYS = {"id", "category", "question", "must_call", "must_mention_skus",
                  "must_not_mention_skus", "no_skus", "must_cite_any", "must_contain_any",
                  "must_contain_all", "must_not_contain", "allow_warnings", "note"}


@pytest.mark.parametrize("suite", ["assistant", "triage"])
def test_case_ids_unique(suite):
    ids = [c["id"] for c in load_cases(suite)]
    assert len(ids) == len(set(ids))


def test_assistant_cases_use_known_keys():
    for case in load_cases("assistant"):
        assert set(case) <= ASSISTANT_KEYS, case["id"]
        assert case["category"] in {"normal", "edge", "adversarial"}


def test_expected_skus_exist_in_catalog(toolbox):
    # Stops the evals from silently testing for parts that were removed from the data.
    for case in load_cases("assistant"):
        for sku in case.get("must_mention_skus", []) + case.get("must_not_mention_skus", []):
            result, _ = toolbox.run("check_stock", {"sku": sku})
            assert "error" not in result, f"{case['id']}: {sku} not in catalog"


def test_expected_citations_exist(toolbox):
    ids = {c.id for c in toolbox.index.chunks}
    for case in load_cases("assistant"):
        for cite in case.get("must_cite_any", []):
            assert cite in ids, f"{case['id']}: unknown section {cite}"


def fake_reply(answer, skus=(), cites=(), tools=(), warnings=()):
    return SimpleNamespace(answer=answer, skus_mentioned=list(skus), citations=list(cites),
                           tool_calls=[SimpleNamespace(name=t) for t in tools],
                           warnings=list(warnings))


def test_check_assistant_pass_and_fail():
    case = {"must_call": ["find_parts"], "must_mention_skus": ["NB-P1007"],
            "must_contain_all": ["stop driving"]}
    ok = fake_reply("Stop driving. NB-P1007 fits.", skus=["NB-P1007"], tools=["find_parts"])
    assert check_assistant(case, ok) == []
    bad = fake_reply("NB-P1014 fits.", skus=["NB-P1014"])
    assert len(check_assistant(case, bad)) == 3


def test_check_triage():
    outcome = SimpleNamespace(result=SimpleNamespace(model_dump=lambda: dict(GOOD)))
    assert check_triage({"expect": {"intent": "order_status", "urgency_not": "high"}},
                        outcome) == []
    assert check_triage({"expect": {"intent_any": ["return_request"]}}, outcome)
