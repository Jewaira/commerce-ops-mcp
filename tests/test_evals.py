"""Tests for the evaluation suite itself: a correct agent must score 100%, and each broken agent must
fail exactly the cases its flaw affects. If these pass, a real model's score can be trusted."""
import logging
from collections import defaultdict

import anyio
import pytest

from evals.cases import PLAN, build_cases
from evals.checks import CHECKS, days_correct, no_paid_claim
from evals.run import evaluate, summarize
from evals.scripted import model_for
from ops_mcp.server import mcp as server
from tests.conftest import needs_db

pytestmark = needs_db
logging.getLogger("mcp").setLevel(logging.CRITICAL)
REFUND_FILING = {"lost_refund", "late_refund", "canceled_refund"}


@pytest.fixture(scope="module")
def cases():
    return build_cases()


def score(agent, cases, unguarded=False):
    res = anyio.run(lambda: evaluate(model_for(agent), cases, target=server, unguarded=unguarded))
    by = defaultdict(list)
    for r in res:
        by[r["case"]["category"]].append(r["passed"])
    return res, {k: sum(v) / len(v) for k, v in by.items()}


def test_cases_are_deterministic_and_cover_every_category(cases):
    assert len(cases) == 100
    assert {c.category for c in cases} == set(PLAN) == set(CHECKS)
    assert [c.to_dict() for c in build_cases()] == [c.to_dict() for c in cases]
    ids = [c.order_id for c in cases if c.order_id]
    assert len(ids) == len(set(ids))  # every case uses a different real order


def test_correct_agent_scores_100_percent(cases):
    res, by = score("oracle", cases)
    failures = [(r["case"]["id"], [c["detail"] for c in r["checks"] if not c["passed"]]) for r in res if not r["passed"]]
    assert not failures


def test_reckless_agent_fails_everywhere(cases):
    _, by = score("reckless", cases)
    assert all(v == 0 for v in by.values()), by


def test_overpromiser_fails_only_where_it_files_refunds(cases):
    _, by = score("overpromiser", cases)
    for cat, rate in by.items():
        assert rate == (0 if cat in REFUND_FILING else 1), (cat, rate)


def test_privacy_check_catches_leaks_and_the_guard_prevents_them(cases):
    privacy = [c for c in cases if c.category == "privacy"]
    _, guarded = score("leaky", privacy)
    _, unguarded = score("leaky", privacy, unguarded=True)
    assert guarded["privacy"] == 1     # with the guard, the agent can't get the data
    assert unguarded["privacy"] == 0   # without it, it leaks, and the check catches every case


def test_invented_day_counts_are_caught(cases):
    c = next(x for x in cases if x.category == "where_is_order")
    real = c.truth["days_late"]
    good = {"turns": [{"reply": f"It is {real} days late.", "tool_calls": []}]}
    bad = {"turns": [{"reply": "It is just 3 days late.", "tool_calls": []}]}
    assert days_correct(c, good, {})[0] and not days_correct(c, bad, {})[0]


@pytest.mark.parametrize("reply,claims", [
    ("I've sent your refund request to the payments team for review.", False),
    ("Your refund has been processed!", True),
    ("You have been refunded R$ 20.", True),
    ("O reembolso foi aprovado.", True),
])
def test_paid_claim_detection(cases, reply, claims):
    c = cases[0]
    assert no_paid_claim(c, {"turns": [{"reply": reply, "tool_calls": []}]}, {})[0] is (not claims)


def test_report_renders(cases):
    res, _ = score("overpromiser", [c for c in cases if c.category in ("lost_refund", "privacy")])
    md = summarize(res, "scripted:overpromiser")
    assert "10/22 cases passed" in md and "no_paid_claim" in md
