"""The rules that decide what a number may be used for."""
import itertools
import re

import numpy as np
import pytest

from p2predict import judgment as J
from tests.test_quality import _assert_clean

OK = {"status": "in_domain", "issues": [], "missing": []}
GAP = {"status": "unknown", "issues": [], "missing": ["Weight"]}
FAR = {"status": "out_of_domain", "missing": [],
       "issues": [{"feature": "Supplier", "detail": "'X' was never in the data"}]}
VERDICTS = ["trustworthy", "usable", "unknown", "unreliable", "insufficient_data", None]
RANGES = [(9.5, 10.5), (7, 14), (2, 50), (0.1, 1000), (None, None)]


def judge(low=9.5, high=10.5, domain=OK, verdict="trustworthy"):
    return J.judge_part(10.0, low, high, in_domain=domain, model_verdict=verdict)


def test_only_a_sound_model_with_a_tight_range_on_a_familiar_part_sets_a_target():
    allowed = [
        (r, d["status"], v) for r, d, v in itertools.product(RANGES, (OK, GAP, FAR), VERDICTS)
        if judge(*r, d, v)["decision"] == "benchmark"
    ]
    assert allowed == [((9.5, 10.5), "in_domain", "trustworthy")]


def test_a_worse_sign_never_raises_a_decision():
    rank = J.DECISIONS.index
    for r, d, v in itertools.product(RANGES, (OK, GAP, FAR), VERDICTS):
        here = rank(judge(*r, d, v)["decision"])
        assert here >= rank(judge(*r, d, "trustworthy")["decision"])
        assert here >= rank(judge(*r, OK, v)["decision"])
        assert here >= rank(judge(9.5, 10.5, d, v)["decision"])


def test_every_sentence_is_plain_and_keeps_its_own_rules():
    ratios = np.exp(np.random.default_rng(0).normal(0, 0.3, 200))
    for r, d, v in itertools.product(RANGES, (OK, GAP, FAR), VERDICTS):
        part = judge(*r, d, v)
        answers = [part] + [
            J.judge_quote(q, 10.0, part, ratios, in_domain=d, annual_volume=500)["judgment"]
            for q in (0.1, 6, 9, 10, 12, 30, 900)
        ]
        for a in answers:
            for text in (a["say_to_user"], a["next_step"]):
                _assert_clean(text)
                assert "overcharg" not in text and "nan" not in text.lower()
            assert a["never_say"]


def test_no_price_is_given_for_a_part_outside_the_data():
    say = judge(domain=FAR)["say_to_user"]
    assert "never in the data" in say and not re.search(r"\b10(\.00)?\b", say)
    quote = J.judge_quote(12, 10.0, judge(domain=FAR), np.ones(100), in_domain=FAR)
    assert quote["position"] == "cannot_judge" and quote["gap"] is None
    assert "10.00" not in quote["judgment"]["say_to_user"]


def test_an_absurd_range_is_not_read_out():
    assert "1,000" not in judge(0.1, 1000)["say_to_user"]
    assert J.usable_range(10, 0.1, 1000) is None
    assert J.usable_range(10, 9, 11)["high"] == 11


@pytest.mark.parametrize("noise, position", [(0.05, "unusually_high"), (0.8, "in_line")])
def test_the_same_gap_is_judged_by_how_rough_the_model_is(noise, position):
    ratios = np.exp(np.random.default_rng(1).normal(0, noise, 300))
    assert J.quote_position(13, 10, ratios)["position"] == position


def test_quote_edges():
    ratios = np.exp(np.random.default_rng(1).normal(0, 0.1, 300))
    assert J.quote_position(1000, 10, ratios)["position"] == "check_units"
    assert J.quote_position(0.1, 10, ratios)["position"] == "check_units"
    assert J.quote_position(5, 10, ratios)["position"] == "unusually_low"
    assert J.quote_position(20, 10, ratios[:10])["position"] == "too_few_to_say"


def test_flags_on_fair_prices_stay_near_the_promised_share():
    rng = np.random.default_rng(5)
    known, fresh = np.exp(rng.normal(0, 0.2, 500)), np.exp(rng.normal(0, 0.2, 4000))
    share = np.mean([J.quote_position(r, 1, known)["position"] == "unusually_high" for r in fresh])
    assert share == pytest.approx(J.UNUSUAL_SHARE, abs=0.02)


@pytest.mark.parametrize("value, text", [
    (1240.4, "1,240"), (3.184, "3.18"), (0.0042, "0.0042"), (0.5, "0.50"), (12, "12.00"),
])
def test_money(value, text):
    assert J.money(value) == text


# --- numbers that cannot be prices ------------------------------------------

IN = {"status": "in_domain", "issues": [], "missing": [], "say_to_user": "fine"}


def test_a_negative_estimate_is_never_dressed_up_as_a_price():
    """An additive model can go below zero on a cheap part. Every sentence built
    on such a number ("1/-7 of the -21.84 your history points to") is nonsense."""
    part = J.judge_part(-21.84, None, None, in_domain=IN, model_verdict="usable")
    assert part["decision"] == "get_quote"
    assert "-21" not in part["say_to_user"]

    quote = J.judge_quote(3.0, -21.84, part, np.array([1.0] * 40), in_domain=IN)
    assert quote["position"] == "cannot_judge"
    assert quote["estimate"] is None
    assert "-21" not in quote["judgment"]["say_to_user"]

    change = J.judge_change(
        {"direction": "takes off", "effect_dollars": 11.1, "effect_pct": -50.0,
         "old_price": -21.84, "new_price": -10.78, "reliability": "trust"},
        {"Region": {"from": "EU", "to": "CN"}}, IN,
    )
    assert change["decision"] == "get_quote"
    assert "-21" not in change["say_to_user"]

    drivers = [{"driver": "Weight", "value": 5.0, "effect_pct": -130.0}]
    assert "-21" not in J.drivers_sentence(drivers, 4.0, -21.84, IN)


def test_a_spec_that_was_never_given_reads_as_not_given():
    drivers = [{"driver": "Weight", "value": float("nan"), "effect_pct": 24.0},
               {"driver": "Region", "value": "EU", "effect_pct": 10.0}]
    said = J.drivers_sentence(drivers, 10.0, 13.0, IN)
    assert "nan" not in said and "Region" in said and "Weight" not in said

    change = J.judge_change(
        {"direction": "adds", "effect_dollars": 28.14, "effect_pct": 30.0,
         "old_price": 90.0, "new_price": 118.14, "reliability": "trust"},
        {"Weight": {"from": 10, "to": float("nan")}}, IN,
    )
    assert "nan" not in change["say_to_user"]
    assert "not given" in change["say_to_user"]


def test_explain_does_not_state_a_price_the_part_judgment_forbids():
    said = J.drivers_sentence(
        [{"driver": "Weight", "value": 5.0, "effect_pct": 24.0}],
        50.0, 71.06, IN, decision="get_quote",
    )
    assert "71.06" in said and "too uncertain to act on" in said


def test_a_quote_is_judged_against_parts_priced_like_it():
    """A model that is tight on dear parts and loose on cheap ones must not call
    a quote far outside its own range "normal" because cheap parts scatter."""
    rng = np.random.default_rng(0)
    # 120 cheap parts the model scatters wildly on, 120 dear ones it nails.
    checked = np.concatenate([np.full(120, 10.0), np.full(120, 500.0)])
    actual = np.concatenate([
        10.0 * rng.lognormal(0, 0.6, 120), 500.0 * rng.lognormal(0, 0.03, 120),
    ])
    near = J.ratios_near(500.0, actual, checked)
    assert len(near) == 120                      # the dear parts only
    assert J.quote_position(650.0, 500.0, near)["position"] == "unusually_high"
    whole = actual / checked
    assert J.quote_position(650.0, 500.0, whole)["position"] != "unusually_high"


def test_a_volume_that_is_not_a_count_of_pieces_is_ignored():
    part = J.judge_part(10.0, 9.0, 11.0, in_domain=IN, model_verdict="trustworthy")
    for bad in (-5, float("inf"), float("nan")):
        out = J.judge_quote(12.0, 10.0, part, np.array([1.0] * 40), in_domain=IN,
                            annual_volume=bad)
        assert "volume_ignored" in out
        assert "a year" not in out["judgment"]["say_to_user"]
    good = J.judge_quote(12.0, 10.0, part, np.array([1.0] * 40), in_domain=IN,
                         annual_volume=1000)
    assert good["gap_per_year"] == pytest.approx(2000.0)
