"""The Python API: ``p2predict.train`` and ``PriceModel``."""
import numpy as np
import pandas as pd
import pytest

import p2predict
from tests.conftest import make_priced_parts

PART = {"Weight": 10, "Region": "EU", "Supplier": "A"}


def test_from_file_to_saved_model_and_back(tmp_path, blend_parts):
    csv = tmp_path / "parts.csv"
    blend_parts.assign(PN=[f"P{i}" for i in range(len(blend_parts))],
                       List=blend_parts["Price"] * 1.01).to_csv(csv, index=False)
    model = p2predict.train(csv, "Price")
    assert set(model.features) == {"Weight", "Region", "Supplier"}   # no PN, no List
    path = tmp_path / "m.model"
    model.save(path)
    again = p2predict.PriceModel.load(path)
    assert again.estimate(PART) == model.estimate(PART)
    assert again.similar_purchases(PART)["n_similar"] > 0   # finds its own file
    with pytest.raises(ValueError, match="nearly copy the price"):
        p2predict.train(csv, "Price", ["Weight", "List"])
    with pytest.raises(ValueError, match="No column"):
        p2predict.train(csv, "Cost")


def test_estimate_recovers_the_price_and_judges_it(blend_model):
    answer = blend_model.estimate(PART)
    assert answer["estimate"] == pytest.approx(2 * 10 ** 0.7 * 1.3, rel=0.10)
    assert answer["low"] < answer["estimate"] < answer["high"]
    assert answer["judgment"]["decision"] in ("benchmark", "negotiate")


def test_names_are_matched_the_way_people_type_them(blend_model):
    loose = {"weight": 10, "REGION": "eu", "Supplier ": "a", "colour": "red"}
    part, ignored = blend_model.match_names(loose)
    assert ignored == ["colour"]
    assert blend_model.predict(part)[0] == blend_model.predict(PART)[0]
    with pytest.raises(ValueError, match="Region"):
        blend_model.predict({"Weight": 10})


def test_quote_what_if_and_explain_agree_with_the_estimate(blend_model):
    fair = blend_model.estimate(PART)["estimate"]
    assert blend_model.check_quote(PART, fair)["position"] == "in_line"
    high = blend_model.check_quote(PART, 1.6 * fair, annual_volume=1000)
    assert high["position"] == "unusually_high" and high["ask_the_supplier"]
    assert high["gap_per_year"] == pytest.approx(600 * fair)
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            blend_model.check_quote(PART, bad)
    switch = blend_model.what_if(PART, {"supplier": "C"})
    assert switch.base_prediction == pytest.approx(fair)
    assert switch.multiplicative_factor == pytest.approx(1.5, rel=0.12)
    assert blend_model.explain(PART).predicted_price == pytest.approx(fair, rel=1e-4)


def test_one_purchase_is_not_a_finding(blend_parts):
    """A supplier bought from once came in at half price. That must not read as
    "switching saves 50%"."""
    one = {"Weight": 10.0, "Region": "EU", "Supplier": "Once", "Price": 5.0}
    parts = pd.concat([blend_parts, pd.DataFrame([one])], ignore_index=True)
    model = p2predict.train(parts, "Price", list(PART))
    there = {**PART, "Supplier": "Once"}
    switch = model.judge_what_if(PART, {"Supplier": "Once"})
    for judgment in (switch["judgment"], model.estimate(there)["judgment"]):
        assert judgment["decision"] in ("compare_only", "get_quote")
        assert "Only 1 of your past parts has Supplier 'Once'" in judgment["say_to_user"]
    assert switch["judgment"]["decision"] == "get_quote"
    assert model.judge_what_if(PART, {"Supplier": "B"})["judgment"]["decision"] != "get_quote"


def test_find_overpriced_finds_what_was_planted(blend_model):
    rfq = make_priced_parts(100, seed=50).assign(PN=range(100), Volume=10)
    rfq.loc[[3, 40, 77], "Price"] *= 1.6
    rfq.loc[5, "Price"] *= 100              # quoted per 100
    rfq.loc[6, "Supplier"] = "Nobody"
    rfq.loc[7, "Price"] = np.nan
    before = rfq.copy()
    table, summary = blend_model.find_overpriced(
        rfq, "Price", id_column="PN", volume_column="Volume"
    )
    pd.testing.assert_frame_equal(rfq, before)
    where = table.set_index("id")["position"]
    assert (where[[3, 40, 77]] == "unusually_high").all()
    assert where[5] == "check_units" and where[6] == where[7] == "cannot_judge"
    assert summary["worth_a_call"] == (where == "unusually_high").sum() <= 15
    top = table[table["position"] == "unusually_high"]["money_over"]
    assert top.is_monotonic_decreasing and len(table) == 100
    assert "by chance" in summary["judgment"]["say_to_user"]


def test_a_price_the_model_learned_does_not_vouch_for_itself(blend_parts):
    """An overpriced part in the training file still stands out, because it is
    compared with an estimate made without it."""
    blend_parts.loc[10, "Price"] *= 2.5
    model = p2predict.train(blend_parts, "Price", list(PART))
    table, summary = model.find_overpriced(blend_parts, "Price")
    row = table.set_index("id").loc["row 11"]
    assert row["position"] == "unusually_high"
    assert summary["expected_by_chance"] is None
    assert "learned from" in summary["judgment"]["say_to_user"]


def test_similar_purchases_are_real_rows(blend_model, blend_parts):
    known = blend_parts.iloc[0]
    found = blend_model.similar_purchases(known[list(PART)].to_dict(), blend_parts)
    assert found["purchases"][0] == {
        "price": pytest.approx(known["Price"]), "same_specs": True, "differs_in": [],
    }
    alien = blend_model.similar_purchases({**PART, "Weight": 1e6}, blend_parts)
    assert alien["n_similar"] == 0 and "anything close" in alien["say_to_user"]


def test_models_saved_before_the_blend_still_answer(tmp_path, tiny_parts):
    old = p2predict.train(tiny_parts, "Price", list(PART), algorithm="ridge").data
    for new_key in ("check_method", "n_trained", "repeat_error_pct", "repeat_share",
                    "unseen_estimates", "source_csv", "importances", "feature_domain"):
        old.pop(new_key)
    model = p2predict.PriceModel(old)
    assert model.estimate(PART)["judgment"]["say_to_user"]
    assert model.quality()["assessment"]["verdict"]
    table, _ = model.find_overpriced(tiny_parts, "Price")
    assert len(table) == len(tiny_parts)
    for key in ("calibration", "holdout_y_test", "holdout_y_pred"):
        old.pop(key)
    bare = p2predict.PriceModel(old)
    assert bare.estimate(PART)["low"] is None
    assert bare.check_quote(PART, 5)["position"] == "too_few_to_say"


# --- what the adversarial review found -------------------------------------


def test_a_new_quote_for_a_part_you_own_is_not_your_own_price_list(blend_parts):
    """An RFQ for parts bought before, at 50% more, must read as an RFQ: the
    "these are just your dearest parts" line belongs to the training file only.
    """
    model = p2predict.train(blend_parts, "Price", list(PART))
    rfq = blend_parts.head(60).copy()
    rfq["Quote"] = rfq.pop("Price") * 1.5
    table, summary = model.find_overpriced(rfq, "Quote")

    assert summary["already_bought"] == 0
    assert summary["expected_by_chance"] is not None
    assert "file the model learned from" not in summary["judgment"]["say_to_user"]
    assert summary["worth_a_call"] > 30

    own, own_summary = model.find_overpriced(blend_parts, "Price")
    assert own_summary["already_bought"] == len(blend_parts)
    assert "file the model learned from" in own_summary["judgment"]["say_to_user"]


def test_check_quote_and_screening_agree_about_the_same_part(blend_parts):
    model = p2predict.train(blend_parts, "Price", list(PART))
    row = blend_parts.iloc[0].to_dict()
    quote = row.pop("Price") * 1.5
    table, _ = model.find_overpriced(
        pd.DataFrame([{**row, "Quote": quote}]), "Quote"
    )
    one = model.check_quote(row, quote)
    assert one["estimate"] == pytest.approx(float(table["estimate"].iloc[0]))
    assert one["position"] == table["position"].iloc[0]
    assert one["priced_without_this_part"] is True


def test_a_quote_is_not_judged_when_a_spec_the_model_prices_on_is_missing(blend_model):
    """The agent is told to send null for a spec the user doesn't know. The
    estimate is then an average over every value it could have been, so the gap
    to it is not evidence about the quote."""
    known = blend_model.estimate(PART)["estimate"]
    answer = blend_model.check_quote({**PART, "Weight": None}, known * 3)
    assert answer["position"] == "cannot_judge"
    assert "'Weight'" in answer["judgment"]["say_to_user"]
    assert answer["judgment"]["decision"] in ("compare_only", "get_quote")
    assert "nan" not in answer["judgment"]["say_to_user"]


def test_a_part_the_model_cannot_price_gets_no_price_beside_real_purchases(
    blend_model, blend_parts
):
    far = {"Weight": 10_000, "Region": "EU", "Supplier": "A"}
    assert blend_model.estimate(far)["judgment"]["decision"] == "get_quote"
    answer = blend_model.similar_purchases(far, blend_parts)
    assert "The model says" not in answer["say_to_user"]
    assert answer["judgment"]["decision"] == "get_quote"


def test_a_change_between_two_prices_that_may_not_be_used_only_compares(blend_model):
    far = {"Weight": 9_000, "Region": "EU", "Supplier": "A"}
    answer = blend_model.judge_what_if(far, {"Region": "CN"})
    assert answer["judgment"]["decision"] in ("compare_only", "get_quote")


def test_specs_of_every_dtype_reach_the_model(blend_parts):
    """A DataFrame from Python can carry int16, nullable Int64, string and
    category columns. Each used to fall through the type split, so the spec was
    given to no transformer and every part was priced as if it were the same."""
    parts = blend_parts.assign(
        Pins=pd.array(np.where(blend_parts["Region"] == "EU", 2, 8), dtype="Int64"),
        Finish=pd.Series(
            np.where(blend_parts["Supplier"] == "A", "zinc", "raw"), dtype="string"
        ).astype("category"),
    )
    parts["Price"] = parts["Price"] * parts["Pins"].astype(float)
    model = p2predict.train(parts, "Price", ["Weight", "Pins", "Finish"])
    assert model.feature_types["Pins"] == "Numerical"
    assert model.feature_types["Finish"] == "Categorical"
    cheap = model.predict({"Weight": 10, "Pins": 2, "Finish": "zinc"})[0]
    dear = model.predict({"Weight": 10, "Pins": 8, "Finish": "zinc"})[0]
    assert dear > 2 * cheap


def test_a_date_column_as_a_spec_is_refused_not_ignored(blend_parts):
    parts = blend_parts.assign(
        Bought=pd.to_datetime("2026-01-01") + pd.to_timedelta(
            np.arange(len(blend_parts)) % 90, unit="D"
        )
    )
    with pytest.raises(ValueError, match="time column"):
        p2predict.train(parts, "Price", ["Weight", "Bought"])


def test_the_price_itself_cannot_be_a_spec(blend_parts):
    with pytest.raises(ValueError, match="can't also be a spec"):
        p2predict.train(blend_parts, "Price", ["Weight", "Price"])


def test_two_specs_that_differ_only_in_punctuation_are_not_confused(blend_parts):
    parts = blend_parts.rename(columns={"Weight": "Tol+", "Region": "Tol-"})
    model = p2predict.train(parts, "Price", ["Tol+", "Tol-"])
    part, ignored = model.match_names({"tol": 1})
    assert part == {} and ignored == ["tol"]
    named, _ = model.match_names({"Tol+": 1, "Tol-": "EU"})
    assert named == {"Tol+": 1, "Tol-": "EU"}


def test_specs_named_in_another_alphabet_match_only_themselves(blend_parts):
    parts = blend_parts.rename(columns={"Weight": "重量", "Region": "材料"})
    model = p2predict.train(parts, "Price", ["重量", "材料"])
    part, ignored = model.match_names({"重量": 5, "备注": "铜"})
    assert part == {"重量": 5}
    assert ignored == ["备注"]


def test_a_price_column_that_is_not_numbers_names_the_column(blend_parts, blend_model):
    """A price column written as "$12.40" used to read as no prices at all, and
    the summary then blamed the parts: "check that the file is about the same
    kind of parts"."""
    priced_as_text = blend_parts.assign(
        Quote=[f"${p:.2f}" for p in blend_parts["Price"]]
    )
    with pytest.raises(ValueError, match="Quote"):
        blend_model.find_overpriced(priced_as_text, "Quote")
    with pytest.raises(ValueError, match="pieces a year"):
        blend_model.find_overpriced(
            blend_parts.assign(Vol="about 1000"), "Price", volume_column="Vol"
        )


def test_an_endless_number_is_not_a_spec(blend_model):
    with pytest.raises(ValueError, match="not infinity"):
        blend_model.estimate({**PART, "Weight": float("inf")})
