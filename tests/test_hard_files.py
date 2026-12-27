"""Files and questions that once got a confident wrong answer, a damaged file or
a traceback. Each test names what went wrong."""
import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import p2predict
from p2predict import engine, input_checks, prepare_data
from p2predict.cli.predict import main as predict_cli
from p2predict.cli.train import train as train_cli
from p2predict.intervals import supported_coverage
from tests.conftest import make_priced_parts

SPECS = ["Weight", "Region", "Supplier"]
PART = {"Weight": 10, "Region": "EU", "Supplier": "A"}


def run(command, *args):
    result = CliRunner().invoke(command, [str(a) for a in args])
    return result


def run_json(command, *args):
    result = run(command, *args, "--json")
    return result.exit_code, json.loads(result.output)


# --- a spec that is missing -------------------------------------------------


def test_a_missing_spec_gets_no_range_and_no_verdict_on_a_quote(blend_model):
    """The range was measured on complete parts: with the weight missing it held
    20% of the time, and any quote near the average was called "in line"."""
    part = {**PART, "Weight": None}
    judged = blend_model.estimate(part)
    assert judged["judgment"]["decision"] == "compare_only"
    assert "Nine times in ten" not in judged["judgment"]["say_to_user"]
    [r] = blend_model.predict_interval(part, 0.9)
    assert np.isnan(r.low) and np.isnan(r.high)
    quote = blend_model.check_quote(part, 40)
    assert quote["position"] == "cannot_judge"
    assert "'Weight'" in quote["judgment"]["say_to_user"]


def test_the_command_line_gives_no_range_for_a_missing_spec(blend_file, tmp_path):
    rfq = tmp_path / "rfq.csv"
    rfq.write_text("Weight,Region,Supplier\n10,EU,A\n,EU,A\n")
    code, doc = run_json(predict_cli, "-m", blend_file, "-i", rfq, "--interval", 90)
    assert code == 0 and doc["batch"]["needs_attention"] == 1
    assert doc["predictions"][0]["note"] == "" and "Weight" in doc["predictions"][1]["note"]
    out = pd.read_csv(doc["batch"]["csv_path"])
    assert out["Price_low"].notna().tolist() == [True, False]
    assert out["decision"][1] == "compare_only"


# --- one part bought many times ---------------------------------------------


def test_repeat_purchases_of_one_part_are_not_many_parts(blend_parts):
    """Forty orders of one part made its supplier look well known."""
    one = pd.DataFrame([{"Weight": 9.0, "Region": "EU", "Supplier": "Zeta", "Price": 40.0}] * 40)
    model = p2predict.train(pd.concat([blend_parts, one]), "Price", SPECS)
    assert model.data["category_counts"]["Supplier"]["Zeta"] == 1
    other = model.estimate({"Weight": 12, "Region": "EU", "Supplier": "Zeta"})
    assert other["judgment"]["decision"] != "benchmark"
    # predict said about 40 while check_quote said history points to 14.
    said = model.check_quote({"Weight": 9.0, "Region": "EU", "Supplier": "Zeta"}, 40)
    assert "leaving out your own purchases" in said["judgment"]["say_to_user"]
    assert said["judgment"]["decision"] == "compare_only"


def test_one_row_per_part_keeps_each_part_once():
    X = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": list("xxyyz")})
    kept = X.iloc[engine.one_row_per_part(X)]
    assert len(kept) == 3 and not kept.duplicated().any()


# --- prices and dates that aren't -------------------------------------------


def test_zero_prices_are_left_out_and_reported(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parts = make_priced_parts(120)
    parts.loc[[3, 7], "Price"] = 0.0
    parts.to_csv("h.csv", index=False)
    code, doc = run_json(train_cli, "-i", "h.csv", "-t", "Price", "-tf", ",".join(SPECS))
    assert code == 0
    assert any("line 5, 9" in w and "zero or less" in w for w in doc["warnings"])
    rows, left_out = prepare_data.rows_with_a_price(parts, "Price")
    assert len(rows) == 118 and list(left_out) == [3, 7]
    assert len(prepare_data.rows_with_a_price(parts, "Price", "off")[0]) == 120


def test_a_price_that_is_text_is_named(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parts = make_priced_parts(40).astype({"Price": object})
    parts.loc[4, "Price"] = "on request"
    parts.to_csv("h.csv", index=False)
    code, doc = run_json(train_cli, "-i", "h.csv", "-t", "Price")
    assert code == 1 and "on request" in doc["error"]["message"]


def test_dates_are_read_day_first_only_when_the_file_shows_it():
    """13/02 and 03/02 in one column were read as two different formats."""
    days = prepare_data.read_dates(pd.Series(["03/02/2024", "13/02/2024"]), "Date")
    assert list(days.dt.month) == [2, 2]
    dots = prepare_data.read_dates(pd.Series(["03.02.2024"]), "Date")
    assert dots[0].month == 2
    for unclear in (["03/02/2024", "04/05/2024"], ["2024-01-02", "soon"], ["2024-01-02", None]):
        with pytest.raises(ValueError, match="Date"):
            prepare_data.read_dates(pd.Series(unclear), "Date")


@pytest.mark.parametrize("text", ["40¢", "40%", "~40", "(40)", "<40", "40 pcs", "40 cts", "1.5 mil"])
def test_a_quote_with_anything_but_a_currency_is_refused(text):
    from p2predict.mcp.server import _Problem, _plain_number

    with pytest.raises(_Problem):
        _plain_number(text, "quote")


# --- too few parts for the range asked for ----------------------------------


def test_a_range_says_what_it_can_support(blend_parts):
    assert supported_coverage(20, 0.99) == pytest.approx(20 / 21)
    model = p2predict.train(blend_parts.tail(24), "Price", SPECS)
    [r] = model.predict_interval(pd.DataFrame([PART]), 0.99)
    assert r.coverage < 0.97


# --- a call list ------------------------------------------------------------


def test_an_unreadable_volume_is_not_zero(blend_model, blend_parts):
    rfq = blend_parts.head(20).assign(Vol="100")
    rfq["Price"] *= 1.0
    rfq.loc[[0, 1], "Price"] *= 3
    rfq.loc[0, "Vol"] = "about 5000"
    table, summary = blend_model.find_overpriced(rfq, "Price", volume_column="Vol")
    assert summary["without_volume"] == 1
    assert np.isnan(table.set_index("id").loc["row 1", "money_over"])
    assert "no readable yearly volume" in summary["judgment"]["say_to_user"]


def test_a_whole_file_off_the_same_way_is_a_currency_question(blend_model, blend_parts):
    rfq = blend_parts.assign(Price=blend_parts["Price"] * 2.2)
    _, summary = blend_model.find_overpriced(rfq, "Price")
    assert summary["judgment"]["decision"] == "compare_only"
    assert "currency" in summary["judgment"]["say_to_user"]


# --- the user's own file ----------------------------------------------------


def test_batch_pricing_never_changes_a_cell_it_was_given(blend_file, tmp_path):
    """000123 came back as 123 and part number 1E5 as 100000.0."""
    rfq = tmp_path / "rfq.csv"
    lines = ["PartNo,Weight,Region,Supplier,decision", "000123,10.50,EU,A,mine", "1E5,7,CN,B,NA"]
    rfq.write_text("\n".join(lines) + "\n")
    assert run(predict_cli, "-m", blend_file, "-i", rfq).exit_code == 0
    after = rfq.read_text().splitlines()
    assert after == lines
    priced = (tmp_path / "rfq_priced.csv").read_text().splitlines()
    assert [a.startswith(b) for a, b in zip(priced, lines)] == [True] * 3
    assert priced[0].endswith("Price_predicted,decision_2,note")
    assert run(predict_cli, "-m", blend_file, "-i", rfq).exit_code == 0
    assert (tmp_path / "rfq_priced_2.csv").exists()


def test_batch_pricing_into_a_new_file_leaves_the_original_alone(blend_file, tmp_path):
    rfq, out = tmp_path / "rfq.csv", tmp_path / "priced.csv"
    rfq.write_text("Weight,Region,Supplier\n10,EU,A\n")
    before = rfq.read_bytes()
    assert run(predict_cli, "-m", blend_file, "-i", rfq, "-o", out).exit_code == 0
    assert rfq.read_bytes() == before and "Price_predicted" in pd.read_csv(out)
    code, doc = run_json(predict_cli, "-m", blend_file, "-i", rfq, "-o", out)
    assert code == 1 and doc["error"]["code"] == "file_exists"


def test_an_empty_screen_column_does_not_fall_through_to_pricing(blend_file, tmp_path):
    rfq = tmp_path / "rfq.csv"
    rfq.write_text("Weight,Region,Supplier\n10,EU,A\n")
    before = rfq.read_bytes()
    code, _ = run_json(predict_cli, "-m", blend_file, "-i", rfq, "--screen", "")
    assert code == 1 and rfq.read_bytes() == before


def test_a_part_number_keeps_its_zeros_and_can_not_run_as_a_formula(blend_file, tmp_path):
    rfq, out = tmp_path / "rfq.csv", tmp_path / "calls.csv"
    rfq.write_text("PN,Weight,Region,Supplier,Quote\n00012,10,EU,A,90\n=1+1,10,EU,A,95\n")
    result = run(predict_cli, "-m", blend_file, "-i", rfq, "--screen", "Quote",
                 "--id-column", "PN", "-o", out)
    assert result.exit_code == 0, result.output
    ids = set(pd.read_csv(out, dtype=str)["id"])
    assert ids == {"00012", "'=1+1"}


def test_a_row_longer_than_its_header_is_refused(tmp_path):
    """The extra cell moved every value one column to the left."""
    path = tmp_path / "p.csv"
    path.write_text("a,b\n1,2,3\n4,5\n")
    with pytest.raises(input_checks.CsvReadError):
        input_checks.read_parts_csv(path)
    path.write_text("a,b\n1,2,\n4,5,\n")
    assert input_checks.read_parts_csv(path)["a"].tolist() == [1, 4]


def test_thousands_are_read_unless_the_column_uses_a_decimal_comma():
    assert input_checks.read_thousands(pd.Series(["1,200", "950"])).tolist() == [1200, 950]
    unclear = pd.Series(["1,200", "1,25"])
    assert input_checks.read_thousands(unclear).tolist() == unclear.tolist()


# --- specs that were silently lost ------------------------------------------


def test_a_spec_most_parts_do_not_have_is_not_an_outlier():
    from p2predict.outliers import apply_feature_outlier_policy

    holes = pd.DataFrame({"Holes": [0] * 80 + [4] * 20})
    capped, _ = apply_feature_outlier_policy(holes, ["Holes"], policy="winsorize")
    assert capped["Holes"].sum() == 80


def test_a_column_named_like_the_start_of_another_keeps_its_own_credit():
    parts = make_priced_parts(120)
    parts["Supplier_Weight"] = np.random.default_rng(0).choice(["p", "q"], 120)
    model = p2predict.train(parts, "Price", [*SPECS, "Supplier_Weight"])
    from p2predict.explain import top_drivers

    ranked = top_drivers(model.explain({**PART, "Weight": 60, "Supplier_Weight": "p"}), n=4)
    assert ranked[0][0] == "Weight"
    assert {name for name, _ in ranked} <= {*SPECS, "Supplier_Weight"}


# --- errors a script or an agent can read -----------------------------------


@pytest.mark.parametrize("args", [
    ["--interval", "abc"], ["-i", "nowhere.csv"], ["-p", "Weight"], ["--no-such-option"],
])
def test_every_error_under_json_is_json(blend_file, args):
    result = run(predict_cli, "-m", blend_file, *args, "--json")
    assert result.exit_code == 1
    assert json.loads(result.output)["error"]["message"]


def test_a_value_may_hold_a_colon_and_a_comma():
    from p2predict.cli.predict import _parse_part

    assert _parse_part("Weight: 10, Region:EU", SPECS) == {"Weight": "10", "Region": "EU"}
    assert _parse_part("Supplier:Best: A, Parts Co,Weight:3", SPECS) == {
        "Supplier": "Best: A, Parts Co", "Weight": "3"}


def test_a_target_name_that_is_no_file_name_still_saves(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_priced_parts(40).rename(columns={"Price": "Price €/pc: net"}).to_csv("h.csv", index=False)
    code, doc = run_json(train_cli, "-i", "h.csv", "-t", "Price €/pc: net", "-x", "-a", "ridge",
                         "-tf", ",".join(SPECS))
    assert code == 0, doc
    assert len(list((tmp_path / "models").glob("*.model"))) == 1


def test_an_honest_main_spec_of_a_small_file_is_not_called_a_copy_of_the_price():
    """Weight correlated 0.97 with the price in 24 parts, and was thrown out."""
    from p2predict.feature_selection import find_leaky_features

    parts = make_priced_parts(seed=15).head(24)
    assert find_leaky_features(parts, "Price") == []
    copy = parts.assign(At5k=parts["Price"] * 0.8)
    assert [d["feature"] for d in find_leaky_features(copy, "Price")] == ["At5k"]


def test_a_file_may_have_a_column_spelled_almost_like_a_spec(blend_model, blend_parts):
    both = blend_parts.head(3).assign(weight=1.0)
    assert np.allclose(blend_model.predict(both), blend_model.predict(blend_parts.head(3)))
