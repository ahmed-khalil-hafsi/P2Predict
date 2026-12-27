"""The agent tools as a small, careless model would use them, through the real
MCP call path: loose names, missing specs, prices as text, no model name."""
import json

import pandas as pd
import pytest

from p2predict.mcp import server
from p2predict.mcp.registry import ModelRegistry
from tests.conftest import make_priced_parts
from tests.test_quality import _assert_clean

PART = {"Weight": 10, "Region": "EU", "Supplier": "A"}
pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def one_model(tmp_path, blend_file):
    server._registry = ModelRegistry(tmp_path)
    yield
    server._registry = None


async def call(tool, **args):
    result = await server.mcp.call_tool(tool, args)
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


async def test_no_model_name_loose_specs_and_a_price_as_text():
    r = await call("check_quote", features={"weight": "10", "region": "eu", "supplier": "a"},
                   quote="$40")
    assert r["position"] == "unusually_high"
    assert list(r)[0] == "judgment"          # the first thing read is the safe thing
    assert r["ask_the_supplier"]


async def test_a_missing_spec_comes_back_as_a_question_not_a_guess():
    r = await call("predict", features={"Weight": 10, "Region": "EU"})
    assert r["error"]["code"] == "missing_feature"
    assert len(r["error"]["ask_the_user"]) == 1
    assert "Supplier" in r["error"]["ask_the_user"][0] and "A, B, C" in r["error"]["ask_the_user"][0]
    r = await call("predict", features={**PART, "Supplier": None})
    assert r["judgment"]["decision"] != "benchmark" and "'Supplier'" in r["judgment"]["say_to_user"]
    assert (await call("predict"))["error"]["ask_the_user"]


async def test_a_spec_the_model_does_not_know_is_reported():
    r = await call("predict", features={**PART, "Colour": "red"})
    assert r["not_used"] == ["Colour"]


@pytest.mark.parametrize("quote", ["1,234", "12,40", "cheap", "", None, 0, -3])
async def test_an_unreadable_quote_is_never_guessed(quote):
    r = await call("check_quote", features=PART, quote=quote)
    assert r["error"]["code"] in ("bad_quote", "missing_quote")


async def test_a_wrong_model_name_lists_the_real_ones():
    r = await call("predict", model_id="gpt", features=PART)
    assert r["error"]["models"][0]["model_id"] == "blend_Price"
    assert "error" not in await call("predict", model_id="BLEND_price.model", features=PART)


async def test_no_model_at_all_says_how_to_start(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    server._registry = ModelRegistry(empty)
    r = await call("predict", features=PART)
    assert "propose_training_plan" in r["error"]["what_to_do"]


async def test_an_unknown_supplier_gets_no_price_from_any_tool():
    stranger = {**PART, "Supplier": "Nobody"}
    for tool, extra in [
        ("predict", {}), ("check_quote", {"quote": 20}), ("explain", {}),
        ("predict_interval", {}), ("what_if", {"changes": {"Region": "CN"}}),
    ]:
        r = await call(tool, features=stranger, **extra)
        assert r["judgment"]["decision"] == "get_quote", tool
        assert "never in the data" in r["judgment"]["say_to_user"], tool


async def test_no_answer_contains_two_opinions():
    """The word on the range, the sentence and the decision must agree."""
    for weight in (0.9, 3, 10, 40):
        r = await call("predict_interval", features={**PART, "Weight": weight}, coverage=30)
        best = {"benchmark": 0, "negotiate": 1, "compare_only": 2, "get_quote": 2}
        got = ["trust", "caution", "quote"].index(r["interval"]["reliability"])
        assert got >= best[r["judgment"]["decision"]]


async def test_what_if_reads_as_a_sentence():
    r = await call("what_if", features=PART, changes={"supplier": "C"})
    say = r["judgment"]["say_to_user"]
    assert "Supplier from A to C" in say and "adds" in say
    _assert_clean(say)
    r = await call("what_if", features=PART, changes={"Colour": "red"})
    assert r["error"]["can_change"] == ["Weight", "Region", "Supplier"]


async def test_screening_a_big_file_stays_small_and_writes_only_new_files(tmp_path):
    rfq = tmp_path / "rfq.csv"
    make_priced_parts(400, seed=8).rename(columns={"Price": "Quote"}).to_csv(rfq, index=False)
    before = rfq.read_bytes()
    r = await call("find_overpriced", csv_path=str(rfq), price_column="Quote",
                   output_path=str(tmp_path / "all.csv"))
    assert len(json.dumps(r)) < 6000 and rfq.read_bytes() == before
    assert len(pd.read_csv(tmp_path / "all.csv")) == 400
    r = await call("find_overpriced", csv_path=str(rfq), price_column="Quote", output_path=str(rfq))
    assert r["error"]["code"] == "file_exists"
    r = await call("find_overpriced", csv_path=str(rfq))
    assert "Quote" in r["error"]["columns"]


async def test_a_long_file_is_cut_short_and_says_how_to_get_the_rest(tmp_path):
    parts = tmp_path / "parts.csv"
    make_priced_parts(120, seed=8).drop(columns="Price").to_csv(parts, index=False)
    r = await call("predict_from_csv", csv_path=str(parts))
    assert len(r["predictions"]) == 50 and r["rows_not_shown"] == 70 and r["to_get_every_row"]
    out = tmp_path / "out.csv"
    r = await call("predict_from_csv", csv_path=str(parts), output_path=str(out))
    saved = pd.read_csv(out)
    assert len(saved) == 120 and saved["decision"].notna().all()


async def test_excel_file_is_named_as_such(tmp_path):
    book = tmp_path / "rfq.xlsx"
    book.write_bytes(b"PK")
    r = await call("find_overpriced", csv_path=str(book), price_column="Quote")
    assert r["error"]["code"] == "not_a_csv"


async def test_similar_purchases_through_the_tool(tmp_path):
    past = tmp_path / "past.csv"
    make_priced_parts().to_csv(past, index=False)
    r = await call("find_similar_purchases", features=PART, csv_path=str(past))
    assert r["say_to_user"].startswith("You bought")
    r = await call("find_similar_purchases", features=PART)
    assert r["error"]["code"] == "no_history"       # trained from a table, no file


async def test_explain_names_the_drivers_in_plain_words():
    r = await call("explain", features={**PART, "Supplier": "C"})
    assert "Supplier (C) adds" in r["say_to_user"]
    _assert_clean(r["say_to_user"])


async def test_training_through_the_tool_uses_the_blend_and_says_how_good_it_is(tmp_path):
    csv = tmp_path / "history.csv"
    parts = make_priced_parts(80)
    parts.to_csv(csv, index=False)
    n_different = len(parts.drop(columns="Price").drop_duplicates())
    r = await call("train", csv_path=str(csv), target="Price")
    assert r["algorithm"] == "blend" and r["say_to_user"] and r["calibration_size"] == n_different
    listed = (await call("list_models"))["models"]
    assert all("never checked" not in m["say_to_user"] for m in listed)


async def test_every_tool_the_instructions_name_exists():
    import re

    tools = {t.name for t in await server.mcp.list_tools()}
    named = set(re.findall(r"-> ([a-z_]+)", server.mcp.instructions))
    assert named and named <= tools


# --- careless callers -------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    (12.4, 12.4), ("12.40", 12.4), ("$12.40", 12.4), ("12.40 EUR", 12.4), ("€3", 3.0),
])
def test_a_quote_may_carry_a_currency_but_nothing_else(text, expected):  # noqa: D103
    from p2predict.mcp.server import _plain_number

    assert _plain_number(text, "quote") == expected


@pytest.mark.parametrize("text", [
    "1.5k",            # thousands, or 1.5?
    "12 cents",        # a unit the model knows nothing about
    "12.4 per thousand",
    "1,234",           # 1234 or 1.234
    True,              # pydantic turns this into 1.0 if it is let through
    "-5", 0, float("inf"), float("nan"),
])
def test_a_quote_that_could_mean_two_things_is_refused(text):
    from p2predict.mcp.server import _Problem, _plain_number

    with pytest.raises(_Problem):
        _plain_number(text, "quote")


async def test_a_yearly_volume_that_is_not_a_count_of_pieces_is_refused():
    answer = await call("check_quote", features=PART, quote=20, annual_volume=-5)
    assert answer["error"]["code"] == "bad_quote"
    assert "volume" in answer["error"]["message"]


async def test_a_damaged_model_file_says_what_to_do(tmp_path):
    (tmp_path / "broken.model").write_text("Weight,Price\n1,2\n")
    r = await call("predict", model_id="broken", features=PART)
    assert r["error"]["code"] == "unreadable_model" and "broken.model" in r["error"]["message"]
    assert "list_models" in r["error"]["what_to_do"]


# --- questions that once got a confident wrong answer ------------------------


async def test_specs_sent_as_text_are_read_and_nonsense_gets_an_example():
    r = await call("predict", features=json.dumps(PART))
    assert r["judgment"]["decision"] in ("benchmark", "negotiate")
    r = await call("predict", features="a small bracket")
    assert "Weight" in r["error"]["what_to_do"]
    r = await call("predict", features={**PART, "weight": 90})      # Weight twice
    assert r["error"]["code"] == "bad_value"


async def test_a_quote_in_a_currency_says_nothing_was_converted():
    r = await call("check_quote", features=PART, quote="15 EUR", annual_volume="1,000")
    assert r["quote_currency"] == "EUR" and "converted" in r["quote_currency_note"]


async def test_two_price_columns_are_a_question_for_the_user(tmp_path, blend_parts):
    rfq = tmp_path / "rfq.csv"
    blend_parts.head(20).assign(Quote=1.0).to_csv(rfq, index=False)
    r = await call("find_overpriced", csv_path=str(rfq))
    assert r["error"]["code"] == "which_price" and r["error"]["ask_the_user"]
    r = await call("find_overpriced", csv_path=str(rfq), price_column="Price")
    assert r["price_column_used"] == "Price"


async def test_no_range_is_given_when_a_spec_that_matters_is_missing():
    r = await call("predict_interval", features={**PART, "Weight": None})
    assert r["interval"]["low"] is None and r["interval"]["reliability"] == "quote"


async def test_zero_prices_are_a_question_before_training(tmp_path):
    csv = tmp_path / "h.csv"
    parts = make_priced_parts(60)
    parts.loc[5, "Price"] = 0
    parts.to_csv(csv, index=False)
    plan = await call("propose_training_plan", csv_path=str(csv), target="Price")
    assert any("zero or less" in q for q in plan["questions_for_the_user"])


async def test_priced_copies_keep_the_users_cells_and_columns(tmp_path):
    rfq, out = tmp_path / "rfq.csv", tmp_path / "out.csv"
    rfq.write_text("PN,Weight,Region,Supplier,decision\n007,10,EU,A,keep\n")
    r = await call("predict_from_csv", csv_path=str(rfq), output_path=str(out))
    assert "decision_2" in r["columns_added"]
    assert out.read_text().splitlines()[1].startswith("007,10,EU,A,keep,")
