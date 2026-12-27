"""Integration tests for the P2Predict MCP server tools."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mcp", reason="MCP SDK not installed (pip install p2predict[mcp])")

from p2predict import auto_train, save_model, Serialize_Trained_Model
from p2predict.intervals import compute_calibration_residuals
from p2predict.prepare_data import prepare_data
from p2predict.mcp.registry import ModelRegistry
from p2predict.mcp import server as mcp_server
from tests.conftest import _synthetic_parts


def _train_and_save(df, path_for):
    """Full auto-mode training, saved the way the train tool saves it."""
    features = ["Weight", "Region", "Supplier", "Size"]
    X_train, X_test, y_train, y_test, num, cat = prepare_data(df, features, "Price")
    model, algo, scores, log_t = auto_train(
        X_train, y_train, num, cat, budget="fast"
    )
    meta = Serialize_Trained_Model(
        algo, features, "Price", model, scores[algo],
        log_target=log_t,
        background_sample=X_train.sample(
            min(100, len(X_train)), random_state=0
        ).reset_index(drop=True),
        calibration=compute_calibration_residuals(model, X_test, y_test),
    )
    meta["holdout_y_test"] = y_test.tolist()
    meta["holdout_y_pred"] = model.predict(X_test).tolist()
    path = path_for(algo)
    save_model(meta, str(path))
    return path, log_t


# The model search takes seconds, so each model is trained once per run. Every
# test still gets its own folder, its own copy of the file and a new registry.
@pytest.fixture(scope="session")
def _trained_model_file(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trained")
    path, _ = _train_and_save(
        _synthetic_parts(n=200), lambda algo: folder / f"{algo}_Price_test.model"
    )
    return path


@pytest.fixture(scope="session")
def _trained_log_model_file(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trained_log")
    path, log_t = _train_and_save(
        _synthetic_parts(n=200, skewed=True),
        lambda algo: folder / f"{algo}_Price_log_test.model",
    )
    assert log_t, "skewed fixture expected to yield a log-target model"
    return path


@pytest.fixture
def mcp_registry(tmp_path, _trained_model_file):
    """A ModelRegistry holding one trained model, wired into the server."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shutil.copy(_trained_model_file, models_dir)
    registry = ModelRegistry(models_dir)
    mcp_server._registry = registry
    yield registry, _trained_model_file.stem
    mcp_server._registry = None


@pytest.fixture
def log_target_model_id(tmp_path, _trained_log_model_file):
    """Wire a LOG-TARGET model (skewed prices trigger the log wrap).

    The explain/predict price-space agreement regression test needs a model
    whose inner estimator predicts log(price); the default mcp_registry model
    is additive and would not exercise that path.
    """
    models_dir = tmp_path / "log_models"
    models_dir.mkdir()
    shutil.copy(_trained_log_model_file, models_dir)
    mcp_server._registry = ModelRegistry(models_dir)
    yield _trained_log_model_file.stem
    mcp_server._registry = None


@pytest.fixture
def model_id(mcp_registry):
    return mcp_registry[1]


@pytest.fixture
def registry(mcp_registry):
    return mcp_registry[0]


SAMPLE_FEATURES = {
    "Weight": 15.0,
    "Region": "EU",
    "Supplier": "A",
    "Size": "Standard",
}


def _parse(result: str) -> dict:
    return json.loads(result)


# ---------------------------------------------------------------------------
# list_models
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_models(registry, model_id):
    result = _parse(await mcp_server.list_models())
    assert "models" in result
    assert len(result["models"]) == 1
    # Build stamp so a caller can confirm which server build is running.
    assert "server" in result
    assert result["server"]["version"]
    assert "git_sha" in result["server"] and "source" in result["server"]
    m = result["models"][0]
    assert m["model_id"] == model_id
    assert m["target"] == "Price"
    assert len(m["features"]) == 4
    # Discovery leads with a plain line and hides the raw stats by default.
    assert m["say_to_user"]
    assert "algorithm" not in m and "r2" not in m and "log_target" not in m
    # Opt-in exposes the internals for the agent's own reasoning.
    full = _parse(await mcp_server.list_models(include_internal=True))["models"][0]
    assert "algorithm" in full and "r2" in full


# ---------------------------------------------------------------------------
# get_model_info
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_model_info(model_id):
    result = _parse(await mcp_server.get_model_info(model_id))
    assert "error" not in result
    assert result["model_id"] == model_id
    assert "feature_types" in result
    assert result["feature_types"]["Weight"] == "Numerical"
    assert result["feature_types"]["Region"] == "Categorical"
    assert "categories" in result
    # Plain line present; raw stats gated out by default.
    assert result["say_to_user"]
    assert "algorithm" not in result and "log_target" not in result


@pytest.mark.asyncio
async def test_get_model_info_not_found(registry):
    result = _parse(await mcp_server.get_model_info("nonexistent"))
    assert result["error"]["code"] == "model_not_found"


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict(model_id):
    result = _parse(await mcp_server.predict(model_id, SAMPLE_FEATURES))
    assert "error" not in result
    assert isinstance(result["prediction"], float)
    assert result["target"] == "Price"


@pytest.mark.asyncio
async def test_predict_missing_feature(registry, model_id):
    result = _parse(await mcp_server.predict(model_id, {"Weight": 15}))
    assert result["error"]["code"] == "missing_feature"


# ---------------------------------------------------------------------------
# predict_batch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_batch(model_id):
    rows = [SAMPLE_FEATURES, {**SAMPLE_FEATURES, "Region": "CN"}]
    result = _parse(await mcp_server.predict_batch(model_id, rows))
    assert "error" not in result
    assert len(result["predictions"]) == 2
    for p in result["predictions"]:
        assert isinstance(p["prediction"], float)
    # Plain point predictions by default — no enrichment unless asked.
    assert all("interval" not in p for p in result["predictions"])
    assert all("explanation" not in p for p in result["predictions"])


@pytest.mark.asyncio
async def test_predict_batch_with_interval(model_id):
    rows = [SAMPLE_FEATURES, {**SAMPLE_FEATURES, "Region": "CN"}]
    result = _parse(await mcp_server.predict_batch(model_id, rows, coverage=90))
    assert "error" not in result
    assert result["coverage_pct"] == 90
    for p in result["predictions"]:
        iv = p["interval"]
        assert iv["low"] <= p["prediction"] <= iv["high"]
        assert iv["reliability"] in {"trust", "caution", "quote"}
        assert iv["say_to_user"]


@pytest.mark.asyncio
async def test_predict_batch_with_explanation(model_id):
    rows = [SAMPLE_FEATURES, {**SAMPLE_FEATURES, "Region": "CN"}]
    result = _parse(
        await mcp_server.predict_batch(model_id, rows, with_explanation=True)
    )
    assert "error" not in result
    for p in result["predictions"]:
        assert p["explanation"]["contributions"]


@pytest.mark.asyncio
async def test_predict_batch_bad_coverage(model_id):
    result = _parse(
        await mcp_server.predict_batch(model_id, [SAMPLE_FEATURES], coverage=0)
    )
    assert result["error"]["code"] == "bad_coverage"


# ---------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_explain(model_id):
    result = _parse(await mcp_server.explain(model_id, SAMPLE_FEATURES))
    assert "error" not in result
    assert "explanation" in result
    expl = result["explanation"]
    assert "contributions" in expl
    assert len(expl["contributions"]) > 0
    total = sum(c["value"] for c in expl["contributions"])
    assert abs(total - (expl["prediction"] - expl["baseline"])) < 0.5
    # Business-facing view the agent quotes to a category manager: at the top
    # level, so there is one list of drivers and not two.
    assert "price_drivers" not in expl and "dollar_attribution" not in expl
    assert result["price_drivers"][0]["driver"] in result["say_to_user"]
    assert "starting_point" in result
    drivers = result["price_drivers"]
    top = drivers[0]
    assert {"driver", "effect_dollars", "effect_pct"} <= set(top)
    # Sorted biggest-mover-first by absolute dollar effect.
    effects = [abs(d["effect_dollars"] or 0.0) for d in drivers]
    assert effects == sorted(effects, reverse=True)


@pytest.mark.asyncio
async def test_explain_prediction_matches_predict_log_target(log_target_model_id):
    """Regression: for a log-target model, explain's top-level `prediction`
    must be in price space and equal predict()/predict_batch(), not the inner
    model's log-space output. (Previously explain surfaced log(price).)"""
    predict_res = _parse(await mcp_server.predict(log_target_model_id, SAMPLE_FEATURES))
    explain_res = _parse(await mcp_server.explain(log_target_model_id, SAMPLE_FEATURES))
    batch_res = _parse(
        await mcp_server.predict_batch(log_target_model_id, [SAMPLE_FEATURES])
    )

    assert "error" not in predict_res and "error" not in explain_res
    assert explain_res["explanation"]["log_target"] is True

    predict_price = predict_res["prediction"]
    batch_price = batch_res["predictions"][0]["prediction"]
    explain_price = explain_res["prediction"]

    assert explain_price == pytest.approx(predict_price, rel=1e-6)
    assert explain_price == pytest.approx(batch_price, rel=1e-6)
    # The price-space prediction must differ from the raw log-space inner value
    # that the technical view still carries (guards against a no-op "fix").
    assert explain_price == pytest.approx(
        np.exp(explain_res["explanation"]["prediction"]), rel=1e-6
    )


# ---------------------------------------------------------------------------
# predict_interval
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_interval(model_id):
    result = _parse(await mcp_server.predict_interval(model_id, SAMPLE_FEATURES, 90))
    assert "error" not in result
    iv = result["interval"]
    assert iv["low"] <= result["prediction"] <= iv["high"]
    # Per-part trust read the agent quotes instead of bare bounds.
    assert iv["reliability"] in {"trust", "caution", "quote"}
    assert iv["say_to_user"]


@pytest.mark.asyncio
async def test_predict_interval_bad_coverage(registry, model_id):
    result = _parse(await mcp_server.predict_interval(model_id, SAMPLE_FEATURES, 0))
    assert result["error"]["code"] == "bad_coverage"


# ---------------------------------------------------------------------------
# what_if
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_what_if(model_id):
    result = _parse(await mcp_server.what_if(
        model_id, SAMPLE_FEATURES, {"Region": "CN"}, 90
    ))
    assert "error" not in result
    wi = result["whatif"]
    assert abs(wi["delta"] - (wi["counterfactual_prediction"] - wi["base_prediction"])) < 0.01
    # Plain-language summary the agent quotes directly.
    summary = wi["summary"]
    assert summary["direction"] in {"adds", "saves", "no change"}
    assert summary["effect_dollars"] >= 0
    assert abs(summary["effect_dollars"] - abs(wi["delta"])) < 0.01


@pytest.mark.asyncio
async def test_what_if_bad_feature(registry, model_id):
    result = _parse(await mcp_server.what_if(
        model_id, SAMPLE_FEATURES, {"Nonexistent": "X"}, 90
    ))
    assert result["error"]["code"] == "bad_whatif"


# ---------------------------------------------------------------------------
# predict_from_csv
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_from_csv(model_id, tmp_path, synthetic_parts):
    csv = tmp_path / "batch.csv"
    synthetic_parts.head(5).to_csv(csv, index=False)
    result = _parse(await mcp_server.predict_from_csv(
        model_id, str(csv), with_explanation=False, coverage=90
    ))
    assert "error" not in result
    assert result["n_rows"] == 5
    assert len(result["predictions"]) == 5
    assert "interval" in result["predictions"][0]


@pytest.mark.asyncio
async def test_predict_from_csv_default_is_point_only(model_id, tmp_path, synthetic_parts):
    # Default coverage is None: plain point predictions, no intervals, parity
    # with predict_batch's default.
    csv = tmp_path / "batch.csv"
    synthetic_parts.head(3).to_csv(csv, index=False)
    result = _parse(await mcp_server.predict_from_csv(model_id, str(csv)))
    assert "error" not in result
    assert "coverage_pct" not in result
    assert all("interval" not in p for p in result["predictions"])


@pytest.mark.asyncio
async def test_predict_from_csv_bad_coverage(model_id, tmp_path, synthetic_parts):
    csv = tmp_path / "batch.csv"
    synthetic_parts.head(3).to_csv(csv, index=False)
    result = _parse(await mcp_server.predict_from_csv(model_id, str(csv), coverage=0))
    assert result["error"]["code"] == "bad_coverage"


@pytest.mark.asyncio
async def test_predict_from_csv_not_found(registry, model_id):
    result = _parse(await mcp_server.predict_from_csv(
        model_id, "/nonexistent.csv"
    ))
    assert result["error"]["code"] == "file_not_found"


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_train(registry, tmp_path, synthetic_parts):
    csv = tmp_path / "train_data.csv"
    synthetic_parts.to_csv(csv, index=False)
    result = _parse(await mcp_server.train(
        csv_path=str(csv),
        target="Price",
        features=["Weight", "Region", "Supplier", "Size"],
        algorithm="ridge",
        budget="fast",
    ))
    assert "error" not in result
    assert "model_id" in result
    assert result["algorithm"] == "ridge"
    assert result["evaluation"]["r2"] > 0

    listing = _parse(await mcp_server.list_models())
    ids = [m["model_id"] for m in listing["models"]]
    assert result["model_id"] in ids


@pytest.mark.asyncio
async def test_train_bad_target(registry, tmp_path, synthetic_parts):
    csv = tmp_path / "train_data.csv"
    synthetic_parts.to_csv(csv, index=False)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="NonexistentColumn"
    ))
    assert result["error"]["code"] == "train_error"


# ---------------------------------------------------------------------------
# train / propose_training_plan guardrails (leakage + log-target)
# ---------------------------------------------------------------------------


def _leaky_csv(tmp_path, synthetic_parts):
    """A copy of the synthetic data with an added target-leakage column."""
    df = synthetic_parts.copy()
    # Price_at_1k is ~the same number as the target Price -> leakage.
    df["Price_at_1k"] = df["Price"] * 0.5 + np.random.default_rng(0).normal(
        0, 0.005, len(df)
    )
    csv = tmp_path / "leaky.csv"
    df.to_csv(csv, index=False)
    return csv


@pytest.mark.asyncio
async def test_train_auto_excludes_leaky_feature(registry, tmp_path, synthetic_parts):
    csv = _leaky_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge", budget="fast",
    ))
    assert "error" not in result
    # The leaky column must not be among the auto-selected features...
    assert "Price_at_1k" not in result["features"]
    # ...and the user must be told it was excluded.
    assert any("Price_at_1k" in w for w in result["warnings"])
    assert any(d["feature"] == "Price_at_1k" for d in result["excluded_leaky_features"])


@pytest.mark.asyncio
async def test_train_blocks_explicit_leaky_feature(registry, tmp_path, synthetic_parts):
    csv = _leaky_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price",
        features=["Weight", "Price_at_1k"], algorithm="ridge", budget="fast",
    ))
    # Should refuse and ask rather than train a leaking model.
    assert result.get("status") == "needs_confirmation"
    assert result["reason"] == "target_leakage"
    assert any(d["feature"] == "Price_at_1k" for d in result["leaky_features"])


@pytest.mark.asyncio
async def test_train_override_allows_leaky_feature(registry, tmp_path, synthetic_parts):
    csv = _leaky_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price",
        features=["Weight", "Price_at_1k"], algorithm="ridge", budget="fast",
        allow_leaky_features=True,
    ))
    assert "error" not in result
    assert "Price_at_1k" in result["features"]


@pytest.mark.asyncio
async def test_train_recommends_log_target_for_positive_price(
    registry, tmp_path, synthetic_parts
):
    csv = tmp_path / "clean.csv"
    synthetic_parts.to_csv(csv, index=False)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price",
        features=["Weight", "Region", "Supplier", "Size"],
        algorithm="ridge", budget="fast", log_target="auto",
    ))
    assert "error" not in result
    # synthetic_parts price is near-symmetric -> auto leaves log off -> recommend on.
    if not result["log_target"]:
        assert any("log_target" in w for w in result["warnings"])


@pytest.mark.asyncio
async def test_propose_training_plan_flags_leakage(registry, tmp_path, synthetic_parts):
    csv = _leaky_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price",
    ))
    assert result["status"] == "needs_confirmation"
    assert "Price_at_1k" not in result["i_will_use_these_specs"]
    assert any(e["column"] == "Price_at_1k" for e in result["i_am_leaving_out"])
    assert result["recommended_log_target"] == "on"
    assert result["questions_for_the_user"]


def _id_column_csv(tmp_path, synthetic_parts):
    df = synthetic_parts.copy()
    df.insert(0, "CPN", [f"CP{i}-{i * 7919}" for i in range(len(df))])
    csv = tmp_path / "with_cpn.csv"
    df.to_csv(csv, index=False)
    return csv


@pytest.mark.asyncio
async def test_train_auto_excludes_id_like_column(registry, tmp_path, synthetic_parts):
    csv = _id_column_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge", budget="fast",
    ))
    assert "error" not in result
    assert "CPN" not in result["features"]
    assert any("CPN" in w for w in result["warnings"])


@pytest.mark.asyncio
async def test_propose_training_plan_and_train_pick_the_same_specs(
    registry, tmp_path, synthetic_parts
):
    csv = _id_column_csv(tmp_path, synthetic_parts)
    plan = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price",
    ))
    trained = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge", budget="fast",
    ))
    assert any(e["column"] == "CPN" and e["kind"] == "id_like"
               for e in plan["i_am_leaving_out"])
    assert sorted(plan["i_will_use_these_specs"]) == sorted(trained["features"])


@pytest.mark.asyncio
async def test_train_explicit_constant_feature_is_left_out_with_a_note(
    registry, tmp_path, synthetic_parts
):
    """Used to fail with the false message 'Requested features not in CSV'."""
    df = synthetic_parts.copy()
    df["Plant"] = "SG01"
    csv = tmp_path / "constant.csv"
    df.to_csv(csv, index=False)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", features=["Weight", "Region", "Plant"],
        algorithm="ridge", budget="fast",
    ))
    assert "error" not in result
    assert result["features"] == ["Weight", "Region"]
    assert any("Plant" in w and "same value" in w for w in result["warnings"])


@pytest.mark.asyncio
async def test_plan_applies_the_same_outlier_policies_as_train(
    registry, tmp_path, synthetic_parts
):
    """With drop, the plan must screen the same rows `train` will see."""
    df = synthetic_parts.copy()
    df.insert(0, "CPN", [f"CP{i}-{i * 7919}" for i in range(len(df))])
    df.loc[:4, "Price"] = df["Price"].max() * 50  # target outliers to drop
    csv = tmp_path / "outliers.csv"
    df.to_csv(csv, index=False)
    plan = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price", outlier_policy="drop",
    ))
    trained = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge", budget="fast",
        outlier_policy="drop",
    ))
    assert "error" not in plan and "error" not in trained
    assert sorted(plan["i_will_use_these_specs"]) == sorted(trained["features"])


@pytest.mark.asyncio
async def test_train_reports_no_usable_features_code(registry, tmp_path):
    df = pd.DataFrame({
        "CPN": [f"CP{i}" for i in range(30)],
        "Price": np.linspace(1, 3, 30),
    })
    csv = tmp_path / "ids_only.csv"
    df.to_csv(csv, index=False)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge", budget="fast",
    ))
    assert result["error"]["code"] == "no_usable_features"


@pytest.mark.asyncio
async def test_propose_training_plan_bad_target(registry, tmp_path, synthetic_parts):
    csv = tmp_path / "clean.csv"
    synthetic_parts.to_csv(csv, index=False)
    result = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Nope",
    ))
    assert result["error"]["code"] == "plan_error"


# ---------------------------------------------------------------------------
# generate_report
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_report(model_id, tmp_path):
    out = str(tmp_path / "report.pdf")
    result = _parse(await mcp_server.generate_report(model_id, out))
    assert "error" not in result
    assert result["report_path"] == out
    assert Path(out).exists()
    # The PDF call also echoes the structured quality block.
    assert result["quality"] is not None
    assert "assessment" in result["quality"]


# ---------------------------------------------------------------------------
# get_model_quality
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_model_quality(model_id):
    result = _parse(await mcp_server.get_model_quality(model_id))
    assert "error" not in result
    assert result["model_id"] == model_id
    # Structured, agent-readable quality with computed verdicts.
    assert "metrics" in result and "quality_label" in result["metrics"]
    a = result["assessment"]
    assert set(a) >= {"verdict", "quality_label", "accuracy", "unbiased",
                      "confidence", "headline"}
    assert a["verdict"] in {"trustworthy", "usable", "unreliable", "unknown",
                            "insufficient_data"}
    assert a["confidence"] in {"high", "limited", "insufficient"}
    assert a["unbiased"] in (True, False, None)
    for band in result["calibration_by_price_band"]:
        assert band["reliability"] in {"trust", "caution", "quote"}
        # Plain sentence the agent quotes — no "median % error" leaks through.
        assert band["say_to_user"]
        assert "% error" not in band["say_to_user"]
    for feat in result["feature_importance"]:
        assert feat["signal"] in {"strong", "moderate", "weak"}
        assert feat["say_to_user"]
    # Default payload is business-only: raw stats gated out, every quotable
    # string free of the jargon a category manager has never heard.
    assert "r2" not in result["metrics"]
    assert "algorithm" not in result["provenance"]
    assert "log_target" not in result["provenance"]
    banned = ("shap", "r²", "p-value", "holdout", "residual", "log-target")
    quotables = [result["assessment"]["headline"]]
    quotables += [b["say_to_user"] for b in result["calibration_by_price_band"]]
    quotables += [f["say_to_user"] for f in result["feature_importance"]]
    for text in quotables:
        low = text.lower()
        for term in banned:
            assert term not in low, f"{term!r} leaked: {text!r}"


@pytest.mark.asyncio
async def test_get_model_quality_include_metrics_restores_raw(model_id):
    result = _parse(await mcp_server.get_model_quality(model_id, include_metrics=True))
    assert "error" not in result
    assert "r2" in result["metrics"]
    assert "log_target" in result["provenance"]


@pytest.mark.asyncio
async def test_get_model_quality_include_holdout(model_id):
    result = _parse(await mcp_server.get_model_quality(model_id, include_holdout=True))
    assert "error" not in result
    assert "holdout" in result
    assert len(result["holdout"]["y_actual"]) == len(result["holdout"]["y_predicted"])


@pytest.mark.asyncio
async def test_get_model_quality_not_found(registry):
    result = _parse(await mcp_server.get_model_quality("nonexistent"))
    assert result["error"]["code"] == "model_not_found"


# ---------------------------------------------------------------------------
# Registry unit tests
# ---------------------------------------------------------------------------


def test_registry_scan(registry, model_id):
    infos = registry.scan()
    assert len(infos) == 1
    assert infos[0].model_id == model_id
    assert infos[0].target == "Price"
    assert infos[0].has_calibration is True
    assert infos[0].has_background is True


def test_registry_model_not_found(registry):
    with pytest.raises(FileNotFoundError):
        registry.load("nonexistent_model")


class _Boom:
    """Pickles to a payload that drops a marker file when loaded."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path(self.marker).write_text, ("executed",))


@pytest.mark.parametrize(
    "bad_id",
    ["../outside", "../../outside", "sub/../../outside", "..\\outside", "", "a\x00b"],
)
def test_registry_rejects_model_id_outside_models_dir(registry, tmp_path, bad_id):
    # A real pickle sits next to (not inside) the models folder; loading it
    # would run code, so the ID must be refused before any file is opened.
    marker = tmp_path / "pwned.txt"
    joblib.dump(_Boom(marker), tmp_path / "outside.model")
    with pytest.raises(FileNotFoundError):
        registry.load(bad_id)
    assert not marker.exists()


@pytest.mark.asyncio
async def test_predict_rejects_traversal_model_id(registry, tmp_path):
    joblib.dump({"model": None}, tmp_path / "outside.model")
    result = _parse(await mcp_server.predict("../outside", SAMPLE_FEATURES))
    assert result["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
async def test_train_target_with_path_separators_stays_in_models_dir(
    registry, tmp_path, synthetic_parts
):
    df = synthetic_parts.rename(columns={"Price": "../../Price/Unit"})
    csv = tmp_path / "train_data.csv"
    df.to_csv(csv, index=False)
    result = _parse(await mcp_server.train(
        csv_path=str(csv),
        target="../../Price/Unit",
        features=["Weight", "Region", "Supplier", "Size"],
        algorithm="ridge",
        budget="fast",
    ))
    assert "error" not in result
    saved = Path(result["model_path"])
    assert saved.parent == registry.models_dir
    assert saved.exists()
    assert result["model_id"] in [m.model_id for m in registry.scan()]
    assert all(p.parent == registry.models_dir for p in tmp_path.rglob("*.model"))


# ---------------------------------------------------------------------------
# --print-config
# ---------------------------------------------------------------------------


def _emitted_config(capsys, models_dir: Path) -> dict:
    """Run _print_config and parse the JSON block out of what it printed."""
    mcp_server._print_config(models_dir)
    text = capsys.readouterr().out
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def test_print_config_emits_valid_pasteable_json(capsys, tmp_path):
    """The whole point: the user never hand-escapes anything."""
    models = tmp_path / "models"
    models.mkdir()
    blob = _emitted_config(capsys, models)

    entry = blob["mcpServers"]["p2predict"]
    assert Path(entry["command"]).is_absolute()
    assert entry["args"][-2] == "--models-dir"
    assert entry["args"][-1] == str(models)


def test_print_config_uses_absolute_command_not_bare_name(capsys, tmp_path):
    """MCP clients don't inherit PATH, so a bare command name would fail."""
    blob = _emitted_config(capsys, tmp_path / "models")
    command = blob["mcpServers"]["p2predict"]["command"]
    assert command != "p2predict-mcp"
    assert Path(command).is_absolute()


def test_print_config_flags_missing_models_dir(capsys, tmp_path):
    mcp_server._print_config(tmp_path / "not_there")
    assert "doesn't exist yet" in capsys.readouterr().out


def test_print_config_stays_quiet_when_models_dir_exists(capsys, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    mcp_server._print_config(models)
    assert "doesn't exist yet" not in capsys.readouterr().out


def test_launch_command_prefers_console_script(tmp_path, monkeypatch):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    name = "p2predict-mcp.exe" if os.name == "nt" else "p2predict-mcp"
    script = fake_bin / name
    script.touch()
    monkeypatch.setattr(mcp_server.sys, "executable", str(fake_bin / "python"))

    assert mcp_server._launch_command() == [str(script)]


def test_launch_command_falls_back_to_unresolved_interpreter(tmp_path, monkeypatch):
    """Regression: resolve() followed a venv's python symlink out to the base
    interpreter, which has no p2predict on its path — the emitted config then
    died with ModuleNotFoundError. sys.executable must be used as-is."""
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    real_python = tmp_path / "real_python"
    real_python.touch()
    venv_python = venv_bin / "python"
    venv_python.symlink_to(real_python)
    monkeypatch.setattr(mcp_server.sys, "executable", str(venv_python))

    command = mcp_server._launch_command()
    assert command == [str(venv_python), "-m", "p2predict.mcp"]
    assert command[0] != str(real_python)


# ---------------------------------------------------------------------------
# in_domain — "was this part answerable at all?"
# research/out_of_domain_flag.md
# ---------------------------------------------------------------------------

UNSEEN_SUPPLIER = {**SAMPLE_FEATURES, "Supplier": "Zeta Werke"}
ABSURD_WEIGHT = {**SAMPLE_FEATURES, "Weight": 9000}


@pytest.mark.asyncio
async def test_predict_reports_in_domain_for_an_ordinary_part(registry, model_id):
    result = _parse(await mcp_server.predict(model_id, SAMPLE_FEATURES))
    assert result["in_domain"]["status"] == "in_domain"
    assert result["in_domain"]["issues"] == []


@pytest.mark.asyncio
async def test_predict_flags_a_supplier_never_in_the_data(registry, model_id):
    """The routine category-manager question -- 'what should we pay a supplier
    we haven't bought from?' -- used to come back as the catalog average
    presented as that supplier's price, with nothing saying so."""
    result = _parse(await mcp_server.predict(model_id, UNSEEN_SUPPLIER))
    assert result["in_domain"]["status"] == "out_of_domain"
    assert "Zeta Werke" in result["in_domain"]["say_to_user"]
    assert isinstance(result["prediction"], float)   # still answers


@pytest.mark.asyncio
async def test_predict_flags_a_wildly_extrapolated_number(registry, model_id):
    result = _parse(await mcp_server.predict(model_id, ABSURD_WEIGHT))
    assert result["in_domain"]["status"] == "out_of_domain"
    assert result["in_domain"]["issues"][0]["feature"] == "Weight"


@pytest.mark.asyncio
async def test_interval_verdict_is_capped_for_an_out_of_domain_part(registry, model_id):
    """The inversion this exists to stop: band selection keys on the PREDICTED
    value, so an extrapolated part can come back narrower -- and therefore read
    as more trustworthy -- than a legitimate one."""
    result = _parse(await mcp_server.predict_interval(model_id, ABSURD_WEIGHT, 90))
    assert result["in_domain"]["status"] == "out_of_domain"
    assert result["interval"]["reliability"] == "quote"
    assert result["interval"]["capped_by"] == "in_domain"
    assert "outside what the model has seen" in result["interval"]["say_to_user"]


@pytest.mark.asyncio
async def test_interval_verdict_untouched_for_an_in_domain_part(registry, model_id):
    result = _parse(await mcp_server.predict_interval(model_id, SAMPLE_FEATURES, 90))
    assert result["in_domain"]["status"] in ("in_domain", "unknown")
    assert "capped_by" not in result["interval"]


@pytest.mark.asyncio
async def test_batch_counts_out_of_domain_rows(registry, model_id):
    """A BOM is where this matters: one unseen supplier in 200 lines is
    invisible unless it is counted for the caller."""
    rows = [SAMPLE_FEATURES, UNSEEN_SUPPLIER, SAMPLE_FEATURES]
    result = _parse(await mcp_server.predict_batch(model_id, rows))
    assert result["out_of_domain_rows"] == 1
    assert [r["in_domain"]["status"] for r in result["predictions"]] == [
        "in_domain", "out_of_domain", "in_domain"]


@pytest.mark.asyncio
async def test_batch_caps_only_the_offending_row(registry, model_id):
    rows = [SAMPLE_FEATURES, ABSURD_WEIGHT]
    result = _parse(await mcp_server.predict_batch(model_id, rows, coverage=90))
    good, bad = result["predictions"]
    assert "capped_by" not in good["interval"]
    assert bad["interval"]["reliability"] == "quote"
    assert bad["interval"]["capped_by"] == "in_domain"


# ---------------------------------------------------------------------------
# feature-magnitude visibility on the agent path
#
# The CLI has always reported the feature-outlier summary; the MCP path
# discarded it, so an agent had no way to learn a column needed handling and
# never set feature_outlier_policy. See research/feature_outlier_visibility.md.
# ---------------------------------------------------------------------------


def _extreme_magnitude_csv(tmp_path, synthetic_parts):
    """Synthetic data with one absurd cell, the shape a unit mix-up produces."""
    df = synthetic_parts.copy()
    spec = np.random.default_rng(0).uniform(1, 100, len(df))
    spec[7] = 3.6e31
    df["Wide_Range_Spec"] = spec
    csv = tmp_path / "extreme.csv"
    df.to_csv(csv, index=False)
    return csv


@pytest.mark.asyncio
async def test_plan_surfaces_extreme_magnitude_column(
    registry, tmp_path, synthetic_parts
):
    csv = _extreme_magnitude_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price",
    ))
    quality = result["feature_data_quality"]
    flagged = [e["column"] for e in quality["extreme_magnitude"]]
    assert "Wide_Range_Spec" in flagged

    # The agent must be asked about it, not merely handed a field it may ignore.
    assert any("Wide_Range_Spec" in q for q in result["questions_for_the_user"])


@pytest.mark.asyncio
async def test_plan_stays_silent_on_ordinary_data(
    registry, tmp_path, synthetic_parts
):
    """The flag must not fire on ordinary spend. Plain Tukey IQR touches 20-25%
    of rows on small datasets, which is why the alarm is reserved for magnitude
    rather than driven by the outlier count."""
    csv = tmp_path / "ordinary.csv"
    synthetic_parts.to_csv(csv, index=False)
    result = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price",
    ))
    assert result["feature_data_quality"]["extreme_magnitude"] == []


@pytest.mark.asyncio
async def test_train_reports_extreme_magnitude(registry, tmp_path, synthetic_parts):
    csv = _extreme_magnitude_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", budget="fast",
    ))
    quality = result["feature_data_quality"]
    assert [e["column"] for e in quality["extreme_magnitude"]] == ["Wide_Range_Spec"]
    assert quality["policy_applied"] == "none"          # default policy is warn
    assert any("Wide_Range_Spec" in w for w in result["warnings"])


@pytest.mark.asyncio
async def test_train_winsorize_caps_apply_when_predicting(registry, tmp_path, synthetic_parts):
    csv = _extreme_magnitude_csv(tmp_path, synthetic_parts)
    result = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge",
        features=["Weight", "Wide_Range_Spec"], log_target="off",
        feature_outlier_policy="winsorize",
    ))
    assert result["feature_data_quality"]["policy_applied"] == "winsorize"

    model = joblib.load(result["model_path"])["model"]
    rows = pd.DataFrame({"Weight": [15.0, 15.0], "Wide_Range_Spec": [1e3, 3.6e31]})
    low, absurd = model.predict(rows)
    assert low == absurd


# ---------------------------------------------------------------------------
# Outlier scans cover only what the model trains on, and price outliers are
# reported back. A leaky, ID-like or unselected column never reaches the
# model, so its outliers must not be reported and must not drop rows.
# ---------------------------------------------------------------------------


def _price_spike_frame(synthetic_parts):
    """Synthetic data where the first five prices are far above the rest."""
    df = synthetic_parts.copy()
    df.loc[:4, "Price"] = df["Price"].max() * 50
    return df


@pytest.mark.asyncio
async def test_leaky_column_outliers_are_not_reported_and_drop_no_rows(
    registry, tmp_path, synthetic_parts
):
    clean = _price_spike_frame(synthetic_parts)
    leaky = clean.copy()
    # A near-copy of the price: it carries the same five spikes as outliers.
    leaky["Price_at_1k"] = leaky["Price"] * 0.5 + np.random.default_rng(0).normal(
        0, 0.005, len(leaky)
    )
    clean_csv, leaky_csv = tmp_path / "clean.csv", tmp_path / "leaky.csv"
    clean.to_csv(clean_csv, index=False)
    leaky.to_csv(leaky_csv, index=False)

    kwargs = dict(
        target="Price", outlier_policy="keep", feature_outlier_policy="drop",
    )
    trained = _parse(await mcp_server.train(
        csv_path=str(leaky_csv), algorithm="ridge", budget="fast", **kwargs,
    ))
    baseline = _parse(await mcp_server.train(
        csv_path=str(clean_csv), algorithm="ridge", budget="fast", **kwargs,
    ))
    plan = _parse(await mcp_server.propose_training_plan(
        csv_path=str(leaky_csv), **kwargs,
    ))
    assert "error" not in trained and "error" not in baseline and "error" not in plan

    assert "Price_at_1k" not in trained["features"]
    for quality in (trained["feature_data_quality"], plan["feature_data_quality"]):
        assert "Price_at_1k" not in quality["per_column"]
        assert all(e["column"] != "Price_at_1k" for e in quality["extreme_magnitude"])
    # The leaky column's spikes drop no rows: same rows as without the column.
    assert trained["rows_used"] == baseline["rows_used"]


@pytest.mark.asyncio
async def test_price_outliers_are_reported_under_warn(
    registry, tmp_path, synthetic_parts
):
    csv = tmp_path / "spikes.csv"
    _price_spike_frame(synthetic_parts).to_csv(csv, index=False)

    trained = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge", budget="fast",
    ))
    plan = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price",
    ))
    assert "error" not in trained and "error" not in plan

    for result in (trained, plan):
        block = result["price_outliers"]
        assert block["n_outliers"] >= 5
        assert block["n_total"] == len(synthetic_parts)
        assert block["policy"] == "warn"
        assert block["policy_applied"] == "none"
        assert block["upper"] < synthetic_parts["Price"].max() * 50
        assert any(
            f"{block['n_outliers']} of {block['n_total']} rows" in w
            for w in result["warnings"]
        )
    # warn keeps the rows.
    assert trained["rows_used"] == trained["rows_loaded"]


@pytest.mark.asyncio
async def test_price_outlier_warning_says_rows_were_removed_under_drop(
    registry, tmp_path, synthetic_parts
):
    """`drop` used to remove rows with an empty warnings list."""
    csv = tmp_path / "spikes.csv"
    _price_spike_frame(synthetic_parts).to_csv(csv, index=False)
    plan = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price", outlier_policy="drop",
    ))
    block = plan["price_outliers"]
    assert block["policy_applied"] == "drop"
    assert len(block["flagged_rows"]) == block["n_outliers"]
    assert any("REMOVED" in w for w in plan["warnings"])
    assert not any("They were kept" in w for w in plan["warnings"])


def _messy_csv(tmp_path, synthetic_parts):
    """Quote dates, a few missing weights and prices, and two 50x typos."""
    df = synthetic_parts.copy()
    df["Quote_Date"] = pd.date_range("2023-01-01", periods=len(df)).strftime("%Y-%m-%d")
    df.loc[[10, 11, 12], "Weight"] = np.nan
    df.loc[[20], "Price"] = np.nan
    df.loc[[30, 31], "Price"] = df["Price"].max() * 50
    csv = tmp_path / "messy.csv"
    df.to_csv(csv, index=False)
    return csv


@pytest.mark.asyncio
async def test_plan_leaves_out_dates_and_reports_missing_values(
    registry, tmp_path, synthetic_parts
):
    csv = _messy_csv(tmp_path, synthetic_parts)
    plan = _parse(await mcp_server.propose_training_plan(
        csv_path=str(csv), target="Price",
    ))
    assert "error" not in plan
    assert "Quote_Date" not in plan["i_will_use_these_specs"]
    assert any(e["column"] == "Quote_Date" and e["kind"] == "date"
               for e in plan["i_am_leaving_out"])
    assert plan["missing_values"]["rows_without_price_dropped"] == 1
    if "Weight" in plan["i_will_use_these_specs"]:
        assert plan["missing_values"]["specs"]["Weight"] == 3
        assert any("Weight" in w and "missing" in w for w in plan["warnings"])
    assert any("no 'Price'" in w for w in plan["warnings"])


@pytest.mark.asyncio
async def test_train_drop_says_which_rows_it_removed(registry, tmp_path, synthetic_parts):
    csv = _messy_csv(tmp_path, synthetic_parts)
    trained = _parse(await mcp_server.train(
        csv_path=str(csv), target="Price", algorithm="ridge", budget="fast",
        outlier_policy="drop",
    ))
    assert "error" not in trained
    block = trained["price_outliers"]
    assert block["policy_applied"] == "drop"
    # Rows 30 and 31 of the data sit on CSV lines 32 and 33 (header = line 1).
    lines = {r["csv_line"] for r in block["flagged_rows"]}
    assert {32, 33} <= lines
    assert any("REMOVED" in w and "line 32" in w for w in trained["warnings"])


# ---------------------------------------------------------------------------
# Hostile or messy input must never take the server down
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "Weight,Price\n"])
async def test_an_empty_csv_is_an_error_not_a_server_exit(registry, tmp_path, text):
    # The CSV loader used to raise SystemExit, which ended the whole server.
    csv = tmp_path / "empty.csv"
    csv.write_text(text)
    for call in (
        mcp_server.propose_training_plan(str(csv), "Price"),
        mcp_server.train(str(csv), "Price"),
    ):
        assert "empty" in _parse(await call)["error"]["message"]


def _strict(text):
    def reject(token):
        raise ValueError(f"not valid JSON: {token}")
    return json.loads(text, parse_constant=reject)


@pytest.mark.asyncio
async def test_na_region_flags_and_blanks_survive_the_whole_path(registry, tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({
        "Weight": rng.uniform(1, 20, n),
        "Region": rng.choice(["NA", "EU"], n),
        "Coated": rng.random(n) > 0.5,
    })
    df["Price"] = 2 * df["Weight"] * np.where(df["Region"] == "NA", 2.0, 1.0)
    csv = tmp_path / "na.csv"
    df.to_csv(csv, index=False)
    trained = _strict(await mcp_server.train(
        str(csv), "Price", features=["Weight", "Region", "Coated"],
        algorithm="ridge", log_target="on",
    ))
    assert trained["missing_values"]["specs"] == {}

    part = {"Weight": 8.0, "Coated": True}
    na, eu = [
        _strict(await mcp_server.predict(trained["model_id"], {**part, "Region": r}))
        for r in ("NA", "EU")
    ]
    assert na["in_domain"]["status"] == "in_domain"
    assert na["prediction"] / eu["prediction"] == pytest.approx(2.0, rel=0.05)

    batch = df.drop(columns="Price").head(3)
    batch.loc[0, "Weight"] = np.nan
    batch.to_csv(csv, index=False)
    out = _strict(await mcp_server.predict_from_csv(trained["model_id"], str(csv)))
    first, second = out["predictions"][:2]
    assert first["input"]["Weight"] is None
    assert first["in_domain"]["status"] == "unknown"
    assert second["in_domain"]["status"] == "in_domain"
    assert isinstance(second["input"]["Coated"], bool)


@pytest.mark.asyncio
async def test_generate_report_never_replaces_a_file(model_id, tmp_path):
    notes = tmp_path / "notes.txt"
    contract = tmp_path / "contract.pdf"
    for path, code in ((notes, "bad_output_path"), (contract, "file_exists")):
        path.write_text("keep me")
        result = _parse(await mcp_server.generate_report(model_id, str(path)))
        assert result["error"]["code"] == code
        assert path.read_text() == "keep me"


@pytest.mark.asyncio
async def test_generate_report_default_path_can_be_regenerated(model_id):
    for _ in range(2):
        assert "error" not in _parse(await mcp_server.generate_report(model_id))


# ---------------------------------------------------------------------------
# Registry freshness
# ---------------------------------------------------------------------------


def test_listing_reads_each_model_file_once(registry, model_id, monkeypatch):
    from p2predict.mcp import registry as registry_module

    source = registry.models_dir / f"{model_id}.model"
    for i in range(registry_module.MAX_LOADED_MODELS + 3):
        shutil.copy(source, registry.models_dir / f"copy{i}.model")
    reads = []
    real = registry_module.LoadModel
    monkeypatch.setattr(
        registry_module, "LoadModel", lambda p: reads.append(p) or real(p)
    )
    first = registry.scan()
    assert len(reads) == len(first) == registry_module.MAX_LOADED_MODELS + 4
    assert registry.scan() == first
    assert len(reads) == len(first)


def test_a_deleted_or_replaced_model_is_not_served_from_memory(registry, model_id):
    path = registry.models_dir / f"{model_id}.model"
    before = registry.load(model_id)
    assert registry.load(model_id) is before

    replaced = dict(before, target_feature="Cost")
    save_model(replaced, str(path))
    os.utime(path, ns=(1, 1))
    assert registry.load(model_id)["target_feature"] == "Cost"
    assert registry.get_info(model_id).target == "Cost"

    path.unlink()
    with pytest.raises(FileNotFoundError):
        registry.load(model_id)
    assert registry.scan() == []


# ---------------------------------------------------------------------------
# The same part, however it is spelled, gets the same price
# ---------------------------------------------------------------------------


@pytest.fixture(params=["flags", "flags_with_unknown"])
def coated_model(request, registry, tmp_path):
    """Coating doubles the price. The CSV holds pure True/False, or True/False
    next to an "unknown", which pandas reads as text."""
    import asyncio

    rng = np.random.default_rng(0)
    n = 120
    coated = rng.random(n) > 0.5
    df = pd.DataFrame({
        "Weight": rng.uniform(1, 9, n),
        "Coated": coated,
        "Supplier": rng.choice(["Texas Instruments", "Acme"], n),
        "Price": 1.0,
    })
    df["Price"] = 2 * df["Weight"] * np.where(coated, 2, 1)
    if request.param == "flags_with_unknown":
        df["Coated"] = df["Coated"].astype(str)
        df.loc[0, "Coated"] = "unknown"
    csv = tmp_path / "coated.csv"
    df.to_csv(csv, index=False)
    trained = _parse(asyncio.run(mcp_server.train(
        str(csv), "Price", features=["Weight", "Coated", "Supplier"],
        algorithm="xgboost", log_target="on",
    )))
    return trained["model_id"]


COATED_PART = {"Weight": 5, "Coated": True, "Supplier": "Texas Instruments"}


@pytest.mark.asyncio
async def test_a_flag_is_read_the_same_as_true_or_text(coated_model):
    async def price(**spec):
        r = _parse(await mcp_server.predict(coated_model, {**COATED_PART, **spec}))
        assert r["in_domain"]["status"] == "in_domain"
        return r["prediction"]

    plain = await price(Coated=False)
    assert await price(Coated=True) == pytest.approx(2 * plain, rel=0.15)
    for same in ("True", "true"):
        assert await price(Coated=same) == await price(Coated=True)
    assert await price(Coated="False") == plain
    assert await price(Supplier="texas  instruments") == await price()

    change = _parse(await mcp_server.what_if(coated_model, COATED_PART, {"Coated": False}))
    assert change["whatif"]["summary"]["direction"] == "saves"
    assert change["whatif"]["summary"]["effect_pct"] == pytest.approx(50, abs=8)


@pytest.mark.asyncio
async def test_a_number_with_units_is_refused_not_guessed(coated_model, tmp_path):
    part = {**COATED_PART, "Weight": "5 kg"}
    for call in (
        mcp_server.predict(coated_model, part),
        mcp_server.predict_batch(coated_model, [part]),
        mcp_server.explain(coated_model, part),
        mcp_server.predict_interval(coated_model, part),
        mcp_server.what_if(coated_model, COATED_PART, {"Weight": "5 kg"}),
    ):
        assert "5 kg" in _parse(await call)["error"]["message"]
    # In a file, one bad cell must not sink the other parts.
    csv = tmp_path / "batch.csv"
    pd.DataFrame([part, COATED_PART]).to_csv(csv, index=False)
    bad, good = _parse(await mcp_server.predict_from_csv(coated_model, str(csv)))["predictions"]
    assert (bad["in_domain"]["status"], good["in_domain"]["status"]) == ("unknown", "in_domain")


@pytest.mark.asyncio
async def test_what_if_never_vouches_for_a_supplier_it_has_not_seen(coated_model):
    for changes in ({"Supplier": "Nobody Ltd"}, {"Weight": 4000}):
        r = _parse(await mcp_server.what_if(coated_model, COATED_PART, changes))
        assert r["in_domain"]["status"] == "out_of_domain"
        assert r["whatif"]["summary"]["reliability"] == "quote"
        assert "outside what the model has seen" in r["whatif"]["summary"]["say_to_user"]
