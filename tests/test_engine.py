"""The blend and the shared training flow."""
import joblib
import numpy as np
import pandas as pd
import pytest

import p2predict
from p2predict.blend import MEMBERS, BlendRegressor, spec_folds
from p2predict.engine import choose_engine, fit_price_model, spec_keys
from p2predict.explain import explain_batch
from p2predict.model_utils import inner_pipeline
from tests.conftest import make_priced_parts

SPECS = ["Weight", "Region", "Supplier"]


def test_identical_specs_never_sit_on_both_sides_of_a_fold():
    X = pd.concat([make_priced_parts(60)[SPECS]] * 3, ignore_index=True)
    X.loc[0, "Region"] = X.loc[60, "Region"] = X.loc[120, "Region"] = None
    keys, tested = np.array(spec_keys(X)), []
    for seen, held_out in spec_folds(X, 5):
        assert not set(keys[seen]) & set(keys[held_out])
        tested.extend(held_out)
    assert sorted(tested) == list(range(len(X)))


def test_repeat_purchases_do_not_flatter_the_accuracy():
    """Each part was bought four times, and its price depends partly on something
    the specs don't show. A model that has seen a twin knows that part; for a new
    part it can't. The headline figure must be the second one."""
    parts = make_priced_parts(60)
    parts["Price"] *= np.exp(np.random.default_rng(0).normal(0, 0.5, 60))
    fitted = fit_price_model(pd.concat([parts] * 4, ignore_index=True), SPECS, "Price")
    new = 100 * np.median(np.abs(fitted.checked_estimate / fitted.checked_actual - 1))
    assert fitted.repeat_share == 1.0
    assert new > 20 and fitted.repeat_error_pct < 0.85 * new


def test_the_blend_is_the_weighted_sum_of_its_members(_blend_model):
    blend = inner_pipeline(_blend_model.data["model"])
    assert isinstance(blend, BlendRegressor)
    assert {name for name, _, _ in blend.members_} <= set(MEMBERS)
    assert sum(w for _, _, w in blend.members_) == pytest.approx(1)
    X = make_priced_parts(20, seed=9)[SPECS]
    by_hand = sum(w * pipeline.predict(X) for _, pipeline, w in blend.members_)
    assert np.allclose(np.exp(by_hand), _blend_model.predict(X))


@pytest.mark.parametrize("weights", [(1, 0, 0), (0.2, 0.3, 0.5)])
def test_price_drivers_add_up_exactly_whatever_the_weights(weights):
    parts = make_priced_parts(80)
    model = fit_price_model(parts, SPECS, "Price").model
    blend = model.regressor_
    full = BlendRegressor(blend.numerical_cols, blend.categorical_cols)
    full.fit(parts[SPECS], np.log(parts["Price"]))
    from p2predict.blend import _member

    blend.members_ = [
        (name, _member(name, ["Weight"], ["Region", "Supplier"], False, len(parts))
         .fit(parts[SPECS], np.log(parts["Price"])), w)
        for name, w in zip(MEMBERS, weights) if w
    ]
    X = parts[SPECS].head(5)
    for e, price in zip(explain_batch(model, X, parts[SPECS]), model.predict(X)):
        assert e.baseline + sum(e.contributions.values()) == pytest.approx(e.prediction, abs=1e-4)
        assert e.predicted_price == pytest.approx(price, rel=1e-4)


def test_same_data_same_model():
    parts = make_priced_parts(60)
    a, b = (fit_price_model(parts, SPECS, "Price") for _ in range(2))
    assert np.array_equal(a.checked_estimate, b.checked_estimate)


def test_likely_ranges_hold_on_parts_nobody_showed_the_model(blend_model):
    fresh = make_priced_parts(400, seed=77)
    ranges = blend_model.predict_interval(fresh[SPECS], 0.90)
    inside = np.mean([r.low <= p <= r.high for r, p in zip(ranges, fresh["Price"])])
    assert 0.85 <= inside <= 0.97


@pytest.mark.parametrize("y, options, expected", [
    (np.ones(100), {}, "blend"),
    (np.ones(100), {"time_aware": True}, "search"),
    (np.ones(100), {"log_target_mode": "off"}, "search"),
    (np.r_[0.0, np.ones(100)], {}, "search"),
    (np.ones(10), {}, "search"),
    (np.ones(40_000), {}, "blend"),
    (np.ones(40_001), {}, "search"),
    (np.ones(40_001), {"engine": "blend"}, "blend"),
    (np.ones(100), {"engine": "ridge"}, "ridge"),
])
def test_when_the_blend_is_used(y, options, expected):
    assert choose_engine(y, **options) == expected


def test_a_large_file_gets_coarser_trees_and_a_small_model_file(tmp_path):
    """At this size the settings for small files made a file of about 100 MB."""
    fitted = fit_price_model(make_priced_parts(4_000), SPECS, "Price")
    assert fitted.algorithm == "blend" and fitted.check_method == "cross_checked"
    path = tmp_path / "m.model"
    joblib.dump(fitted.metadata(), path)
    assert path.stat().st_size < 20e6
    off = np.abs(fitted.checked_estimate / fitted.checked_actual - 1)
    assert np.median(off) < 0.08          # the noise in these prices is 8%


@pytest.mark.parametrize("n_rows, trees, smallest_leaf", [
    (300, 300, 2), (3_000, 300, 2), (3_001, 150, 6), (40_000, 150, 80),
])
def test_small_files_keep_the_settings_they_were_tested_with(n_rows, trees, smallest_leaf):
    from p2predict.blend import _member

    forest = _member("extra_trees", ["Weight"], [], False, n_rows).named_steps["model"]
    assert (forest.n_estimators, forest.min_samples_leaf) == (trees, smallest_leaf)


def test_asking_for_the_blend_where_it_cannot_work_says_why():
    with pytest.raises(ValueError, match="above zero"):
        choose_engine(np.r_[0.0, np.ones(100)], engine="blend")
    with pytest.raises(ValueError, match="Unknown algorithm"):
        choose_engine(np.ones(100), engine="magic")


def test_the_model_file_keeps_no_copy_of_the_training_table(_blend_model):
    """Prices are kept for the accuracy check, but not next to the specs."""
    data = _blend_model.data
    assert not hasattr(inner_pipeline(data["model"]), "left_out_")
    assert all(len(k) == 16 for k in data["unseen_estimates"])
    assert len(data["background_sample"]) <= 100 and "Price" not in data["background_sample"]


def test_classic_engine_by_date_checks_on_the_latest_parts():
    parts = make_priced_parts(80).assign(
        Date=pd.date_range("2024-01-01", periods=80)[::-1]
    )
    fitted = fit_price_model(parts, [*SPECS, "Date"], "Price", engine="ridge", time_column="Date")
    assert fitted.features == SPECS and fitted.check_method == "held_out"
    latest = parts.sort_values("Date")["Price"].tail(16)
    assert np.allclose(fitted.checked_actual, latest)


def test_folds_never_share_specs_even_with_few_distinct_parts():
    """With fewer distinct specs than folds there is one fold per spec. The old
    rule fell back to plain row folds, so a model was checked on parts whose
    twins it had trained on and called itself cross-checked."""
    from p2predict.blend import spec_folds, spec_groups

    parts = pd.concat([pd.DataFrame({
        "Weight": [10.0, 20.0, 30.0, 40.0], "Region": ["EU", "CN", "EU", "CN"],
    })] * 15, ignore_index=True)
    groups = spec_groups(parts)
    for n_folds in (5, 10):
        folds = list(spec_folds(parts, n_folds))
        assert len(folds) == 4
        for trained_on, held_out in folds:
            assert not set(groups[trained_on]) & set(groups[held_out])


@pytest.mark.parametrize("engine", ["search", "ridge", "random_forest"])
def test_the_classic_engines_price_their_own_parts_without_them(engine, blend_parts):
    """Screening the file the model was trained on only works if the model can
    price each part without having seen it. The classic engines stored no such
    estimate, so a planted price was compared with a model that had learned it."""
    import p2predict

    # The overpriced parts are in the file the model learns from, which is the
    # whole difficulty: the model has already been taught that these parts cost
    # this much, so its own estimate for them is close to what was paid.
    dearer = blend_parts.copy()
    dearer.loc[:9, "Price"] *= 1.6
    model = p2predict.train(
        dearer, "Price", ["Weight", "Region", "Supplier"], algorithm=engine,
    )
    assert len(model.data.get("unseen_estimates") or {}) > 0.8 * len(dearer)

    def planted_in_top_20(m):
        table, _ = m.find_overpriced(dearer, "Price")
        top = table.head(20)["id"].str.removeprefix("row ").astype(int)
        return int((top <= 10).sum())

    blind = p2predict.PriceModel({**model.data, "unseen_estimates": {}})
    assert planted_in_top_20(model) >= 4          # 1.3 would be chance
    if engine != "ridge":
        # One global line barely bends around ten parts, so ridge has little
        # self-vouching to undo; a tree memorises them.
        assert planted_in_top_20(model) > planted_in_top_20(blind)


# --- files too small to train on --------------------------------------------


@pytest.mark.parametrize("n", [1, 5])
def test_a_file_that_is_too_small_says_so_and_counts_the_parts(n):
    data = make_priced_parts(n)
    with pytest.raises(ValueError, match=rf"Too few parts to train on: {n} with a price.*at least 20"):
        fit_price_model(data, ["Weight", "Region", "Supplier"], "Price")


@pytest.mark.parametrize("n, time_column, budget", [
    (10, None, "fast"), (20, None, "fast"), (22, "Bought", "fast"), (30, "Bought", "thorough"),
])
def test_the_search_never_chooses_on_an_undefined_score(n, time_column, budget):
    """It compared candidates on so few parts that R² was undefined: no winner,
    and a crash on None."""
    data = make_priced_parts(n).assign(
        Bought=pd.date_range("2025-01-01", periods=n).astype(str))
    fitted = fit_price_model(
        data, ["Weight", "Region", "Supplier"], "Price", engine="search",
        time_column=time_column, budget=budget,
    )
    assert len(fitted.scores) == 3 and all(np.isfinite(v) for v in fitted.scores.values())


# --- files that aren't models -----------------------------------------------


def test_a_file_that_is_not_a_model_is_named_not_a_traceback(tmp_path):
    csv, other, cut = tmp_path / "parts.csv", tmp_path / "other.model", tmp_path / "cut.model"
    make_priced_parts(30).to_csv(csv, index=False)
    joblib.dump([1, 2, 3], other)
    joblib.dump({"model": list(range(5000)), "target_feature": "Price"}, cut)
    cut.write_bytes(cut.read_bytes()[:2000])
    empty = tmp_path / "empty.model"
    empty.touch()
    for path in (csv, other, cut, empty):
        with pytest.raises(ValueError, match=path.name):
            p2predict.load_model(path)
    with pytest.raises(FileNotFoundError):
        p2predict.load_model(tmp_path / "missing.model")
