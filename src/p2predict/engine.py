"""One training flow behind the CLI, the MCP server and the Python API.

``fit_price_model`` picks the engine, trains it, and measures it on parts the
model had not seen. The three surfaces only differ in how they collect the
options and show the result.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from p2predict.blend import BlendRegressor
from p2predict.feature_selection import DEFAULT_MAX_FEATURES
from p2predict.domain import numeric_domain_from_frame
from p2predict.intervals import calibration_from_estimates
from p2predict.prepare_data import (
    Get_Column_Types,
    normalise_types,
    prepare_data,
    read_dates,
    rows_with_a_price,
)
from p2predict.trained_model_io import Serialize_Trained_Model
from p2predict.training import (
    ALGORITHMS,
    TooFewParts,
    auto_train,
    extract_feature_importances,
    resolve_log_target,
    start_training,
)

# What a caller can ask for. "auto" is the blend wherever it was shown to be
# at least as good, and the classic search everywhere else.
ENGINES = ("auto", "blend", "search", *ALGORITHMS)

# Fewer rows than this and a fold holds one or two parts.
BLEND_MIN_ROWS = 20
# The blend was more accurate at every size tried up to 43,000 parts; beyond that
# nothing shows it is. Measured in research/blend_engine.md.
BLEND_MAX_ROWS = 40_000
BLEND_MAX_SPECS = 10


@dataclass
class TrainedModel:
    """A fitted model and everything measured about it."""

    model: object
    algorithm: str
    target: str
    features: list[str]
    log_target: bool
    log_target_decision: str
    # Actual prices and the estimates for them by a model that had not seen
    # the part. ``check_method`` says how: "cross_checked" (every part, blend)
    # or "held_out" (a fifth of them, classic search).
    checked_actual: np.ndarray
    checked_estimate: np.ndarray
    check_method: str
    calibration: dict
    background: pd.DataFrame
    domain: dict
    n_trained: int
    scores: dict = field(default_factory=dict)
    importances: list | None = None
    # Typical % error on parts whose exact specs were already in the data.
    # Only measured when a good share of the rows are repeats.
    repeat_error_pct: float | None = None
    repeat_share: float = 0.0
    # Estimate for each training part by models that never saw its specs, so a
    # price in the user's own file is never judged by a model that learned it.
    unseen_estimates: dict = field(default_factory=dict)
    # Fingerprints of the specs-and-price rows the model was trained on, so a
    # file handed back for screening can be recognised as that same history.
    trained_purchases: list = field(default_factory=list)
    source_csv: str | None = None
    # How many different parts carried each supplier, material and so on.
    category_counts: dict = field(default_factory=dict)

    def metadata(self) -> dict:
        """The dict that is saved as the ``.model`` file."""
        from sklearn.metrics import r2_score

        data = Serialize_Trained_Model(
            self.algorithm, self.features, self.target, self.model,
            r2_score(self.checked_actual, self.checked_estimate),
            log_target=self.log_target,
            background_sample=self.background,
            calibration=self.calibration,
            feature_domain=self.domain,
        )
        data.update(
            holdout_y_test=np.asarray(self.checked_actual, dtype=float).tolist(),
            holdout_y_pred=np.asarray(self.checked_estimate, dtype=float).tolist(),
            check_method=self.check_method,
            n_trained=self.n_trained,
            repeat_error_pct=self.repeat_error_pct,
            repeat_share=self.repeat_share,
            unseen_estimates=self.unseen_estimates,
            trained_purchases=self.trained_purchases,
            source_csv=self.source_csv,
            importances=self.importances,
            category_counts=self.category_counts,
        )
        return data


def purchase_keys(X: pd.DataFrame, prices) -> list[str]:
    """A fingerprint of each row's specs *and* the price on it, so a later file
    can be recognised as the one the model was trained on without the model
    carrying a copy of what was paid."""
    return [
        hashlib.blake2b(f"{key}|{float(price):.12g}".encode(), digest_size=8).hexdigest()
        for key, price in zip(spec_keys(X), prices)
    ]


def spec_keys(X: pd.DataFrame) -> list[str]:
    """A short fingerprint of each row's specs. One-way: a model file must not
    become a second copy of the user's purchasing history."""
    def text(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (bool, np.bool_, str)):
            return str(value)
        return repr(float(value))

    return [
        hashlib.blake2b("\x1f".join(map(text, row)).encode(), digest_size=8).hexdigest()
        for row in X.itertuples(index=False, name=None)
    ]


def one_row_per_part(X: pd.DataFrame) -> np.ndarray:
    """Row positions, one for each distinct set of specs.

    Thirty purchases of one part are one check on how well a new part is priced,
    not thirty. Counted as thirty, six parts looked like a well-tested model and
    the likely ranges held for a third of new parts instead of nine in ten. The
    row is picked at random rather than averaged, so the normal difference
    between two purchases of a part still counts.
    """
    order = np.random.RandomState(0).permutation(len(X))
    kept = ~X.iloc[order].duplicated().to_numpy()
    return np.sort(order[kept])


def choose_engine(y, *, engine="auto", time_aware=False, log_target_mode="auto") -> str:
    """Resolve "auto" to "blend" or "search"."""
    if engine not in ENGINES:
        raise ValueError(f"Unknown algorithm '{engine}'. Choose from {list(ENGINES)}.")
    y = pd.to_numeric(pd.Series(np.asarray(y)), errors="coerce").to_numpy(dtype=float)
    blockers = []
    if time_aware:
        blockers.append("a time column asks for a split by date, which the blend doesn't do")
    if log_target_mode == "off" or not (y > 0).all():
        blockers.append("it needs prices above zero, modelled on a percentage scale")
    if len(y) < BLEND_MIN_ROWS:
        blockers.append(f"it needs at least {BLEND_MIN_ROWS} parts")
    if engine == "blend" and blockers:
        raise ValueError("The blend can't be used here: " + "; ".join(blockers) + ".")
    if engine != "auto":
        return engine
    return "search" if blockers or len(y) > BLEND_MAX_ROWS else "blend"


def spec_limit(y, *, engine="auto", time_aware=False, log_target_mode="auto") -> int:
    """How many specs to pick by itself. The blend gains from more of them; the
    classic search was only ever tuned and tested with six."""
    try:
        chosen = choose_engine(
            y, engine=engine, time_aware=time_aware, log_target_mode=log_target_mode
        )
    except ValueError:      # reported properly when training starts
        chosen = "search"
    return BLEND_MAX_SPECS if chosen == "blend" else DEFAULT_MAX_FEATURES


def fit_price_model(
    data: pd.DataFrame, features, target: str, *, engine="auto", tune=None,
    budget="fast", log_target_mode="auto", time_column=None,
    winsorize_features=False, source_csv=None,
) -> TrainedModel:
    """Train on ``data`` and measure the result on parts it had not seen.

    ``tune`` only concerns a single named algorithm; by default it is tuned
    when ``budget`` is "thorough".
    """
    features = [c for c in features if c != time_column]
    if target in features:
        raise ValueError(
            f"'{target}' is the price being predicted, so it can't also be a spec. "
            "A model trained on its own answer looks perfect and knows nothing."
        )
    data, _ = rows_with_a_price(data, target, log_target_mode)
    data = data.reset_index(drop=True)      # row labels may repeat after a concat
    if time_column is not None:
        data = data.assign(**{time_column: read_dates(data[time_column], time_column)})
    data = data.assign(**{
        c: v for c, v in normalise_types(data[features]).items()
    })
    chosen = choose_engine(
        data[target], engine=engine, time_aware=time_column is not None,
        log_target_mode=log_target_mode,
    )
    if chosen == "blend":
        result = _fit_blend(data[features], data[target].astype(float), budget,
                            log_target_mode, winsorize_features)
        X_seen = data[features]
    else:
        try:
            if len(data) < 2:
                raise TooFewParts()
            result, X_seen = _fit_classic(
                data, features, target, chosen, tune, budget, log_target_mode,
                time_column, winsorize_features,
            )
        except TooFewParts:
            # Counted here: the search only sees the four fifths it trains on.
            raise TooFewParts(len(data)) from None
    y_seen = data.loc[X_seen.index, target].astype(float)
    # Buying one part eight times is still knowing one part.
    distinct = X_seen.drop_duplicates()
    trained = TrainedModel(
        target=target, features=list(features), n_trained=len(X_seen),
        trained_purchases=purchase_keys(X_seen, y_seen),
        background=X_seen.sample(min(100, len(X_seen)), random_state=0)
        .reset_index(drop=True),
        domain=numeric_domain_from_frame(X_seen),
        source_csv=source_csv,
        category_counts={
            col: distinct[col].dropna().astype(str).value_counts().to_dict()
            for col in Get_Column_Types(X_seen)[1]
        },
        **result,
    )
    # A report without this block is still a report.
    try:
        trained.importances = extract_feature_importances(trained.model, X_seen)
    except Exception:
        trained.importances = None
    return trained


def _fit_blend(X, y, budget, log_target_mode, winsorize_features) -> dict:
    from p2predict.blend import repeat_share

    numerical, categorical = Get_Column_Types(X)
    model = TransformedTargetRegressor(
        BlendRegressor(
            list(numerical), list(categorical),
            n_folds=10 if budget == "thorough" else 5,
            winsorize_features=winsorize_features,
        ),
        func=np.log, inverse_func=np.exp,
    ).fit(X, y)
    blend = model.regressor_
    estimate = np.exp(blend.left_out_)

    repeat_error = None
    if not blend.specs_split_:
        # One distinct spec in the whole file: the check could only be against
        # twins of the part itself, which says nothing about a new part.
        repeat_error = None
    if blend.left_out_repeat_ is not None:
        twin = X.duplicated(keep=False).to_numpy()
        off = np.abs(np.exp(blend.left_out_repeat_[twin]) / y.to_numpy()[twin] - 1)
        repeat_error = float(100 * np.median(off))
    # With one part in the whole file there is nothing else to count.
    each = one_row_per_part(X) if blend.specs_split_ else np.arange(len(X))
    # Measured and recorded; the saved model doesn't need them.
    del blend.left_out_, blend.left_out_repeat_

    return dict(
        model=model, algorithm="blend", log_target=True,
        log_target_decision=(
            "manual:on" if log_target_mode == "on" else "auto:positive_price"
        ),
        checked_actual=y.to_numpy()[each], checked_estimate=estimate[each],
        check_method="cross_checked" if blend.specs_split_ else "repeats_only",
        calibration=calibration_from_estimates(y.to_numpy()[each], estimate[each], True),
        scores={name: weight for name, _, weight in blend.members_},
        repeat_error_pct=repeat_error, repeat_share=repeat_share(X),
        unseen_estimates=dict(zip(spec_keys(X), map(float, estimate))),
    )


# Cross-fitting the classic engine means refitting it once per fold. Above this
# many rows that is minutes rather than seconds, so the estimates are left out
# and anything that needs them says so instead of guessing.
CROSS_FIT_MAX_ROWS = 20_000


def _classic_unseen(X_train, y_train, numerical, categorical, algorithm, options):
    """Out-of-fold estimates for the rows the classic engine trained on.

    Without them, screening the file the model was trained on lets every part
    vouch for its own price: the model has already seen that price, so the gap
    to it is near zero however odd the price is.
    """
    import joblib

    from p2predict.blend import spec_folds

    if len(X_train) > CROSS_FIT_MAX_ROWS or len(X_train) < 8:
        return {}

    def one(rows, held_out):
        model, _, _ = start_training(
            X_train.iloc[rows], y_train.iloc[rows], numerical, categorical,
            algorithm, tune=False, **options,
        )
        return held_out, np.asarray(model.predict(X_train.iloc[held_out]), dtype=float)

    folds = list(spec_folds(X_train, 5))
    done = joblib.Parallel(n_jobs=-1, prefer="threads")(
        joblib.delayed(one)(*fold) for fold in folds
    )
    estimate = np.full(len(X_train), np.nan)
    for held_out, values in done:
        estimate[held_out] = values
    keys = spec_keys(X_train)
    return {
        key: float(value) for key, value in zip(keys, estimate)
        if np.isfinite(value) and value > 0
    }


def _fit_classic(data, features, target, algorithm, tune, budget, log_target_mode,
                 time_column, winsorize_features):
    X_train, X_test, y_train, y_test, numerical, categorical = prepare_data(
        data, features, target, time_column=time_column
    )
    log_target, decision = resolve_log_target(y_train, mode=log_target_mode)
    options = dict(
        budget=budget, time_aware=time_column is not None,
        log_target=log_target, winsorize_features=winsorize_features,
    )
    scores: dict = {}
    if algorithm == "search":
        model, algorithm, scores, log_target = auto_train(
            X_train, y_train, numerical, categorical, **options
        )
    else:
        model, _, log_target = start_training(
            X_train, y_train, numerical, categorical, algorithm,
            tune=budget == "thorough" if tune is None else tune, **options,
        )
    estimate = np.asarray(model.predict(X_test), dtype=float)
    each = one_row_per_part(X_test)
    # The held-out rows are already unseen; the trained rows need cross-fitting.
    unseen = dict(zip(spec_keys(X_test), map(float, estimate)))
    # Not with a time column: its folds are random, which would price a part
    # with models that learned from later purchases.
    unseen.update(_classic_unseen(
        X_train, y_train, numerical, categorical, algorithm,
        {**options, "log_target": bool(log_target)},
    ) if time_column is None else {})
    return dict(
        model=model, algorithm=algorithm, log_target=bool(log_target),
        log_target_decision=decision,
        checked_actual=y_test.to_numpy(dtype=float)[each],
        checked_estimate=estimate[each],
        check_method="held_out",
        calibration=calibration_from_estimates(
            y_test.to_numpy(dtype=float)[each], estimate[each], bool(log_target)
        ),
        scores={k: float(v) for k, v in scores.items()},
        unseen_estimates=unseen,
    ), X_train
