"""The blend: P2Predict's default engine.

Three simple models look at the same parts and their estimates are averaged:

* a formula-like model, linear in log price and log size. Few parts are enough
  for it, and it keeps working at the edge of the data.
* extra trees, which pick up steps and combinations of specs.
* gradient boosted trees (XGBoost), which catch what the other two miss.

How much each one counts is learned, not assumed. Every model is trained five
times, each time leaving out a fifth of the parts, and prices the parts it did
not see. The weights (zero or more, adding up to one) are those that would have
priced the unseen parts best.

Those same left-out estimates then measure accuracy and set the likely range.
So nothing has to be held back: the final models learn from every part, where
the classic search gives up a fifth of them. On the 50-300 parts of a typical
category that is worth as much as the blending itself.

Rows with identical specs always go in the same fold. Otherwise a part bought
twice would be checked against its own twin and look better priced than a new
part ever will be.

A weighted sum of a linear model and trees is still additive, so the price
drivers in ``explain`` remain exact. No tuning is needed: the settings below
are fixed, one set for files up to 3,000 parts and one for larger files. Evidence and limits: ``research/blend_engine.md``.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from p2predict.preprocessing import build_preprocessor

MEMBERS = ("log_linear", "extra_trees", "xgboost")

# A model worth less than this is dropped: it costs time and memory at every
# prediction and moves no price anyone would notice.
MIN_WEIGHT = 0.01

# From this share of rows with a twin, accuracy is also measured the other way:
# on parts whose specs the model has already seen.
MIN_REPEAT_SHARE = 0.05


# Up to here the trees may split down to two parts. Beyond it that memorises
# noise and stores every row 300 times over (263 MB at 10,000 parts), so there
# are fewer, coarser forest trees, and boosting goes deeper instead. Measured in
# research/blend_engine.md.
MAX_ROWS_FOR_FINE_TREES = 3_000


def _member(name, numerical_cols, categorical_cols, winsorize_features, n_rows):
    """One untrained model. ``n_rows`` is the size of the whole file, so that the
    models in the folds are the same as the final ones."""
    big = n_rows > MAX_ROWS_FOR_FINE_TREES
    estimator = {
        "log_linear": lambda: RidgeCV(np.logspace(-3, 3, 19)),
        "extra_trees": lambda: ExtraTreesRegressor(
            150 if big else 300, min_samples_leaf=n_rows // 500 if big else 2,
            max_features=0.7, random_state=0, n_jobs=1,
        ),
        "xgboost": lambda: XGBRegressor(
            n_estimators=400 if big else 300, max_depth=6 if big else 4,
            learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            random_state=0, n_jobs=1, verbosity=0,
        ),
    }[name]()
    return Pipeline([
        ("preprocessor", build_preprocessor(
            numerical_cols, categorical_cols, name,
            winsorize_features=winsorize_features,
        )),
        ("model", estimator),
    ])


def spec_groups(X: pd.DataFrame) -> np.ndarray:
    """A number per row, shared by rows whose specs are all identical."""
    return X.groupby(list(X.columns), dropna=False, sort=False).ngroup().to_numpy()


def repeat_share(X: pd.DataFrame) -> float:
    """Share of rows whose exact specs also appear in another row."""
    return float(X.duplicated(keep=False).mean())


def specs_can_be_split(X: pd.DataFrame) -> bool:
    """Whether identical specs can be kept out of their own fold at all. False
    only when every row has the same specs, where there is nothing to hold out:
    the check then says how well the model prices a part it has already bought,
    which is a weaker claim and must be reported as one."""
    return int(spec_groups(X).max()) >= 1


def spec_folds(X: pd.DataFrame, n_folds: int):
    """Folds that never split identical specs. With fewer distinct specs than
    folds there is one fold per spec, which still keeps twins together; with a
    single distinct spec there is nothing to separate and the rows are split as
    they come (see ``specs_can_be_split``)."""
    groups = spec_groups(X)
    n_groups = groups.max() + 1
    if n_groups < 2:
        groups, n_groups = np.arange(len(X)), len(X)
    folds = KFold(min(n_folds, n_groups), shuffle=True, random_state=0)
    for _, held_out in folds.split(np.zeros(n_groups)):
        out = np.isin(groups, held_out)
        yield np.flatnonzero(~out), np.flatnonzero(out)


def _blend_weights(estimates: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights, zero or more and adding up to one, with the least squared error."""
    k = estimates.shape[1]
    equal = np.full(k, 1.0 / k)
    scale = np.var(y) or 1.0
    fit = minimize(
        lambda w: np.mean((y - estimates @ w) ** 2) / scale, equal,
        bounds=[(0.0, 1.0)] * k, method="SLSQP",
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
    )
    weights = np.where(fit.x >= MIN_WEIGHT, fit.x, 0.0)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        return equal
    return weights / weights.sum()


class BlendRegressor(RegressorMixin, BaseEstimator):
    """Fits the three models and their weights. ``X`` is the raw spec table.

    After ``fit``: ``members_`` (name, fitted pipeline, weight), and
    ``left_out_``, the blend's estimate for each training row by models that
    never saw that row's specs. When many rows repeat each other's specs,
    ``left_out_repeat_`` holds the estimates by models that never saw the row
    but may have seen its twin: how well a part you already buy is priced.
    ``specs_split_`` is False when every row has the same specs, so even
    ``left_out_`` could only be checked against twins.
    """

    def __init__(self, numerical_cols, categorical_cols, n_folds=5,
                 winsorize_features=False):
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols
        self.n_folds = n_folds
        self.winsorize_features = winsorize_features

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if len(X) < 4:
            raise ValueError("At least 4 parts are needed to train a model.")
        self.specs_split_ = specs_can_be_split(X)
        folds = list(spec_folds(X, self.n_folds))
        repeats = []
        if repeat_share(X) >= MIN_REPEAT_SHARE:
            k = min(self.n_folds, len(X))
            repeats = list(KFold(k, shuffle=True, random_state=0).split(X))

        def fit_one(name, rows=None, held_out=None):
            pipeline = _member(
                name, self.numerical_cols, self.categorical_cols,
                self.winsorize_features, len(X),
            )
            if rows is None:
                return pipeline.fit(X, y)
            return pipeline.fit(X.iloc[rows], y[rows]).predict(X.iloc[held_out])

        # Threads, not processes: the tree builders release Python's lock, and
        # starting processes would take longer than training a small catalogue.
        jobs = [(name, *fold) for fold in folds + repeats for name in MEMBERS]
        jobs += [(name,) for name in MEMBERS]
        done = joblib.Parallel(n_jobs=-1, prefer="threads")(
            joblib.delayed(fit_one)(*job) for job in jobs
        )
        def collect(start, n):
            table = np.empty((len(X), len(MEMBERS)))
            for (name, _, held_out), estimate in zip(jobs[start:start + n], done[start:]):
                table[held_out, MEMBERS.index(name)] = estimate
            return table

        n_new = len(folds) * len(MEMBERS)
        estimates = collect(0, n_new)
        weights = _blend_weights(estimates, y)
        self.left_out_ = estimates @ weights
        self.left_out_repeat_ = (
            collect(n_new, len(repeats) * len(MEMBERS)) @ weights if repeats else None
        )
        self.members_ = [
            (name, pipeline, float(w))
            for name, pipeline, w in zip(MEMBERS, done[-len(MEMBERS):], weights)
            if w > 0
        ]
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X):
        return sum(w * np.asarray(p.predict(X), dtype=float) for _, p, w in self.members_)
