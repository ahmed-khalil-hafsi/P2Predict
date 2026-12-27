import inspect

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from p2predict.outliers import IQR_MULTIPLIER, detect_outliers

TREE_FAMILY = {"random_forest", "xgboost", "extra_trees"}
LINEAR_FAMILY = {"ridge", "lasso", "log_linear"}

# XGBoost handles NaN natively (it learns a default split direction), so we
# pass NaNs straight through for it. Every other estimator we support rejects
# NaN, so their preprocessors impute first.
_NAN_NATIVE = {"xgboost"}

# Target cross-fitting fold count. The encoder learns each category's mean
# target on out-of-fold rows (so the training encoding can't leak the row's
# own label). 5 folds, seeded for reproducibility — the same property the HPO
# fixes in v0.9.x restored elsewhere.
_TARGET_ENCODER_FOLDS = 5
_TARGET_ENCODER_SEED = 0
# scikit-learn 1.9+ marks TargetEncoder.random_state as deprecated (its default
# becomes the string "deprecated") and wants the seed on a CV splitter instead.
_TARGET_ENCODER_TAKES_SPLITTER = (
    inspect.signature(TargetEncoder.__init__).parameters["random_state"].default
    == "deprecated"
)


MAX_ONE_HOT = 300


def source_columns(preprocessor) -> list[str]:
    """The spec behind each column the fitted preprocessor puts out, in order.

    Read from the encoders, not from the output names: "finish" with the value
    "type_B" is named finish_type_B, which reads as a column "finish_type".
    """
    out = []
    for _, transformer, columns in preprocessor.transformers_:
        if transformer == "drop" or not len(columns):
            continue
        last = transformer[-1] if isinstance(transformer, Pipeline) else transformer
        widths = getattr(last, "_n_features_outs", None)
        if widths is None:
            widths = [1] * len(columns)
        for column, width in zip(columns, widths):
            out += [column] * int(width)
    return out


class FeatureClipper(TransformerMixin, BaseEstimator):
    """Winsorize numeric columns at Tukey IQR bounds learned during ``fit``.

    Living inside the saved pipeline means the caps are learned from the
    training rows only (per fold during CV) and applied on every predict call.
    Capping the CSV before training left the model predicting on raw values,
    so a linear model extrapolated without limit past the caps.
    """

    def __init__(self, multiplier=IQR_MULTIPLIER):
        self.multiplier = multiplier

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = arr.shape[1]
        lower, upper = [], []
        for j in range(arr.shape[1]):
            _, lo, hi = detect_outliers(arr[:, j], multiplier=self.multiplier)
            lower.append(-np.inf if np.isnan(lo) else lo)
            upper.append(np.inf if np.isnan(hi) else hi)
        self.lower_ = np.asarray(lower, dtype=float)
        self.upper_ = np.asarray(upper, dtype=float)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = getattr(
                self, "feature_names_in_",
                [f"x{i}" for i in range(self.n_features_in_)],
            )
        return np.asarray(input_features, dtype=object)


class LogWhereWide(TransformerMixin, BaseEstimator):
    """Take the log of positive numeric columns that span a wide range.

    Price usually scales as a power of size, weight or capacity, which is a
    straight line once both sides are logged. Columns with negative values or
    many zeros, or that barely vary, stay as they are. Values are floored at half
    the smallest positive one, so a stray zero can't become -infinity.
    """

    def __init__(self, min_ratio=3.0, max_zero_share=0.05):
        self.min_ratio = min_ratio
        self.max_zero_share = max_zero_share

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        high = X.max(axis=0)
        # A few zeros mean "not recorded". One used to switch the log off for the
        # whole column, which made the typical error several times larger.
        few_zeros = (X.min(axis=0) >= 0) & (
            (X == 0).mean(axis=0) <= self.max_zero_share
        )
        low = np.where(X > 0, X, np.inf).min(axis=0)
        self.log_ = few_zeros & np.isfinite(low) & (high > self.min_ratio * np.maximum(low, 1e-300))
        self.floor_ = np.where(self.log_, low / 2.0, -np.inf)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)
        X[:, self.log_] = np.log(np.maximum(X[:, self.log_], self.floor_[self.log_]))
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


class _AdaptiveTargetEncoder(TargetEncoder):
    """TargetEncoder whose internal cross-fitting fold count shrinks to the
    sample size.

    Plain ``TargetEncoder`` uses a 5-fold split for the leakage-free training
    encoding and raises ``n_splits > n_samples`` when handed fewer than 5
    rows. That happens routinely: ``HalvingRandomSearchCV`` trains early rungs
    on tiny sub-samples, and real procurement datasets can be a few dozen
    parts. We clamp the fold count to the data at fit time (and skip
    cross-fitting entirely below 2 rows, where there is nothing to hold out),
    so the encoder is robust on small data instead of crashing model
    selection. ``transform`` is unaffected — it always uses the full-data
    category means computed by ``fit``.

    The fold shuffle is seeded so training is reproducible. scikit-learn
    1.5–1.8 only accept an int ``cv``, so there the seed goes through the
    encoder's own ``random_state``. scikit-learn 1.9 deprecated that argument
    (removed in 1.11) and warns on every fit, so there we pass the same seeded
    ``KFold`` as ``cv`` instead. Both give identical folds: for a continuous
    target ``TargetEncoder`` builds exactly that ``KFold`` from the int.
    """

    def fit_transform(self, X, y=None, **fit_params):
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        if n < 2:
            # Nothing to cross-fit; fall back to the plain fit+transform.
            return self.fit(X, y).transform(X)
        n_splits = min(_TARGET_ENCODER_FOLDS, n)
        if _TARGET_ENCODER_TAKES_SPLITTER:
            from sklearn.model_selection import KFold

            self.cv = KFold(
                n_splits=n_splits, shuffle=True, random_state=_TARGET_ENCODER_SEED
            )
        else:
            self.cv = n_splits
        return super().fit_transform(X, y, **fit_params)


def _target_encoder():
    """Smoothed, cross-fitted target encoder for tree-model categoricals.

    Replaces the previous OrdinalEncoder. Ordinal codes are *arbitrary*
    (alphabetical) integers, so a tree's threshold split on the code groups
    alphabetically-adjacent categories together — which destroys the signal
    for high-cardinality *nominal* features. The classic failure: in a
    used-vehicle model "tesla" gets the integer next to "toyota", so XGBoost
    prices a premium EV like a commodity sedan. Target encoding instead maps
    each category to its (smoothed, out-of-fold) mean target, so the code
    *orders by price* and a single tree split cleanly separates premium from
    commodity. ``smooth="auto"`` shrinks sparse categories toward the global
    mean (an empirical-Bayes prior), which is why it also *helps* small
    datasets rather than overfitting them.

    A most-frequent imputer runs first: ``TargetEncoder`` raises on a NaN
    category it never saw at fit time (it cannot match a float-nan against
    string categories), so we fill missing categoricals before encoding —
    the same guard the linear/one-hot path uses. Categories that are unseen
    at predict time are still handled natively (encoded to the target mean).
    """
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("target", _AdaptiveTargetEncoder(
                target_type="continuous", smooth="auto",
                **({} if _TARGET_ENCODER_TAKES_SPLITTER
                   else {"random_state": _TARGET_ENCODER_SEED}))),
        ]
    )


def build_preprocessor(numerical_cols, categorical_cols, model_family="tree",
                       winsorize_features=False):
    # Trees get target-encoded categoricals (one price-ordered numeric column
    # per feature); linear models get scaled numerics and one-hot categoricals.
    #
    # NaN handling is per-family so auto mode (which compares all three
    # algorithms on the same NaN-containing data) works end to end:
    #   - xgboost: numeric NaNs pass through untouched (native support).
    #   - random_forest: numeric NaNs imputed (sklearn forests reject NaN).
    #   - ridge/lasso: numeric NaNs imputed (linear models reject NaN).
    # Categorical NaNs are absorbed by the encoder in every family (TargetEncoder
    # encodes a missing/unseen category to the target mean; OneHotEncoder is
    # fed a most-frequent imputer for the linear path).
    impute = model_family not in _NAN_NATIVE

    if model_family in TREE_FAMILY or model_family == "tree":
        if impute:
            numerical_transformer = SimpleImputer(strategy="median")
        else:
            numerical_transformer = "passthrough"
        categorical_transformer = _target_encoder()
    elif model_family in LINEAR_FAMILY or model_family == "linear":
        numerical_transformer = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                *([("log", LogWhereWide())] if model_family == "log_linear" else []),
                ("scale", StandardScaler()),
            ]
        )
        categorical_transformer = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    # Thousands of suppliers or finishes made one fit take
                    # longer than everything else together. The rare ones share
                    # a column here; the trees still see each by itself.
                    max_categories=(
                        MAX_ONE_HOT if model_family == "log_linear" else None
                    ),
                )),
            ]
        )
    else:
        raise ValueError(f"Unknown model family: {model_family}")

    if winsorize_features:
        if numerical_transformer == "passthrough":
            numerical_transformer = FeatureClipper()
        elif isinstance(numerical_transformer, Pipeline):
            numerical_transformer.steps.insert(0, ("clip", FeatureClipper()))
        else:
            numerical_transformer = Pipeline(
                steps=[("clip", FeatureClipper()), ("impute", numerical_transformer)]
            )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, list(numerical_cols)),
            ("cat", categorical_transformer, list(categorical_cols)),
        ]
    )


def model_family_for(algorithm):
    if algorithm in TREE_FAMILY:
        return algorithm
    if algorithm in LINEAR_FAMILY:
        return algorithm
    raise ValueError(f"Unknown algorithm: {algorithm}")
