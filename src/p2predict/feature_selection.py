from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from p2predict.preprocessing import build_preprocessor

# How many specs automatic selection keeps at most, unless the caller knows
# better (see ``engine.spec_limit``).
DEFAULT_MAX_FEATURES = 6


def find_high_variation_features(df):
    high_variation = []

    numeric_df = df.select_dtypes(include=["int64", "float64", "int32", "float32"])
    if not numeric_df.empty:
        means = numeric_df.mean()
        stds = numeric_df.std()
        # Use |mean| and guard against ~0 to keep CV well-defined.
        safe_means = means.abs().where(means.abs() > 1e-9)
        cv = (stds / safe_means).dropna()
        high_variation.extend(cv[cv > 1].index.tolist())

    categorical_df = df.select_dtypes(include=["object", "bool", "category"])
    if not categorical_df.empty:
        unique_ratio = categorical_df.apply(lambda x: x.nunique() / max(len(x), 1))
        high_variation.extend(unique_ratio[unique_ratio > 0.9].index.tolist())

    return high_variation


# A text value that reads as a calendar date: ISO (2024-03-15, optionally with
# a time), day/month/year with / . or - (15.03.2024, 3/15/24), or year/month.
# Deliberately requires a 4-digit year or a full d/m/y triple, so spec values
# like "1/4" (a thread size), "IP67" or "M8x1.25" never match.
_DATE_RE = (
    r"^\s*(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?"
    r"|\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})"
    r"|\d{4}[-/]\d{1,2}"
    r")\s*$"
)
DATE_MATCH_SHARE = 0.9


def find_date_like_features(df):
    """Text columns whose values are (almost all) calendar dates.

    A date read from a CSV arrives as text, so without this check it is
    treated as a category with one level per distinct day. That near-unique
    category fits noise: tree-based spec ranking picks it, and a linear
    model spreads weight over hundreds of one-day columns. A quote date is
    not a spec of the part either way, so auto-selection leaves it out.
    """
    found = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        values = df[col].dropna().astype(str)
        if values.nunique() < 2:
            continue  # constant columns are reported as such
        share = values.str.match(_DATE_RE).mean()
        if share >= DATE_MATCH_SHARE:
            found.append(col)
    return found


def find_no_variation_features(df):
    unique_counts = df.nunique(dropna=False)
    return unique_counts[unique_counts <= 1].index.tolist()


def find_leaky_features(data, target_column, threshold=0.97):
    """Flag features that look like an alternate form of the target (leakage).

    A numeric feature whose absolute Pearson correlation with the target
    exceeds ``threshold`` is almost certainly **target leakage** — a
    near-duplicate of the answer (e.g. the same price at a different quantity
    break, or a pre-rounded copy) rather than a genuine spec. Training on it
    inflates every metric while producing a model that is useless on real
    parts, because at prediction time you wouldn't have the leaked column
    (or you'd already know the price).

    Only numeric columns are screened — a categorical can't be a linear
    duplicate of a numeric target — and the target column itself is never
    returned.

    Returns a list of ``{"feature", "correlation", "reason"}`` dicts sorted
    by absolute correlation, descending. Empty when nothing looks leaky.
    """
    if target_column not in data.columns:
        return []

    y = pd.to_numeric(data[target_column], errors="coerce")
    leaks = []
    for col in data.columns:
        if col == target_column:
            continue
        x = pd.to_numeric(data[col], errors="coerce")
        pair = pd.concat([x, y], axis=1).dropna()
        if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
            continue
        corr = pair.iloc[:, 0].corr(pair.iloc[:, 1])
        if pd.isna(corr):
            continue
        # With few parts an honest main spec (weight) can reach the threshold by
        # luck, so the correlation has to clear it by more than its own error.
        sure = min(abs(corr), 1 - 1e-12)
        if len(pair) > 3:
            sure = np.tanh(np.arctanh(sure) - 1.645 / np.sqrt(len(pair) - 3))
        if sure >= threshold:
            leaks.append({
                "feature": col,
                "correlation": round(float(corr), 4),
                "reason": (
                    f"correlates {corr:.2f} with the target '{target_column}' — "
                    "almost certainly an alternate form of the value being "
                    "predicted (e.g. a different quantity break), not a spec. "
                    "Training on it makes the model look near-perfect but useless "
                    "on real parts."
                ),
            })

    leaks.sort(key=lambda d: abs(d["correlation"]), reverse=True)
    return leaks


def find_auto_exclusions(data, target_column):
    """Columns automatic feature selection must never pick, each with a reason.

    The single source of truth for what auto-mode leaves out, shared by the
    headless CLI, the MCP ``train`` tool and ``propose_training_plan`` so the
    same CSV yields the same specs on every path. Four kinds, in this order:

    - ``leakage``: a numeric near-duplicate of the target (see
      :func:`find_leaky_features`).
    - ``date``: a text column of calendar dates (see
      :func:`find_date_like_features`).
    - ``id_like``: a text column where almost every row is unique (part
      numbers, descriptions). A model can't learn a spec from it, and a new
      part never shares its value, so it only adds noise. Numeric
      high-variation columns are *not* excluded: a spec like weight can
      legitimately span orders of magnitude.
    - ``constant``: the same value in every row, so it carries no information.

    Explicitly requested features are the caller's decision; this only
    governs what auto-selection may pick. Returns a list of
    ``{"column", "kind", "reason"}`` dicts.
    """
    excluded = []
    leaky = find_leaky_features(data, target_column)
    leaky_names = {d["feature"] for d in leaky}
    for d in leaky:
        excluded.append({"column": d["feature"], "kind": "leakage", "reason": d["reason"]})

    date_cols = [c for c in find_date_like_features(data) if c != target_column]
    for col in date_cols:
        excluded.append({
            "column": col,
            "kind": "date",
            "reason": "Looks like a date (e.g. when the part was quoted), not a "
                      "spec of the part. As a spec, every day becomes its own "
                      "category, so the model learns noise and the real price "
                      "drivers look weaker than they are.",
        })

    for col in find_high_variation_features(data):
        if (
            col == target_column
            or col in leaky_names
            or col in date_cols
            or pd.api.types.is_numeric_dtype(data[col])
        ):
            continue
        excluded.append({
            "column": col,
            "kind": "id_like",
            "reason": "Looks like an ID / free-text column (almost every row is "
                      "unique), not a spec the model can learn from.",
        })

    for col in find_no_variation_features(data):
        if col == target_column:
            continue
        excluded.append({
            "column": col,
            "kind": "constant",
            "reason": "Same value in every row — carries no information.",
        })
    return excluded


class FeatureChoiceError(ValueError):
    """Feature selection can't proceed. ``code`` is the stable error code the
    CLI's ``--json`` output and the MCP error payload report."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass
class FeatureChoice:
    selected: list
    # Columns auto-mode left out, as returned by find_auto_exclusions.
    excluded: list = field(default_factory=list)
    # Plain-language notes on anything left out, for the caller's warnings.
    notes: list = field(default_factory=list)
    # Explicitly requested columns that look like target leakage, in the
    # find_leaky_features format. Non-empty means the caller must stop and
    # ask (or the user passed allow_leaky); `selected` is then the request.
    leaky_requested: list = field(default_factory=list)


def choose_training_features(
    data, target_column, requested=None, *, max_features=DEFAULT_MAX_FEATURES,
    allow_leaky=False, auto_exclude=True,
):
    """Decide which columns to train on. Shared by every training path.

    ``data`` holds the candidate columns plus the target (a time column, if
    any, already removed). With ``requested`` (``-tf`` on the CLI, ``features``
    over MCP) the user's list is used as given, except that single-value
    columns are left out with a note, since they cannot move the price. A
    requested leakage column is reported in ``leaky_requested`` unless
    ``allow_leaky``. Without ``requested``, the top ``max_features`` columns
    by random-forest importance are chosen after leaving out everything
    :func:`find_auto_exclusions` flags. ``auto_exclude=False`` skips that
    screen, for when the user already chose what to drop interactively.

    Raises :class:`FeatureChoiceError` when nothing usable is left or a
    requested column doesn't exist.
    """
    exclusions = find_auto_exclusions(data, target_column)

    if requested:
        requested = list(requested)
        constant = {e["column"] for e in exclusions if e["kind"] == "constant"}
        dropped = [c for c in requested if c in constant]
        notes = [
            f"Left out '{c}': same value in every row, so it carries no information."
            for c in dropped
        ]
        requested = [c for c in requested if c not in constant]
        dates = {e["column"] for e in exclusions if e["kind"] == "date"}
        notes.extend(
            f"'{c}' looks like a date. It is used as you asked, but each day "
            "becomes its own category: expect it to soak up importance without "
            "improving accuracy. Leave it out unless you know the date matters."
            for c in requested if c in dates
        )
        missing = [c for c in requested if c not in data.columns]
        if missing:
            raise FeatureChoiceError(
                "unknown_features", f"requested features not in CSV: {missing}"
            )
        if not requested:
            raise FeatureChoiceError(
                "missing_features",
                "every requested feature has the same value in every row.",
            )
        leaky = [
            d for d in find_leaky_features(data, target_column)
            if d["feature"] in requested
        ]
        return FeatureChoice(
            selected=requested,
            notes=notes,
            leaky_requested=[] if allow_leaky else leaky,
        )

    excluded = exclusions if auto_exclude else []
    drop_all = [e["column"] for e in excluded]
    candidates = data.drop(columns=drop_all)
    if candidates.shape[1] < 2:  # the target alone
        raise FeatureChoiceError(
            "no_usable_features",
            "no usable spec columns left after leaving out ID-like, "
            "single-value and target-leakage columns: "
            + "; ".join(f"{e['column']} ({e['reason']})" for e in excluded),
        )
    ranked = get_most_predictable_features(
        candidates, target_column, output_only_headers=True
    )
    cap = max(2, min(len(ranked), max_features))
    return FeatureChoice(
        selected=ranked.head(cap).tolist(),
        excluded=excluded,
        notes=[f"Left out '{e['column']}': {e['reason']}" for e in excluded],
    )


def _column_types(X):
    numerical_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns
    categorical_cols = X.select_dtypes(include=["object", "bool", "category"]).columns
    return numerical_cols, categorical_cols


def get_most_predictable_features(data, target_column, output_only_headers=False):
    X = data.drop(target_column, axis=1)
    y = data[target_column]

    numerical_cols, categorical_cols = _column_types(X)

    preprocessor = build_preprocessor(numerical_cols, categorical_cols, model_family="tree")
    model = RandomForestRegressor(random_state=0, n_jobs=-1)
    pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("model", model)]
    )
    pipeline.fit(X, y)

    # With OrdinalEncoder, each source column maps to a single transformed
    # column — no expansion, no underscore-grouping needed.
    raw_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = np.asarray(model.feature_importances_, dtype=float)

    source_cols = list(X.columns)
    by_source = {}
    for name, imp in zip(raw_names, importances):
        rest = name.split("__", 1)[1] if "__" in name else name
        match = None
        for col in source_cols:
            if rest == col or rest.startswith(f"{col}_"):
                if match is None or len(col) > len(match):
                    match = col
        source = match if match is not None else rest
        by_source[source] = by_source.get(source, 0.0) + float(imp)

    feature_importances = pd.DataFrame(
        sorted(by_source.items(), key=lambda kv: kv[1], reverse=True),
        columns=["Feature", "Importance"],
    )

    if output_only_headers:
        return feature_importances["Feature"]

    total = feature_importances["Importance"].sum()
    if total > 0:
        feature_importances["Importance"] = (
            feature_importances["Importance"] / total * 100
        ).round(2)
    feature_importances.rename(columns={"Importance": "Importance (%)"}, inplace=True)
    return feature_importances


# Kept as a thin alias for backwards compatibility with any external callers.
def get_most_predictable_features_RFE(data, target_column, n_features_to_select=10):
    return get_most_predictable_features(data, target_column, output_only_headers=True).head(
        n_features_to_select
    ).tolist()
