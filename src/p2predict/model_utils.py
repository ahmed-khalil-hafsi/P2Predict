from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

from p2predict.blend import BlendRegressor
from p2predict.domain import is_missing
from p2predict.explain import Explanation
from p2predict.input_checks import REAL_TEXT_VALUES
from p2predict.whatif import WhatIfResult, interaction_is_material


def inner_pipeline(model):
    """Unwrap a TransformedTargetRegressor to get the inner Pipeline."""
    return model.regressor_ if isinstance(model, TransformedTargetRegressor) else model


def extract_feature_info(pipeline):
    """Return (feature_types, all_categories) from a fitted preprocessor.

    Works with OneHotEncoder, OrdinalEncoder, and TargetEncoder pipelines.
    """
    if isinstance(pipeline, BlendRegressor):
        # Its models all saw the same columns and categories.
        pipeline = pipeline.members_[0][1]
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_types: dict[str, str] = {}
    all_categories: dict[str, list] = {}

    for name, transformer, columns in preprocessor.transformers_:
        if name == "num":
            feature_types.update({col: "Numerical" for col in columns})
        elif name == "cat":
            feature_types.update({col: "Categorical" for col in columns})

            encoder = transformer
            if isinstance(transformer, Pipeline):
                if "onehot" in transformer.named_steps:
                    encoder = transformer.named_steps["onehot"]
                elif "target" in transformer.named_steps:
                    encoder = transformer.named_steps["target"]

            if isinstance(encoder, (OneHotEncoder, OrdinalEncoder, TargetEncoder)) and hasattr(
                encoder, "categories_"
            ):
                all_categories = {
                    col: cat.tolist()
                    for col, cat in zip(columns, encoder.categories_)
                }

    return feature_types, all_categories


def coerce_features(features_df, feature_types, categories=None, strict=False):
    """Put raw input values into the form the model was trained on.

    Numeric specs become numbers. With ``categories`` (the second result of
    :func:`extract_feature_info`), each category is matched to the trained one
    it stands for: JSON ``true`` to a "True" read from a CSV, ``8`` to "8.0",
    "texas instruments" to "Texas Instruments". Left as they are, those count
    as never seen and are silently priced as the average.

    ``strict`` raises ``ValueError`` on a number that can't be read, such as
    "20 pins". Otherwise it becomes a gap, which suits a file of many parts.
    """
    for col, kind in feature_types.items():
        if col not in features_df.columns:
            continue
        if kind == "Numerical":
            numbers = pd.to_numeric(features_df[col], errors="coerce")
            if strict:
                unread = numbers.isna() & ~features_df[col].map(is_missing)
                if unread.any():
                    raise ValueError(
                        f"Couldn't read '{features_df.loc[unread, col].iloc[0]}' as a "
                        f"number for '{col}'. Give the number alone, without units."
                    )
            features_df[col] = numbers
        elif categories and categories.get(col):
            known = _category_lookup(categories[col])
            features_df[col] = pd.Series(
                [_match_category(v, known) for v in features_df[col]],
                index=features_df.index, dtype=object,
            )
    return features_df


def _category_key(value) -> str:
    """Spelling-insensitive form of a category: case, spacing, 8 vs 8.0."""
    text = " ".join(str(value).split()).casefold()
    try:
        number = float(text)
    except ValueError:
        return text
    return repr(number) if np.isfinite(number) else text


def _category_lookup(known) -> tuple[set, dict]:
    by_key: dict[str, list] = {}
    for category in known:
        by_key.setdefault(_category_key(category), []).append(category)
    # Two trained categories that differ only in spelling stay apart.
    lookup = {key: group[0] for key, group in by_key.items() if len(group) == 1}
    # Models trained before "NA" and "None" were kept as text learned those
    # parts as "missing". Keep pricing them the way the model knows them.
    if any(is_missing(c) for c in known):
        for text in REAL_TEXT_VALUES:
            lookup.setdefault(_category_key(text), np.nan)
    return {(type(c), c) for c in known}, lookup


def _match_category(value, known: tuple[set, dict]):
    exact, by_key = known
    if is_missing(value):
        return np.nan
    try:
        if (type(value), value) in exact:
            return value
    except TypeError:  # an unhashable value, such as a list
        value = str(value)
    return by_key.get(_category_key(value), value)


def interval_to_dicts(intervals) -> list[dict]:
    """Serialize a list of IntervalResult to JSON-ready dicts.

    Each dict carries the raw bounds AND a per-part trust read the agent can
    quote: ``reliability`` ('trust' | 'caution' | 'quote') and a plain
    ``say_to_user`` sentence derived from how wide the band is relative to the
    prediction. Lead with ``say_to_user``; don't make the user infer trust from
    the bare low/high numbers.
    """
    from p2predict.quality import interval_reliability, interval_say_to_user

    out = []
    for ir in intervals:
        low, pred, high = float(ir.low), float(ir.prediction), float(ir.high)
        out.append({
            "low": low,
            "prediction": pred,
            "high": high,
            "band": ir.band,
            "reliability": interval_reliability(low, pred, high),
            "say_to_user": interval_say_to_user(low, pred, high),
        })
    return out


def explanation_to_dict(explanation: Explanation) -> dict:
    """Serialize an Explanation to a JSON-ready dict.

    The dict carries TWO views of the same attribution:

      - A business view the agent can quote to a category manager verbatim:
        ``starting_point`` (the baseline price every part starts from) and
        ``price_drivers`` (each spec/supplier's effect in dollars AND percent,
        biggest mover first). This is the view to lead with.
      - The technical view (``baseline``, ``contributions``,
        ``multiplicative_factors``, ``dollar_attribution``, ``residual``) for
        callers that need the raw SHAP numbers. Do NOT surface these key names
        to a procurement user.
    """
    out = {
        "baseline": float(explanation.baseline),
        "prediction": float(explanation.prediction),
        "log_target": bool(explanation.log_target),
        "contributions": [
            {"feature": k, "value": float(v)}
            for k, v in sorted(
                explanation.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True
            )
        ],
        "residual": float(explanation.residual),
    }
    if explanation.log_target and explanation.multiplicative_factors is not None:
        out["multiplicative_factors"] = [
            {"feature": k, "factor": float(v)}
            for k, v in sorted(
                explanation.multiplicative_factors.items(),
                key=lambda kv: abs(np.log(kv[1])) if kv[1] > 0 else 0.0,
                reverse=True,
            )
        ]
        out["dollar_attribution"] = (
            [
                {"feature": k, "value": float(v)}
                for k, v in sorted(
                    explanation.dollar_attribution.items(),
                    key=lambda kv: abs(kv[1]),
                    reverse=True,
                )
            ]
            if explanation.dollar_attribution is not None
            else None
        )
    else:
        out["multiplicative_factors"] = None
        out["dollar_attribution"] = None

    out["starting_point"] = _business_starting_point(explanation)
    out["price_drivers"] = _business_price_drivers(explanation)
    return out


def _business_starting_point(explanation: Explanation) -> float:
    """The baseline price every part 'starts from' before its specs apply, in
    dollars (price space for log-target models)."""
    if explanation.log_target and explanation.baseline_price is not None:
        return float(explanation.baseline_price)
    return float(explanation.baseline)


def _business_price_drivers(explanation: Explanation) -> list[dict]:
    """A single plain-language attribution list the agent can quote directly.

    Each entry is one spec/supplier and its effect on the price, expressed in
    BOTH dollars and percent, biggest absolute mover first:
        {"driver": "Supplier ADI", "effect_dollars": 0.72, "effect_pct": 18.0}
    Works for additive and log-target models alike, so the caller never has to
    branch on the model's internal scale.
    """
    drivers: list[dict] = []
    if explanation.log_target and explanation.multiplicative_factors is not None:
        dollars = explanation.dollar_attribution or {}
        for feature, factor in explanation.multiplicative_factors.items():
            drivers.append({
                "driver": feature,
                "effect_dollars": (
                    round(float(dollars[feature]), 4) if feature in dollars else None
                ),
                "effect_pct": round((float(factor) - 1.0) * 100.0, 1),
            })
    else:
        # Additive model: contributions are already dollars; percent is the
        # share of the baseline each driver moves the price by.
        base = float(explanation.baseline) or 1.0
        for feature, value in explanation.contributions.items():
            drivers.append({
                "driver": feature,
                "effect_dollars": round(float(value), 4),
                "effect_pct": round(float(value) / base * 100.0, 1),
            })
    drivers.sort(key=lambda d: abs(d["effect_dollars"] or 0.0), reverse=True)
    return drivers


def _plain(value):
    """A feature value as a JSON-native Python value.

    The from/to values come straight out of a DataFrame, so they are NumPy
    scalars; ``json`` cannot encode ``numpy.bool_`` (a what-if on a true/false
    spec crashed with "Object of type bool is not JSON serializable").
    ``.item()`` turns any NumPy scalar into its Python equivalent.
    """
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def whatif_to_dict(result: WhatIfResult) -> dict:
    """Serialize a WhatIfResult to a JSON-ready dict.

    ``summary`` is the plain-language headline the agent can quote to a category
    manager ("Switching to Microchip saves $0.41 per part, -12%"); the
    remaining keys are the technical detail behind it. Lead with ``summary``.
    """
    delta = float(result.delta)
    direction = "no change"
    if delta > 0:
        direction = "adds"
    elif delta < 0:
        direction = "saves"
    summary = {
        "direction": direction,  # "adds" | "saves" | "no change"
        "effect_dollars": round(abs(delta), 4),
        "effect_pct": round(abs(float(result.delta_pct)), 1),
        "new_price": round(float(result.counterfactual_prediction), 4),
        "old_price": round(float(result.base_prediction), 4),
    }
    # Direction-trust verdict, alongside the numbers a category manager acts
    # on. Present only when compute_whatif was given feature importances.
    if result.reliability is not None:
        summary["reliability"] = result.reliability
        summary["say_to_user"] = result.reliability_say_to_user
    return {
        "summary": summary,
        "changes": {
            col: {"from": _plain(base_val), "to": _plain(cf_val)}
            for col, (base_val, cf_val) in result.changes.items()
        },
        "base_prediction": float(result.base_prediction),
        "counterfactual_prediction": float(result.counterfactual_prediction),
        "delta": float(result.delta),
        "delta_pct": float(result.delta_pct),
        "log_target": bool(result.log_target),
        "multiplicative_factor": (
            float(result.multiplicative_factor)
            if result.multiplicative_factor is not None
            else None
        ),
        "changed_contributions": [
            {"feature": k, "value": float(v)}
            for k, v in sorted(
                result.changed_contributions.items(), key=lambda kv: abs(kv[1]), reverse=True
            )
        ],
        "interaction_contribution": float(result.interaction_contribution),
        "interaction_is_material": bool(interaction_is_material(result)),
        "reliability_reason": result.reliability_reason,
        "base_interval": (
            {"low": float(result.base_interval.low), "high": float(result.base_interval.high)}
            if result.base_interval is not None
            else None
        ),
        "cf_interval": (
            {"low": float(result.cf_interval.low), "high": float(result.cf_interval.high)}
            if result.cf_interval is not None
            else None
        ),
    }
