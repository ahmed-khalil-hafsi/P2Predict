"""P2Predict MCP server — typed tools for AI agents.

Start with:  p2predict-mcp --models-dir /path/to/models
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from p2predict.mcp.registry import ModelRegistry, safe_filename_part

# NOTE: the "INTERPRETING OUTPUT" rules below are a condensed, self-contained
# mirror of "The interpretation rules" in .claude/skills/p2predict/SKILL.md.
# The SKILL.md version is the canonical, fuller teaching (it also covers the
# CLI/Python surface and feature engineering); this copy exists because
# non-Claude clients never see the skill and the server must stand alone.
# If you change a rule here, update SKILL.md too (and vice versa).
mcp = FastMCP(
    "P2Predict",
    instructions=(
        "P2Predict is a parametric price/cost benchmarking toolkit for "
        "procurement. The person you are helping is almost always a "
        "category manager or buyer, NOT a data scientist — they do not know "
        "what a 'feature', 'target', 'leakage', or 'log-target' is. Your job "
        "is to do that thinking for them and explain results in plain "
        "procurement language ('this supplier adds $0.72', not 'feature "
        "importance 0.4').\n"
        "\n"
        "SPEAK BUSINESS, NOT STATISTICS. Never say these words to the user — "
        "translate every one:\n"
        "  • 'SHAP' / 'attribution' / 'contribution' -> 'what's driving the "
        "price' (the JSON gives you `price_drivers` and `starting_point` "
        "already in dollars and percent — quote those).\n"
        "  • 'log-target' -> 'I'm modelling on a percentage scale so the likely-"
        "range never goes negative on cheap parts'.\n"
        "  • 'R²' / 'p-value' / 'residual bias' / 'feature importance' -> use the "
        "computed verdicts instead: every quality block carries a `headline` and "
        "per-band / per-feature `say_to_user` sentence written in plain words. "
        "Quote those; do not read raw metrics aloud.\n"
        "  • 'feature' / 'target' -> 'spec' / 'the price'.\n"
        "The raw statistical keys stay in the JSON for your reasoning — just "
        "don't surface their names to a category manager.\n"
        "\n"
        "DISCOVER & ANALYSE: use list_models to find trained models, then "
        "predict, explain, predict_interval, or what_if on parts. Use "
        "get_model_quality to judge whether a model is trustworthy before "
        "quoting its numbers. Lead with its computed `verdict`: 'trustworthy' "
        "(benchmark against it), 'usable' (unbiased but modest — relative "
        "comparisons and benchmarks only, not a single-part appraisal), "
        "'unreliable' (reads materially high or low — relative comparisons "
        "only, never an absolute target), or 'insufficient_data'/'unknown' "
        "(too little data to judge — treat metrics as indicative). It also "
        "returns per-price-band reliability and per-feature signal strength "
        "as computed flags.\n"
        "\n"
        "'unknown' is a MEASURED bound, not a shrug: `bias_resolution_pct` is "
        "the smallest systematic error that holdout could have detected, so "
        "the honest line to the user is 'we can rule out an error bigger than "
        "about X%, but not prove it runs even'. Never upgrade 'unknown' to "
        "'trustworthy' because the accuracy looks good — a small holdout "
        "cannot tell an even-handed model from one reading 10% high.\n"
        "\n"
        "BUILD A MODEL: do NOT call `train` directly on a user's CSV first. "
        "Call `propose_training_plan` first, relay its plain_summary and "
        "questions_for_the_user to the user, and only call `train` after they "
        "confirm. If you do call `train` directly, it applies the same safe "
        "defaults as the plan (it screens out target-leakage, ID-like and "
        "single-value columns and recommends a log-target for price/cost "
        "targets) and reports them in `warnings` — surface those warnings to "
        "the user.\n"
        "\n"
        "INTERPRETING OUTPUT (this is where the value is — apply every time):\n"
        "1. log-target: prices/costs are multiplicative; a log-target keeps "
        "intervals positive and makes SHAP read as percentages. Recommend it "
        "for any price/cost target — don't trust 'auto' to catch it.\n"
        "2. SHAP has an axiom check (baseline +/x contributions = prediction); "
        "if it fails the explanation is unsound. Sign-check contributions: a "
        "counterintuitive sign on a LOW-importance feature means that feature "
        "is under-sampled, not that the world is upside-down — lean on the "
        "high-importance, correctly-signed drivers.\n"
        "3. The interval width is the per-part trust signal. A wide band — or "
        "a lower bound at/below $0 on an additive model — means 'I'm unsure "
        "here; get a quote, don't benchmark.' Always show the interval, not "
        "just the point estimate, when the user will act on the number.\n"
        "3b. CHECK `in_domain` BEFORE QUOTING ANY NUMBER. It answers the "
        "question that comes first — was this part answerable at all? A "
        "'out_of_domain' part sits outside the data the model was built on, so "
        "BOTH the estimate and its likely-range are unreliable, however tight "
        "the band looks; relay `in_domain.say_to_user` and tell the user to get "
        "a quote. The commonest case is a supplier or material never in the "
        "data: the model prices it as the catalog average, NOT as that "
        "supplier — never present that number as the supplier's price. "
        "'unknown' means the model doesn't record its range, so the check "
        "couldn't run — that is not an all-clear. On batch calls read "
        "`out_of_domain_rows`: one bad line in a 200-line BOM is invisible "
        "otherwise.\n"
        "4. Judge a model by how far it runs high or low, not R2 alone: a "
        "modest-R2 but even-handed model is more trustworthy for procurement "
        "than a higher-R2 biased one. What counts is the SIZE of the offset "
        "(`typical_bias_pct`, flagged past +/-5%), not whether it is "
        "statistically detectable — a big enough holdout makes any offset "
        "detectable, including commercially irrelevant ones.\n"
        "5. Before quoting a finding to a stakeholder, check its feature's "
        "importance — a finding resting on a 1-2% feature is a hypothesis, not "
        "a number to negotiate against.\n"
        "\n"
        "Never present a single high-value part's point estimate as a final "
        "appraisal — use the model to set the target and find the lever, then "
        "get a real quote for the decision."
    ),
)

def _compute_server_build() -> dict:
    """Identity of the build THIS process loaded — captured once at import time.

    MCP servers are long-lived: a process started before a code change keeps
    serving the old code until it is restarted. We capture the version + git
    short-SHA at import (NOT at call time) on purpose — a stale process then
    honestly reports the build it actually loaded, instead of reading the repo's
    current HEAD off disk and falsely claiming to be up to date. That lets a
    caller tell, at a glance, whether the server needs a restart after a change
    was shipped.
    """
    import importlib.metadata
    import subprocess
    from pathlib import Path as _Path

    try:
        version = importlib.metadata.version("p2predict")
    except Exception:
        version = "unknown"

    pkg_dir = _Path(__file__).resolve().parent  # .../p2predict/mcp
    try:
        proc = subprocess.run(
            ["git", "-C", str(pkg_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2,
        )
        git_sha = proc.stdout.strip() or None
    except Exception:
        git_sha = None

    return {
        "version": version,
        "git_sha": git_sha,                 # None for a non-git (e.g. PyPI) install
        "source": str(pkg_dir.parent),      # where the running code is loaded from
    }


# Captured at import = at process spawn. Do not recompute per call.
_SERVER_BUILD = _compute_server_build()

_registry: ModelRegistry | None = None


def _get_registry() -> ModelRegistry:
    if _registry is None:
        raise RuntimeError("ModelRegistry not initialized — server not started correctly.")
    return _registry


def _error(code: str, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message}})


def _ok(data: dict) -> str:
    from p2predict.json_output import to_json

    return to_json(data)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def list_models(include_internal: bool = False) -> str:
    """List all trained P2Predict models in the configured models directory.

    Call this first to discover which models are available. Each model carries
    a plain `say_to_user` line, its target, and its specs. Lead with
    `say_to_user`; do NOT read out raw fields like algorithm or R² (and never
    the words 'SHAP', 'log-target', 'R²') to a category manager. Pass
    include_internal=true only when you need the algorithm name / R² / log-target
    flag for your own reasoning.

    The response also carries a `server` block (version + git short-SHA + source
    path) identifying the build this server process loaded — useful to confirm a
    code change actually took effect (MCP servers are long-lived; a stale process
    serves old code until restarted).
    """
    registry = _get_registry()
    infos = await asyncio.to_thread(registry.scan)
    return _ok({
        "server": _SERVER_BUILD,
        "models_dir": str(registry.models_dir),
        "models": [info.to_dict(include_internal=include_internal) for info in infos],
    })


@mcp.tool()
async def get_model_info(model_id: str, include_internal: bool = False) -> str:
    """Get detailed information about a specific model.

    Returns a plain `say_to_user` line, the target, and the model's specs with
    their types (Numerical/Categorical) and allowed categories — everything you
    need to build a predict/explain call. Use it to understand what inputs a
    model expects. Lead with `say_to_user`; do NOT surface algorithm / R² /
    log-target (or the words 'SHAP', 'log-target', 'R²') to the user. Pass
    include_internal=true for those raw fields when you need them to reason.
    """
    registry = _get_registry()
    try:
        info = await asyncio.to_thread(registry.get_info, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))
    return _ok(info.to_dict(include_internal=include_internal))


@mcp.tool()
async def predict(model_id: str, features: dict) -> str:
    """Predict the target value (e.g. price) for a single part.

    Pass the model_id from list_models and a dictionary of feature values
    matching the model's expected features. Example:
    {"Weight": 15, "Region": "EU", "Supplier": "A"}

    Returns an `in_domain` block alongside the prediction — read it before you
    quote the number. 'out_of_domain' means the part sits outside the data the
    model was built on (an unseen supplier, a spec far past anything observed),
    so the estimate isn't reliable no matter how confident it looks; quote
    `in_domain.say_to_user` and point the user at a real quote.
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    from p2predict.mcp.conversions import features_to_dataframe
    from p2predict.model_utils import extract_feature_info, inner_pipeline

    pipeline = inner_pipeline(loaded["model"])
    feature_types, categories = extract_feature_info(pipeline)
    try:
        df = features_to_dataframe(features, loaded["features"], feature_types, categories)
    except ValueError as e:
        return _error("missing_feature", str(e))

    preds = await asyncio.to_thread(loaded["model"].predict, df)
    from p2predict.domain import check_part, training_domain

    return _ok({
        "model_id": model_id,
        "target": loaded.get("target_feature"),
        "prediction": float(preds[0]),
        "input": features,
        "in_domain": check_part(df.iloc[0].to_dict(), training_domain(loaded)),
    })


@mcp.tool()
async def predict_batch(
    model_id: str,
    rows: list[dict],
    with_explanation: bool = False,
    coverage: int | None = None,
) -> str:
    """Predict the target value for multiple parts at once.

    More efficient than calling predict repeatedly. Pass a list of
    feature dictionaries, one per part. Returns one prediction per row.

    Optionally enriches every row with the same views the single-part tools
    give, so you don't have to fan out to explain / predict_interval:
      - coverage (1-99): adds a likely-price range per row (conformal interval)
        when the model carries calibration data; read `interval.reliability`
        and `interval.say_to_user` per row exactly as predict_interval does.
        Left None (default) for plain point predictions.
      - with_explanation: adds the per-row price drivers (same `explanation`
        shape as explain). Surface the high-importance, correctly-signed
        drivers in dollars/percent; never say 'SHAP' to a category manager.
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    if coverage is not None and not (1 <= coverage <= 99):
        return _error("bad_coverage", "coverage must be between 1 and 99")

    from p2predict.mcp.conversions import rows_to_dataframe
    from p2predict.model_utils import (
        explanation_to_dict,
        extract_feature_info,
        inner_pipeline,
        interval_to_dicts,
    )

    pipeline = inner_pipeline(loaded["model"])
    feature_types, categories = extract_feature_info(pipeline)
    try:
        df = rows_to_dataframe(rows, loaded["features"], feature_types, categories)
    except ValueError as e:
        return _error("missing_feature", str(e))

    preds = await asyncio.to_thread(loaded["model"].predict, df)
    from p2predict.domain import check_part, training_domain

    domain = training_domain(loaded)
    rows_out = [
        {"input": row, "prediction": float(p),
         "in_domain": check_part(seen, domain)}
        for row, seen, p in zip(rows, df.to_dict("records"), preds)
    ]

    result: dict[str, Any] = {
        "model_id": model_id,
        "target": loaded.get("target_feature"),
        "predictions": rows_out,
    }
    # A BOM is where this matters most: one unseen supplier in 200 lines is
    # invisible unless it is counted for the caller.
    flagged = sum(r["in_domain"]["status"] == "out_of_domain" for r in rows_out)
    if flagged:
        result["out_of_domain_rows"] = flagged
        result["out_of_domain_note"] = (
            f"{flagged} of {len(rows_out)} part(s) fall outside what the model "
            "has seen — read their `in_domain.say_to_user` before quoting those "
            "numbers."
        )

    if coverage is not None:
        calibration = loaded.get("calibration")
        if not calibration or not calibration.get("residuals"):
            return _error(
                "no_calibration",
                "This model has no calibration data, so no likely-range can be "
                "produced. Retrain with P2Predict v0.5+, or call predict_batch "
                "without coverage for point predictions.",
            )
        from p2predict import predict_interval as pi_fn

        intervals = await asyncio.to_thread(
            pi_fn, loaded["model"], df, calibration, coverage=coverage / 100.0
        )
        from p2predict.domain import cap_reliability

        for row_out, iv in zip(rows_out, interval_to_dicts(intervals)):
            status = row_out["in_domain"]["status"]
            capped = cap_reliability(iv["reliability"], status)
            if capped != iv["reliability"]:
                iv["reliability"] = capped
                iv["say_to_user"] = row_out["in_domain"]["say_to_user"]
                iv["capped_by"] = "in_domain"
            row_out["interval"] = iv
        result["coverage_pct"] = coverage

    if with_explanation:
        from p2predict import explain_batch

        background = loaded.get("background_sample")
        try:
            explanations = await asyncio.to_thread(
                explain_batch, loaded["model"], df, background_X=background
            )
        except ValueError as e:
            return _error("explain_error", str(e))
        for row_out, expl in zip(rows_out, explanations):
            row_out["explanation"] = explanation_to_dict(expl)

    return _ok(result)


@mcp.tool()
async def explain(model_id: str, features: dict, top_n: int = 3) -> str:
    """Explain what is driving a part's predicted price, spec by spec.

    Returns a business-ready view to quote directly — `starting_point` (the
    baseline price every part starts from) and `price_drivers` (each spec /
    supplier's effect in BOTH dollars and percent, biggest mover first) — plus
    the underlying technical attribution for your own reasoning. top_n controls
    how many top drivers are highlighted (default 3).

    Reading it for the user: the explanation carries an axiom check
    (baseline +/x contributions = prediction); if it fails the explanation is
    unsound. SIGN-CHECK the drivers against intuition — a counterintuitive
    sign (e.g. "more cells -> cheaper") on a LOW-importance driver means that
    spec is under-sampled, not that the world is upside-down. Quote the
    high-importance, correctly-signed drivers; flag the rest as noise. State
    effects in the user's terms ("this supplier adds $0.72" / "+18%") — never
    say "SHAP", "contribution", or "baseline" to a category manager.
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    from p2predict import explain as explain_fn, top_drivers
    from p2predict.mcp.conversions import features_to_dataframe
    from p2predict.model_utils import (
        explanation_to_dict,
        extract_feature_info,
        inner_pipeline,
    )

    pipeline = inner_pipeline(loaded["model"])
    feature_types, categories = extract_feature_info(pipeline)
    try:
        df = features_to_dataframe(features, loaded["features"], feature_types, categories)
    except ValueError as e:
        return _error("missing_feature", str(e))

    background = loaded.get("background_sample")
    try:
        expl = await asyncio.to_thread(
            explain_fn, loaded["model"], df, background_X=background
        )
    except ValueError as e:
        return _error("explain_error", str(e))

    drivers = top_drivers(expl, n=top_n)
    # For log-target models expl.prediction is the inner model's output in LOG
    # space (it satisfies baseline + sum(contributions) = prediction there).
    # The user-facing prediction must be in price space and match predict() /
    # predict_batch(), so surface predicted_price for log-target models.
    user_prediction = (
        expl.predicted_price
        if expl.log_target and expl.predicted_price is not None
        else expl.prediction
    )
    return _ok({
        "model_id": model_id,
        "target": loaded.get("target_feature"),
        "prediction": float(user_prediction),
        "explanation": explanation_to_dict(expl),
        "top_drivers": [{"feature": f, "value": float(v)} for f, v in drivers],
    })


@mcp.tool()
async def predict_interval(
    model_id: str, features: dict, coverage: int = 90
) -> str:
    """Predict with a likely range (conformal prediction interval).

    For a 90% interval, about 9 in 10 similar parts fall within the range.
    coverage is an integer 1-99 (default 90). Requires a model trained with
    P2Predict v0.5+ (which stores calibration data).

    Reading it for the user: the band WIDTH is the per-part trust signal, and
    the payload computes it for you — `interval.reliability`
    ('trust' | 'caution' | 'quote') and a plain `interval.say_to_user` sentence
    you can quote directly. A tight band = predict with confidence; a very wide
    band — or a lower bound at/below $0 on an additive (non-log) model — means
    "get a quote, don't benchmark." Always surface the range, not just the point
    estimate, when the user will act on the number.
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    calibration = loaded.get("calibration")
    if not calibration or not calibration.get("residuals"):
        return _error(
            "no_calibration",
            "This model has no calibration data. Retrain with P2Predict v0.5+ "
            "to enable prediction intervals.",
        )

    from p2predict import predict_interval as pi_fn
    from p2predict.mcp.conversions import features_to_dataframe
    from p2predict.model_utils import (
        extract_feature_info,
        inner_pipeline,
        interval_to_dicts,
    )

    pipeline = inner_pipeline(loaded["model"])
    feature_types, categories = extract_feature_info(pipeline)
    try:
        df = features_to_dataframe(features, loaded["features"], feature_types, categories)
    except ValueError as e:
        return _error("missing_feature", str(e))

    if not (1 <= coverage <= 99):
        return _error("bad_coverage", "coverage must be between 1 and 99")

    try:
        intervals = await asyncio.to_thread(
            pi_fn, loaded["model"], df, calibration, coverage=coverage / 100.0
        )
    except ValueError as e:
        return _error("interval_error", str(e))

    ir = intervals[0]
    from p2predict.domain import cap_reliability, check_part, training_domain

    in_domain = check_part(df.iloc[0].to_dict(), training_domain(loaded))
    interval = interval_to_dicts(intervals)[0]
    # The interval verdict grades the model's price segment, not the part --
    # under a log-target the prediction cancels out of the width ratio, so an
    # extrapolated part can price into a better-sampled band and come back
    # NARROWER than a legitimate one. The domain check is what catches that.
    capped = cap_reliability(interval["reliability"], in_domain["status"])
    if capped != interval["reliability"]:
        interval["reliability"] = capped
        interval["say_to_user"] = in_domain["say_to_user"]
        interval["capped_by"] = "in_domain"
    return _ok({
        "model_id": model_id,
        "target": loaded.get("target_feature"),
        "prediction": float(ir.prediction),
        "interval": interval,
        "coverage_pct": coverage,
        "in_domain": in_domain,
    })


@mcp.tool()
async def what_if(
    model_id: str,
    features: dict,
    changes: dict,
    coverage: int | None = 90,
) -> str:
    """Compare a base scenario with a counterfactual where features change.

    Returns a plain `summary` to quote directly (does the change add or save,
    how many dollars, what percent, old vs. new price), plus both predictions,
    the delta, and per-driver attribution of each change for your reasoning.
    Answers "what if we switch from supplier A to B?" Set coverage to null to
    skip intervals.

    `summary.reliability` grades how far to trust the DIRECTION of the move —
    'trust' | 'caution' | 'quote' — with a plain `summary.say_to_user` line to
    quote. It fires when the changed spec is thinly sampled, or when the swing
    is driven by knock-on effects rather than the change itself (a `quote` here
    means the number is unstable — relay the caution, don't present the
    direction as fact). It flags instability, not a wrong domain sign, so still
    sign-check a 'trust' result against intuition.
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    from p2predict import what_if as whatif_fn
    from p2predict.mcp.conversions import features_to_dataframe
    from p2predict.model_utils import (
        extract_feature_info,
        inner_pipeline,
        whatif_to_dict,
    )

    pipeline = inner_pipeline(loaded["model"])
    feature_types, categories = extract_feature_info(pipeline)
    try:
        df = features_to_dataframe(features, loaded["features"], feature_types, categories)
    except ValueError as e:
        return _error("missing_feature", str(e))

    for key in changes:
        if key not in feature_types:
            return _error(
                "bad_whatif",
                f"Cannot change '{key}': not a training feature. "
                f"Valid features: {list(feature_types.keys())}",
            )

    # Read the new values the same way as the base part's.
    try:
        changed = features_to_dataframe(
            {**features, **changes}, loaded["features"], feature_types, categories
        )
    except ValueError as e:
        return _error("bad_whatif", str(e))
    changes = {key: changed.iloc[0][key] for key in changes}

    calibration = loaded.get("calibration") if coverage else None
    background = loaded.get("background_sample")
    cov = (coverage / 100.0) if coverage else 0.90

    # Feature importances drive the direction-reliability verdict on the
    # result. Best-effort: if they can't be extracted, the verdict is simply
    # omitted rather than failing the what-if.
    from p2predict.training import extract_feature_importances

    importances = None
    if background is not None:
        try:
            importances = extract_feature_importances(loaded["model"], background)
        except Exception:
            importances = None

    try:
        result = await asyncio.to_thread(
            whatif_fn,
            loaded["model"],
            df,
            changes,
            feature_types,
            background_X=background,
            calibration=calibration,
            coverage=cov,
            feature_importances=importances,
        )
    except ValueError as e:
        return _error("whatif_error", str(e))

    from p2predict.domain import cap_reliability, check_part, training_domain

    whatif = whatif_to_dict(result)
    # A move is only as good as its weaker end: a supplier the model has never
    # seen is priced as the average one, which says nothing about that supplier.
    domain = training_domain(loaded)
    before = check_part(df.iloc[0].to_dict(), domain)
    after = check_part(changed.iloc[0].to_dict(), domain)
    in_domain = before if before["status"] == "out_of_domain" else after
    if in_domain["status"] == "in_domain":
        in_domain = before
    summary = whatif["summary"]
    capped = cap_reliability(
        summary.get("reliability", "quote"), in_domain["status"]
    )
    if capped != summary.get("reliability") or in_domain["status"] == "out_of_domain":
        summary["reliability"] = capped
        summary["say_to_user"] = in_domain["say_to_user"]
        summary["capped_by"] = "in_domain"
    return _ok({
        "model_id": model_id,
        "target": loaded.get("target_feature"),
        "whatif": whatif,
        "in_domain": in_domain,
    })


@mcp.tool()
async def predict_from_csv(
    model_id: str,
    csv_path: str,
    with_explanation: bool = False,
    coverage: int | None = None,
) -> str:
    """Batch-predict from a CSV file on the local filesystem.

    The file-based sibling of predict_batch — use it when the user drops a
    spreadsheet of parts. Reads csv_path, predicts every row, and returns one
    prediction per row (point estimates by default).

    The same opt-in enrichments as predict_batch apply per row:
      - coverage (1-99): adds a likely-price range per row (conformal interval)
        with its `interval.reliability` / `interval.say_to_user` read. Requires
        a model with calibration data; an explicit coverage on an uncalibrated
        model returns a no_calibration error. Left None (default) for plain
        point predictions.
      - with_explanation: adds the per-row price drivers (same `explanation`
        shape as explain). State drivers in dollars/percent; never say 'SHAP'
        to a category manager.
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    from p2predict.input_checks import read_parts_csv
    from p2predict.model_utils import (
        coerce_features,
        explanation_to_dict,
        extract_feature_info,
        inner_pipeline,
        interval_to_dicts,
    )

    pipeline = inner_pipeline(loaded["model"])
    feature_types, categories = extract_feature_info(pipeline)

    path = Path(csv_path)
    if not path.exists():
        return _error("file_not_found", f"CSV not found: {csv_path}")

    try:
        df = read_parts_csv(csv_path, text_columns=categories)
    except Exception as e:
        return _error("csv_read_error", str(e))

    model_features = loaded["features"]
    missing = [f for f in model_features if f not in df.columns]
    if missing:
        return _error(
            "missing_feature",
            f"CSV is missing columns: {missing}. Expected: {model_features}",
        )

    X = coerce_features(df[model_features].copy(), feature_types, categories)

    preds = await asyncio.to_thread(loaded["model"].predict, X)

    from p2predict.domain import check_part, training_domain

    domain = training_domain(loaded)
    # Judge each part on what the model was given, after spelling fixes.
    as_seen = X.to_dict("records")
    rows_out: list[dict] = []
    for i in range(len(X)):
        row_input = {f: df[f].iloc[i] for f in model_features}
        row_data: dict[str, Any] = {
            "input": row_input,
            "prediction": float(preds[i]),
            "in_domain": check_part(as_seen[i], domain),
        }
        rows_out.append(row_data)

    result: dict[str, Any] = {
        "model_id": model_id,
        "target": loaded.get("target_feature"),
        "csv_path": csv_path,
        "n_rows": len(X),
        "predictions": rows_out,
    }
    flagged = sum(r["in_domain"]["status"] == "out_of_domain" for r in rows_out)
    if flagged:
        result["out_of_domain_rows"] = flagged
        result["out_of_domain_note"] = (
            f"{flagged} of {len(rows_out)} part(s) fall outside what the model "
            "has seen — read their `in_domain.say_to_user` before quoting those "
            "numbers."
        )

    if coverage is not None:
        if not (1 <= coverage <= 99):
            return _error("bad_coverage", "coverage must be between 1 and 99")
        calibration = loaded.get("calibration")
        if not calibration or not calibration.get("residuals"):
            return _error(
                "no_calibration",
                "This model has no calibration data, so no likely-range can be "
                "produced. Retrain with P2Predict v0.5+, or call "
                "predict_from_csv without coverage for point predictions.",
            )
        from p2predict import predict_interval as pi_fn

        intervals = await asyncio.to_thread(
            pi_fn, loaded["model"], X, calibration, coverage=coverage / 100.0
        )
        from p2predict.domain import cap_reliability

        for i, iv in enumerate(interval_to_dicts(intervals)):
            status = rows_out[i]["in_domain"]["status"]
            capped = cap_reliability(iv["reliability"], status)
            if capped != iv["reliability"]:
                iv["reliability"] = capped
                iv["say_to_user"] = rows_out[i]["in_domain"]["say_to_user"]
                iv["capped_by"] = "in_domain"
            rows_out[i]["interval"] = iv
        result["coverage_pct"] = coverage

    if with_explanation:
        from p2predict import explain_batch

        background = loaded.get("background_sample")
        try:
            explanations = await asyncio.to_thread(
                explain_batch, loaded["model"], X, background_X=background
            )
        except ValueError as e:
            return _error("explain_error", str(e))
        for i, expl in enumerate(explanations):
            rows_out[i]["explanation"] = explanation_to_dict(expl)

    return _ok(result)


def _prepare_training_data(
    csv_path: str, target: str, outlier_policy: str, feature_outlier_policy: str,
    features: list[str] | None = None, max_features: int = 6,
    allow_leaky: bool = False,
) -> dict:
    """Load a training CSV, pick the specs and apply the outlier policies,
    exactly as `train` does. `propose_training_plan` runs the same steps so the
    specs it proposes are the ones `train` will pick for the same arguments.

    The specs are chosen before the feature-outlier policy runs, and the
    policy only looks at the chosen numeric specs. A leaky, ID-like or
    unselected column never reaches the model, so its outliers must neither
    be reported nor drop rows."""
    import pandas as pd

    from p2predict.feature_selection import choose_training_features
    from p2predict.outliers import (
        apply_feature_outlier_policy,
        apply_outlier_policy,
        describe_feature_outliers,
    )
    from p2predict.input_checks import read_parts_csv

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    data = read_parts_csv(csv_path)
    rows_loaded = len(data)
    if target not in data.columns:
        raise ValueError(
            f"Target '{target}' not in CSV columns: {list(data.columns)}"
        )

    data = data[data[target].notna()]
    if data.empty:
        raise ValueError(f"All rows have missing values in target '{target}'.")
    price_missing = rows_loaded - len(data)

    data, price_outliers = apply_outlier_policy(data, target, policy=outlier_policy)

    choice = choose_training_features(
        data, target, features, max_features=max_features, allow_leaky=allow_leaky,
    )
    numeric_specs = [
        c for c in choice.selected if pd.api.types.is_numeric_dtype(data[c])
    ]
    # Inspect BEFORE applying the policy, so the report describes the data
    # the user actually handed us rather than the treated copy.
    uncapped_data = data
    feature_quality = describe_feature_outliers(data, numeric_specs)
    data, feature_outlier_summary = apply_feature_outlier_policy(
        data, numeric_specs, policy=feature_outlier_policy
    )
    feature_quality["policy_applied"] = feature_outlier_summary["applied"]
    spec_missing = {
        c: int(n) for c in choice.selected
        if c in data.columns and (n := data[c].isna().sum()) > 0
    }
    return {
        "data": data,
        "uncapped_data": uncapped_data,
        "rows_loaded": rows_loaded,
        "choice": choice,
        "feature_quality": feature_quality,
        "price_outliers": _price_outlier_block(price_outliers),
        "missing_values": {
            "rows_without_price_dropped": int(price_missing),
            "specs": spec_missing,
        },
    }


def _missing_values_warnings(target: str, block: dict) -> list[str]:
    """Plain-language warnings for gaps in the price and in the chosen specs."""
    out = []
    n_price = block["rows_without_price_dropped"]
    if n_price:
        out.append(
            f"{n_price} row(s) have no '{target}' and were left out — a model "
            "can't learn from a part without a price."
        )
    if block["specs"]:
        details = ", ".join(f"'{c}' ({n} rows)" for c, n in block["specs"].items())
        out.append(
            f"Some parts are missing a spec: {details}. They are kept, and the "
            "model handles each gap automatically. A handful is fine; if "
            "many parts lack a spec, its effect on price is harder to read."
        )
    return out


def _price_outlier_block(summary: dict) -> dict:
    """JSON-safe form of `apply_outlier_policy`'s summary. Bounds are null when
    the price column had no finite values to compute them from."""
    def _bound(v):
        return None if v is None or v != v else float(v)

    flagged = summary.get("flagged", [])
    rows = []
    for idx, value in flagged[:_MAX_FLAGGED_ROWS]:
        try:
            # Row labels are the CSV's own 0-based data rows (nothing resets the
            # index before this point), so +2 is the file line with the header
            # as line 1 — the row number a spreadsheet shows.
            line = int(idx) + 2
        except (TypeError, ValueError):
            line = None
        rows.append({"csv_line": line, "price": float(value)})

    return {
        "n_outliers": int(summary["n_outliers"]),
        "n_total": int(summary["n_total"]),
        "lower": _bound(summary["lower"]),
        "upper": _bound(summary["upper"]),
        "policy": summary["policy"],
        "policy_applied": summary["applied"],
        "flagged_rows": rows,
        "flagged_rows_truncated": len(flagged) > _MAX_FLAGGED_ROWS,
    }


_MAX_FLAGGED_ROWS = 50


def _price_outlier_warning(target: str, block: dict) -> str | None:
    """Plain-language warning for target outliers, whatever the policy did."""
    n = block["n_outliers"]
    if n == 0 or block["policy"] not in ("warn", "drop", "winsorize"):
        return None
    head = (
        f"{n} of {block['n_total']} rows have a '{target}' far outside the rest "
        f"(outside {block['lower']:.4g} to {block['upper']:.4g})"
    )
    shown = ", ".join(
        f"line {r['csv_line']} ({r['price']:.4g})" for r in block["flagged_rows"][:10]
    )
    more = " and more (see price_outliers.flagged_rows)" if n > 10 else ""
    listing = f": {shown}{more}" if shown else ""
    if block["policy"] == "warn":
        return (
            f"{head}{listing} — often rush orders, spot buys or data-entry "
            "errors. They were kept. Re-run with outlier_policy='drop' or "
            "'winsorize' if they shouldn't shape the model."
        )
    action = (
        "They were REMOVED before training"
        if block["policy"] == "drop"
        else "Their prices were capped to that range before training"
    )
    return (
        f"{head}{listing}. {action}. The rule only looks at how far a price is "
        "from the rest, so genuinely expensive or cheap parts can be caught "
        "along with typos — check the list with the user."
    )


@mcp.tool()
async def propose_training_plan(
    csv_path: str,
    target: str,
    max_features: int = 6,
    outlier_policy: str = "warn",
    feature_outlier_policy: str = "warn",
) -> str:
    """Inspect a training CSV and return a plain-language plan BEFORE training.

    Call this first whenever a user wants to build a should-cost / pricing
    model. It reads the CSV, decides what it would predict, which columns it
    would use as specs, which it would leave out (and why — target leakage,
    dates, ID-like columns), and whether the target should use a log-target.
    It also reports suspicious prices (`price_outliers`, with CSV lines) and
    missing values (`missing_values`). It trains nothing and writes nothing.

    Relay `plain_summary` and `questions_for_the_user` to the user in their
    own language, get confirmation, then call `train` (passing the agreed
    `features` and `log_target`).

    outlier_policy / feature_outlier_policy: pass the same values you intend
    to give `train`. The plan prepares the data the same way, so its specs
    match what `train` would pick.
    """
    registry = _get_registry()  # noqa: F841 — validates server is initialised

    def _do_plan() -> dict:
        import pandas as pd

        from p2predict.training import resolve_log_target

        # Same chooser as `train` and the CLI, on the same prepared data, so
        # the plan's specs are exactly what training will use.
        prepared = _prepare_training_data(
            csv_path, target, outlier_policy, feature_outlier_policy,
            max_features=max_features,
        )
        data = prepared["data"]
        rows_loaded = prepared["rows_loaded"]
        y = pd.to_numeric(data[target], errors="coerce").dropna()

        choice = prepared["choice"]
        selected = choice.selected
        excluded = choice.excluded
        leaky = [e for e in excluded if e["kind"] == "leakage"]

        # Feature-magnitude check on the specs we would actually train on. The
        # CLI reports this; before v1.2 the agent path did not, so an agent had
        # no way to know a column needed handling and never set
        # feature_outlier_policy. See research/feature_outlier_visibility.md.
        outlier_report = prepared["feature_quality"]
        price_outliers = prepared["price_outliers"]

        # Log-target recommendation.
        _, auto_decision = resolve_log_target(y, mode="auto")
        positive = bool((y > 0).all()) and len(y) > 0
        recommend_log_target = "on" if positive else "off"

        questions = [
            f"I'll predict '{target}'. Is that the price/cost you actually pay "
            "per part? If not, tell me which column is.",
        ]
        if leaky:
            cols = ", ".join(f"'{e['column']}'" for e in leaky)
            questions.append(
                f"I'm leaving out {cols} because it's almost the same number as "
                f"'{target}' — it would make the model 'cheat'. OK to exclude?"
            )
        if positive and recommend_log_target == "on":
            questions.append(
                "I'll model this on a percentage scale (log-target) so the "
                "likely-range never goes negative on cheap parts. Sound good?"
            )
        for flagged in outlier_report["extreme_magnitude"]:
            questions.append(flagged["say_to_user"])
        price_warning = _price_outlier_warning(target, price_outliers)

        plain_summary = (
            f"I found {rows_loaded} rows. I can build a model that estimates "
            f"'{target}' from {len(selected)} spec column(s): "
            f"{', '.join(selected)}."
        )
        if excluded:
            plain_summary += (
                f" I'd leave out {len(excluded)} column(s) "
                f"({', '.join(e['column'] for e in excluded)}) — see "
                "i_am_leaving_out for why."
            )

        return {
            "status": "needs_confirmation",
            "plain_summary": plain_summary,
            "i_will_predict": target,
            "i_will_use_these_specs": selected,
            "i_am_leaving_out": excluded,
            "recommended_log_target": recommend_log_target,
            "log_target_auto_decision": auto_decision,
            "rows_available": rows_loaded,
            "feature_data_quality": outlier_report,
            "price_outliers": price_outliers,
            "missing_values": prepared["missing_values"],
            "warnings": (
                ([price_warning] if price_warning else [])
                + _missing_values_warnings(target, prepared["missing_values"])
            ),
            "questions_for_the_user": questions,
            "to_proceed": (
                "After the user confirms, call train(csv_path, target, "
                "features=i_will_use_these_specs, "
                "log_target=recommended_log_target), with the same "
                "outlier_policy and feature_outlier_policy used for this plan."
            ),
        }

    try:
        result = await asyncio.to_thread(_do_plan)
    except FileNotFoundError as e:
        return _error("file_not_found", str(e))
    except ValueError as e:
        # FeatureChoiceError carries a specific code (e.g. no_usable_features).
        return _error(getattr(e, "code", "plan_error"), str(e))
    except Exception as e:
        return _error("internal_error", str(e))

    return _ok(result)


@mcp.tool()
async def train(
    csv_path: str,
    target: str,
    features: list[str] | None = None,
    algorithm: str = "auto",
    budget: str = "fast",
    log_target: str = "auto",
    outlier_policy: str = "warn",
    feature_outlier_policy: str = "warn",
    max_features: int = 6,
    allow_leaky_features: bool = False,
) -> str:
    """Train a new P2Predict model from a local CSV file.

    Prefer calling `propose_training_plan` first and confirming with the user
    — this tool is the execution step. The CSV must have spec columns and a
    price/cost target column. Training runs locally; no data leaves the
    machine. The trained model is saved and immediately available.

    Safe defaults (always surfaced in the returned `warnings` list):
      - When features are auto-selected (features=None), columns that look
        like target leakage (a near-duplicate of the price being predicted),
        date columns (e.g. a quote date), ID-like text columns (part numbers,
        descriptions) and single-value columns are excluded automatically.
        Same rules as `propose_training_plan` and the CLI.
      - Price outliers are reported in `price_outliers` (with their CSV
        lines) under every policy; with outlier_policy="drop" a warning says
        how many rows were removed. Gaps in the price or the chosen specs
        are reported in `missing_values`.
      - Requested features with the same value in every row are left out
        with a note; they can't move the price.
      - For a strictly-positive (price/cost) target where the automatic skew
        test leaves the log-target off, the result recommends log_target="on".

    algorithm: "auto" (default), "ridge", "random_forest", or "xgboost".
    budget: "fast" (default) or "thorough".
    log_target: "auto" (default), "on", or "off". Use "on" for prices.
    allow_leaky_features: set True only to override the leakage guard and
        train on an explicitly-requested feature that looks like leakage.
    """
    registry = _get_registry()

    def _do_train() -> dict:
        from p2predict import auto_train, Serialize_Trained_Model
        from p2predict.trained_model_io import save_new_model
        from p2predict.feature_selection import find_leaky_features
        from p2predict.intervals import compute_calibration_residuals
        from p2predict.model_evals import evaluate_model
        from p2predict.prepare_data import prepare_data
        from p2predict.training import (
            extract_feature_importances,
            resolve_log_target,
            start_training,
        )

        # Same chooser as the CLI and propose_training_plan: auto-selection
        # never picks a leakage, ID-like or single-value column.
        prepared = _prepare_training_data(
            csv_path, target, outlier_policy, feature_outlier_policy,
            features=features, max_features=max_features,
            allow_leaky=allow_leaky_features,
        )
        data = prepared["data"]
        uncapped_data = prepared["uncapped_data"]
        rows_loaded = prepared["rows_loaded"]
        feature_quality = prepared["feature_quality"]
        price_outliers = prepared["price_outliers"]
        choice = prepared["choice"]
        # Under winsorize the model learns and applies the caps itself, so
        # training runs on the uncapped rows; see FeatureClipper.
        winsorize_features = feature_outlier_policy == "winsorize"

        warnings: list[str] = []
        price_warning = _price_outlier_warning(target, price_outliers)
        if price_warning:
            warnings.append(price_warning)
        for flagged in feature_quality["extreme_magnitude"]:
            warnings.append(
                f"'{flagged['column']}' contains a value far outside the rest of "
                f"that column (largest {flagged['max_abs']:.3g}, about "
                f"{flagged['magnitude_ratio']:.3g}x a typical one). Left untreated "
                "this can push model selection away from the better model. "
                "Re-run with feature_outlier_policy='winsorize' or 'drop' to "
                "handle it."
            )
        leaky = find_leaky_features(data, target)

        if choice.leaky_requested:
            # Stop and ask rather than train a confidently-wrong model.
            return {
                "status": "needs_confirmation",
                "reason": "target_leakage",
                "message": (
                    "Some requested features look like target leakage — a "
                    "near-duplicate of the value you're predicting, not a "
                    "real spec. Training on them produces a model that looks "
                    "near-perfect but is useless on real parts."
                ),
                "leaky_features": choice.leaky_requested,
                "to_proceed": (
                    "Re-call train without these features (recommended), or "
                    "pass allow_leaky_features=true to override deliberately."
                ),
            }
        selected = choice.selected
        warnings.extend(choice.notes)
        warnings.extend(_missing_values_warnings(target, prepared["missing_values"]))

        training_data = (
            uncapped_data.loc[data.index, data.columns] if winsorize_features else data
        )
        X_train, X_test, y_train, y_test, num_cols, cat_cols = prepare_data(
            training_data, selected, target
        )

        log_target_override, log_target_decision = resolve_log_target(
            y_train, mode=log_target
        )

        # Prices/costs are multiplicative: a log-target keeps intervals strictly
        # positive and makes SHAP read as percentages. The skew-based "auto"
        # test under-fires on samples that happen to look symmetric, so for a
        # strictly-positive target left additive by auto, recommend "on".
        if (
            log_target == "auto"
            and not log_target_override
            and bool((y_train > 0).all())
        ):
            warnings.append(
                "Target is strictly positive (price/cost-like) but the automatic "
                "skew test left the log-target OFF, so intervals are additive and "
                "can go negative on cheap parts. Consider re-training with "
                "log_target=\"on\" for percentage-based, always-positive intervals."
            )

        scores: dict = {}
        if algorithm == "auto":
            model, algo, scores, log_t = auto_train(
                X_train, y_train, num_cols, cat_cols,
                budget=budget, log_target=log_target_override,
                winsorize_features=winsorize_features,
            )
        else:
            model, _, log_t = start_training(
                X_train, y_train, num_cols, cat_cols, algorithm,
                budget=budget, tune=(budget == "thorough"),
                log_target=log_target_override,
                winsorize_features=winsorize_features,
            )
            algo = algorithm

        mae, r2, p_value, rmse = evaluate_model(X_test, y_test, model)

        background_n = min(100, len(X_train))
        background_sample = (
            X_train.sample(n=background_n, random_state=0).reset_index(drop=True)
            if background_n > 0
            else None
        )
        calibration = compute_calibration_residuals(model, X_test, y_test)
        from p2predict.domain import numeric_domain_from_frame

        y_pred_test = model.predict(X_test)

        model_metadata = Serialize_Trained_Model(
            algo, selected, target, model, r2,
            log_target=log_t,
            background_sample=background_sample,
            calibration=calibration,
            feature_domain=numeric_domain_from_frame(X_train),
        )
        model_metadata["holdout_y_test"] = y_test.tolist()
        model_metadata["holdout_y_pred"] = y_pred_test.tolist()

        try:
            importances = extract_feature_importances(model, X_train)
            importances_block = [
                {"feature": k, "importance": float(v)} for k, v in importances
            ]
        except Exception:
            importances = None
            importances_block = []

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"{algo}_{safe_filename_part(target)}_{timestamp}"
        model_path = save_new_model(model_metadata, registry.models_dir, stem)

        model_id = model_path.stem
        registry.register(model_id, model_path, model_metadata)

        from p2predict.quality import r2_quality_label
        quality_label = r2_quality_label(r2)

        return {
            "model_id": model_id,
            "model_path": str(model_path),
            "algorithm": algo,
            "target": target,
            "features": selected,
            "log_target": bool(log_t),
            "log_target_decision": log_target_decision,
            "evaluation": {
                "r2": float(r2),
                "mae": float(mae),
                "rmse": float(rmse),
                "residual_bias_p_value": float(p_value),
                "quality_label": quality_label,
            },
            "cv_scores": {k: float(v) for k, v in scores.items()} if scores else {},
            "feature_importances": importances_block,
            "rows_loaded": rows_loaded,
            "rows_used": len(data),
            "calibration_size": calibration.get("n_calibration"),
            "excluded_leaky_features": leaky,
            "feature_data_quality": feature_quality,
            "price_outliers": price_outliers,
            "missing_values": prepared["missing_values"],
            "warnings": warnings,
        }

    try:
        result = await asyncio.to_thread(_do_train)
    except FileNotFoundError as e:
        return _error("file_not_found", str(e))
    except ValueError as e:
        # FeatureChoiceError carries a specific code (e.g. no_usable_features).
        return _error(getattr(e, "code", "train_error"), str(e))
    except Exception as e:
        return _error("internal_error", str(e))

    return _ok(result)


def _quality_report_for(
    loaded: dict, include_holdout: bool = False, include_metrics: bool = False
) -> dict:
    """Build the structured quality report for a loaded model (shared by
    get_model_quality and generate_report). Raises ValueError('no_holdout_data')."""
    from p2predict.quality import build_quality_report
    from p2predict.training import extract_feature_importances

    try:
        importances = extract_feature_importances(
            loaded["model"], loaded.get("background_sample")
        )
    except Exception:
        importances = None
    return build_quality_report(
        loaded, importances,
        include_holdout=include_holdout, include_metrics=include_metrics,
    )


@mcp.tool()
async def get_model_quality(
    model_id: str, include_holdout: bool = False, include_metrics: bool = False
) -> str:
    """Structured, agent-readable model-quality report — the JSON form of the PDF.

    Use this (not just generate_report, which only writes a PDF) when you need
    to *reason about or relay* model quality. Every judgment is computed so you
    don't eyeball thresholds:

      - `assessment.verdict` — LEAD WITH THIS. One of: 'trustworthy' | 'usable'
        | 'unreliable' | 'unknown' | 'insufficient_data'. It folds bias and
        sample size into a plain `headline` you can quote verbatim — e.g. a
        modest model that is even-handed reads 'usable', not just 'Needs
        Improvement'. `assessment.confidence` is 'high' | 'limited' |
        'insufficient'.
      - `assessment.typical_bias_pct` — how far the model runs high or low on a
        typical part, in percent. `assessment.bias_resolution_pct` is the
        smallest offset this holdout could have detected; when the verdict is
        'unknown', quote it as the bound you CAN rule out.
      - `calibration_by_price_band[].reliability` — 'trust' | 'caution' |
        'quote' per price range (with `low_confidence` when a band is thin).
        Each band carries a `say_to_user` sentence in plain words — quote it to
        tell the user which prices to benchmark vs. get a quote on.
      - `feature_importance[].signal` — 'strong' | 'moderate' | 'weak', each
        with its own `say_to_user` sentence. Only quote findings resting on
        'strong' drivers to a stakeholder.

    The default payload is deliberately business-only — every string is safe to
    read to a category manager. NEVER say 'SHAP', 'R²', 'p-value', 'log-target',
    'residual' to the user. The raw statistics (R², p-value, algorithm,
    log-target) are NOT in the default response; pass include_metrics=true to
    add them under `metrics`/`provenance` for your own developer-level reasoning.

    Set include_holdout=true to also get the raw actual/predicted arrays, so an
    agent with a code/plotting tool can draw its own charts (predicted-vs-actual,
    residuals, error-by-band).

    Requires a model trained via the MCP train tool (which stores holdout data).
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    try:
        report = await asyncio.to_thread(
            _quality_report_for, loaded, include_holdout, include_metrics
        )
    except ValueError:
        return _error(
            "no_holdout_data",
            "This model has no stored holdout data (trained before MCP support). "
            "Retrain via the MCP train tool to enable the quality report.",
        )
    except Exception as e:
        return _error("quality_error", str(e))

    return _ok({"model_id": model_id, **report})


@mcp.tool()
async def generate_report(
    model_id: str,
    output_path: str | None = None,
) -> str:
    """Generate a procurement-style model-quality PDF report (3 pages).

    Page 1: summary metrics + predicted vs actual scatter.
    Page 2: error distribution + median % error by price band.
    Page 3: top-N feature importance.

    The PDF is the human deliverable; the return value also echoes the same
    numbers as a structured `quality` block (identical to get_model_quality)
    so you can both hand the user the file AND reason over the metrics.

    Works best with models trained via the MCP train tool (which stores
    holdout data). For older models, the report may be unavailable.
    """
    registry = _get_registry()
    try:
        loaded = await asyncio.to_thread(registry.load, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))

    import numpy as np

    y_test = loaded.get("holdout_y_test")
    y_pred = loaded.get("holdout_y_pred")
    if y_test is None or y_pred is None:
        return _error(
            "no_holdout_data",
            "This model doesn't have stored holdout data (trained before MCP "
            "support). Retrain via the MCP train tool to enable report generation.",
        )

    y_test_arr = np.array(y_test)
    y_pred_arr = np.array(y_pred)

    if output_path is None:
        output_path = str(registry.models_dir / f"{model_id}_report.pdf")
    else:
        # The path comes from an agent, so it must not be able to replace a
        # file the user cares about. The default path is ours to regenerate.
        target = Path(output_path).expanduser()
        if target.suffix.lower() != ".pdf":
            return _error("bad_output_path", "output_path must end in .pdf")
        if target.exists():
            return _error(
                "file_exists",
                f"'{target}' already exists. Pick another name, or leave "
                "output_path out to save it next to the model.",
            )
        output_path = str(target)

    def _generate() -> str:
        import matplotlib
        matplotlib.use("agg")
        from p2predict import plotting
        from p2predict.model_utils import inner_pipeline
        from p2predict.training import extract_feature_importances

        try:
            importances = extract_feature_importances(
                loaded["model"], loaded.get("background_sample")
            )
        except Exception:
            importances = None

        plotting.plot_results_pdf(
            y_test_arr,
            y_pred_arr,
            output_path,
            target_name=loaded.get("target_feature", "Price"),
            model_name=loaded.get("model_name"),
            n_train=None,
            training_date=loaded.get("training_date"),
            feature_importances=importances,
        )
        return output_path

    try:
        path = await asyncio.to_thread(_generate)
    except Exception as e:
        return _error("report_error", str(e))

    # Echo the same numbers as structured data so the agent can reason over the
    # report, not just hand the user a PDF path.
    try:
        quality = await asyncio.to_thread(_quality_report_for, loaded)
    except Exception:
        quality = None

    return _ok({
        "model_id": model_id,
        "report_path": path,
        "quality": quality,
    })


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


@mcp.resource("model://{model_id}")
async def model_resource(model_id: str) -> str:
    """Model metadata as a resource."""
    registry = _get_registry()
    try:
        info = await asyncio.to_thread(registry.get_info, model_id)
    except FileNotFoundError as e:
        return _error("model_not_found", str(e))
    return _ok(info.to_dict())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _launch_command() -> list[str]:
    """The command an MCP client should use to start this server.

    MCP clients do not inherit the shell's PATH, so a bare ``p2predict-mcp``
    usually fails in the client even when it works in the terminal. Resolve an
    absolute path instead: prefer the console script sitting next to the
    running interpreter (the venv layout INSTALL.md builds), and fall back to
    ``<python> -m p2predict.mcp``, which works even where the console script
    was never placed on disk or never landed on PATH.
    """
    script = Path(sys.executable).parent / (
        "p2predict-mcp.exe" if os.name == "nt" else "p2predict-mcp"
    )
    if script.exists():
        return [str(script)]
    # Deliberately NOT resolve()d: sys.executable is already absolute, and
    # resolving it follows the venv's python symlink out to the base
    # interpreter — which does not have p2predict on its path, so the emitted
    # config would fail with ModuleNotFoundError.
    return [sys.executable, "-m", "p2predict.mcp"]


def _client_config_path() -> str:
    """Where Claude Desktop keeps its config, per platform."""
    if sys.platform == "darwin":
        return "~/Library/Application Support/Claude/claude_desktop_config.json"
    if os.name == "nt":
        return r"%APPDATA%\Claude\claude_desktop_config.json"
    return "~/.config/Claude/claude_desktop_config.json"


def _print_config(models_dir: Path) -> None:
    """Print a ready-to-paste MCP client config for this exact install.

    Hand-writing this block is the most error-prone step of setup: the path
    has to be absolute, and on Windows every backslash has to be doubled.
    ``json.dumps`` does both correctly, so the user never escapes anything.
    """
    command, *extra_args = _launch_command()
    blob = {
        "mcpServers": {
            "p2predict": {
                "command": command,
                "args": [*extra_args, "--models-dir", str(models_dir)],
            }
        }
    }

    print("Add this to your Claude Desktop config file:")
    print(f"  {_client_config_path()}")
    print()
    print(json.dumps(blob, indent=2))
    print()
    if not models_dir.exists():
        print(
            f"Note: {models_dir} doesn't exist yet. That's fine — it's created "
            "when you train your first model."
        )
        print()
    print(
        "If the file already has other servers in it, add only the "
        '"p2predict" block, inside the existing "mcpServers".'
    )
    quit_hint = "completely (Cmd+Q)" if sys.platform == "darwin" else "completely"
    print(f"Then quit Claude Desktop {quit_hint} and reopen it.")


def main(argv: list[str] | None = None, prog: str | None = None):
    """Start the MCP server.

    Reached as ``p2predict mcp ...`` (``p2predict.cli.entry``) or through the
    ``p2predict-mcp`` alias, so ``argv``/``prog`` let the dispatcher pass the
    arguments after ``mcp`` and keep ``--help`` naming the command typed.
    """
    parser = argparse.ArgumentParser(
        prog=prog,
        description="P2Predict MCP server — parametric price benchmarking for AI agents",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory containing .model files (default: models)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"p2predict-mcp {_SERVER_BUILD['version']}",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help=(
            "Print a ready-to-paste Claude Desktop config for this install "
            "(absolute paths, correctly escaped) and exit."
        ),
    )
    args = parser.parse_args(argv)

    # expanduser: MCP clients start the server without a shell, so a "~" in a
    # client config or registry entry arrives literally. Without this it would
    # become a folder named "~" in whatever directory the client started in.
    models_dir = Path(args.models_dir).expanduser().resolve()

    if args.print_config:
        _print_config(models_dir)
        return

    global _registry
    _registry = ModelRegistry(models_dir)

    # stderr is safe on stdio transport (stdout is the MCP protocol channel) and
    # shows up in the client's server logs — a quick way to confirm which build
    # is actually running.
    print(
        f"P2Predict MCP server v{_SERVER_BUILD['version']} "
        f"({_SERVER_BUILD['git_sha'] or 'no-git'}) loaded from "
        f"{_SERVER_BUILD['source']}",
        file=sys.stderr,
    )

    mcp.run(transport="stdio")
