"""Every number in the README, from two independent sources.

1. **The model, through MCP** (what an agent sees): the quality verdict, and
   ``what_if`` swaps on one reference server, each with P2Predict's own
   reliability verdict.
2. **Direct like-for-like comparisons on the raw prices** (no model): the same
   server type in two cities, or the cheapest offer for an identical spec from
   two providers or two chip makers. If the model's premiums are real, the two
   sources agree.

Then the procurement payoff: which server families charge more than their
specs justify (actual list price vs the model's spec-based price).

Usage::

    python extract_insights.py     # after train.py

Prints a summary and writes ``data/insights.json`` for generate_charts.py.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from _mcp import DATA_DIR, MODELS_DIR, call, latest_model_id

# The reference server every what-if starts from: a mainstream 8-vCPU,
# 32 GiB Intel server in Virginia on AWS (an m7i.2xlarge, $0.4032/hr list).
BASE = {
    "provider": "AWS", "metro": "Virginia", "vcpus": 8, "memory_per_vcpu": 4.0,
    "cpu_vendor": "Intel", "workload": "standard", "local_ssd": False, "bare_metal": False,
}
SWAPS = {
    "provider": ["Azure", "Google Cloud"],
    "cpu_vendor": ["AMD", "ARM"],
    "metro": ["Oregon / Washington", "Mumbai / Pune", "London", "Frankfurt",
              "Singapore", "Sydney", "Tokyo", "Sao Paulo"],
    "memory_per_vcpu": [2.0, 8.0],
    "local_ssd": [True],
}
FEATURES = list(BASE)


def pct(ratio: pd.Series) -> float:
    """Median of a set of price ratios, as a percent change."""
    return float(np.expm1(np.log(ratio).median()) * 100)


def direct_comparisons(d: pd.DataFrame) -> dict:
    """Model-free checks on the raw list prices."""
    plain = d[(d.workload == "standard") & ~d.bare_metal & ~d.local_ssd]
    spec = ["metro", "vcpus", "memory_gib"]
    out: dict = {"metro": {}, "provider": {}, "cpu_vendor": {}}

    # Same server type, two cities.
    by_city = d.pivot_table(index=["provider", "instance_type"], columns="metro",
                            values="price_per_hour")
    for metro in by_city.columns.drop("Virginia"):
        pair = by_city[[metro, "Virginia"]].dropna()
        out["metro"][metro] = {"pct": pct(pair[metro] / pair["Virginia"]), "n": len(pair)}

    # Identical spec and chip maker, cheapest offer per provider.
    best = plain.groupby(spec + ["cpu_vendor", "provider"]).price_per_hour.min().unstack()
    for p in ("Azure", "Google Cloud"):
        pair = best[[p, "AWS"]].dropna()
        out["provider"][p] = {"pct": pct(pair[p] / pair["AWS"]), "n": len(pair)}

    # Identical spec, same provider, different chip maker.
    best = plain.groupby(spec + ["provider", "cpu_vendor"]).price_per_hour.min().unstack()
    for v in ("AMD", "ARM"):
        pair = best[[v, "Intel"]].dropna()
        out["cpu_vendor"][v] = {"pct": pct(pair[v] / pair["Intel"]), "n": len(pair)}
    return out


def family_of(row) -> str:
    """Server family: AWS 'c7gn', Google 'c4n', Azure 'd#psv#' (size digits masked)."""
    if row.provider == "AWS":
        return row.instance_type.split(".")[0]
    if row.provider == "Google Cloud":
        return row.instance_type.split("-")[0]
    return re.sub(r"\d+", "#", row.instance_type)


def spec_gaps(d: pd.DataFrame, model_id: str) -> tuple[pd.DataFrame, dict]:
    """Actual list price vs the model's spec-based price, by server family."""
    from p2predict import load_model

    model = load_model(MODELS_DIR / f"{model_id}.model")["model"]
    d = d.copy()
    d["spec_price"] = model.predict(d[FEATURES])
    d["gap"] = d.price_per_hour / d.spec_price - 1
    d["family"] = d.apply(family_of, axis=1)
    fam = (d.groupby(["provider", "family"])
             .agg(rows=("gap", "size"), median_gap_pct=("gap", "median"),
                  cpu_vendor=("cpu_vendor", "first"),
                  example=("instance_type", "first"),
                  median_price=("price_per_hour", "median"))
             .query("rows >= 20").reset_index())
    fam["median_gap_pct"] *= 100
    share = {"above_25pct": float((d.gap > 0.25).mean() * 100),
             "below_25pct": float((d.gap < -0.25).mean() * 100),
             "within_25pct": float((d.gap.abs() <= 0.25).mean() * 100)}
    return fam.sort_values("median_gap_pct", ascending=False), share


def main() -> None:
    model_id = latest_model_id()
    d = pd.read_csv(DATA_DIR / "cloud_compute.csv")

    calls = [("get_model_quality", {"model_id": model_id}),
             ("explain", {"model_id": model_id, "features": BASE, "top_n": 8}),
             ("predict_interval", {"model_id": model_id, "features": BASE})]
    order = []
    for feature, values in SWAPS.items():
        for v in values:
            calls.append(("what_if", {"model_id": model_id, "features": BASE,
                                      "changes": {feature: v}}))
            order.append((feature, v))
    quality, explanation, interval, *whatifs = call(calls)

    model_swaps: dict = {}
    for (feature, value), r in zip(order, whatifs):
        w = r["whatif"]
        s = w["summary"]
        signed = s["effect_pct"] if s["direction"] == "adds" else -s["effect_pct"]
        model_swaps.setdefault(feature, {})[str(value)] = {
            "pct": signed, "new_price": s["new_price"],
            "reliability": s.get("reliability"), "reason": w.get("reliability_reason"),
            "say_to_user": s.get("say_to_user"),
        }

    direct = direct_comparisons(d)
    fam, share = spec_gaps(d, model_id)

    insights = {
        "model_id": model_id,
        "rows": len(d),
        "server_types": int(d.groupby("provider").instance_type.nunique().sum()),
        "rows_by_provider": d.provider.value_counts().to_dict(),
        "quality": {"assessment": quality["assessment"],
                    "metrics": quality["metrics"],
                    "feature_importance": quality["feature_importance"],
                    "calibration_by_price_band": quality["calibration_by_price_band"]},
        "base": BASE,
        "base_prediction": explanation["prediction"],
        "base_interval": interval.get("interval", interval),
        "explanation": explanation["explanation"],
        "model_swaps": model_swaps,
        "direct": direct,
        "gap_share": share,
        "families_above": fam.head(15).to_dict("records"),
        "families_below": fam.tail(10).iloc[::-1].to_dict("records"),
    }
    (DATA_DIR / "insights.json").write_text(json.dumps(insights, indent=2, default=str))

    a = quality["assessment"]
    print(f"Model {model_id}: {a['verdict']} — {a['headline']}")
    print(f"Reference server: {BASE} -> ${explanation['prediction']:.4f}/hr")
    print("\nSwap                          model    direct   reliability")
    for feature, values in model_swaps.items():
        for value, m in values.items():
            dv = direct.get(feature, {}).get(value)
            dtxt = f"{dv['pct']:+6.1f}%" if dv else "   n/a "
            print(f"  {feature}={value:<22} {m['pct']:+6.1f}%  {dtxt}   {m['reliability']} ({m['reason']})")
    print(f"\nList prices vs spec-based price: {share}")
    print("\nFamilies most ABOVE their spec-based price:")
    print(fam.head(12).to_string(index=False))
    print("\nFamilies most BELOW (best value):")
    print(fam.tail(8).iloc[::-1].to_string(index=False))


if __name__ == "__main__":
    main()
