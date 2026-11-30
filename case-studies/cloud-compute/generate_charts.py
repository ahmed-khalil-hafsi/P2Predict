"""Charts for the cloud-compute case study, from ``data/insights.json``.

  1. ``city_premium.png``       price of the same server by city vs Virginia:
                                P2Predict next to the direct comparison.
  2. ``chip_and_provider.png``  chip maker and provider swaps, same layout.
  3. ``spec_premium.png``       server families priced furthest above / below
                                what their specs justify.

Usage::

    python generate_charts.py      # after extract_insights.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["text.parse_math"] = False

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
MODEL_COLOR = "#1f77b4"
DIRECT_COLOR = "#9aa5b1"
UP, DOWN = "#d62728", "#2ca02c"


def _paired_bars(ax, labels, model, direct, title):
    y = np.arange(len(labels))
    h = 0.38
    ax.barh(y - h / 2, model, h, color=MODEL_COLOR, label="P2Predict (what-if)")
    ax.barh(y + h / 2, direct, h, color=DIRECT_COLOR, label="Direct like-for-like comparison")
    for yi, m, d in zip(y, model, direct):
        ax.text(m + (1 if m >= 0 else -1), yi - h / 2, f"{m:+.0f}%", va="center",
                ha="left" if m >= 0 else "right", fontsize=9, color=MODEL_COLOR)
        ax.text(d + (1 if d >= 0 else -1), yi + h / 2, f"{d:+.0f}%", va="center",
                ha="left" if d >= 0 else "right", fontsize=9, color="#52606d")
    ax.set_yticks(y, labels)
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)


def city_chart(ins: dict) -> None:
    metros = sorted(ins["model_swaps"]["metro"], key=lambda m: ins["direct"]["metro"][m]["pct"])
    model = [ins["model_swaps"]["metro"][m]["pct"] for m in metros]
    direct = [ins["direct"]["metro"][m]["pct"] for m in metros]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    _paired_bars(ax, metros, model, direct,
                 "Same server, different city: price vs Virginia")
    ax.set_xlabel("Price difference vs the same server in Virginia (%)")
    ax.set_xlim(-12, max(direct + model) + 12)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "city_premium.png", dpi=160)
    plt.close(fig)


def chip_provider_chart(ins: dict) -> None:
    rows = [("ARM instead of Intel", "cpu_vendor", "ARM"),
            ("AMD instead of Intel", "cpu_vendor", "AMD"),
            ("Google Cloud instead of AWS", "provider", "Google Cloud"),
            ("Azure instead of AWS", "provider", "Azure")]
    labels = [r[0] for r in rows]
    model = [ins["model_swaps"][f][v]["pct"] for _, f, v in rows]
    direct = [ins["direct"][f][v]["pct"] for _, f, v in rows]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _paired_bars(ax, labels, model, direct,
                 "The chip moves the price; the provider barely does")
    ax.set_xlabel("Price difference for an identical spec (%)")
    ax.set_xlim(min(model + direct) - 10, 12)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "chip_and_provider.png", dpi=160)
    plt.close(fig)


def _family_label(r: dict) -> str:
    """Azure families come masked (d#plsv#); show them the way Azure names them."""
    family = r["family"]
    if r["provider"] != "Azure":
        return family
    core = family.replace("#", "")
    core = core[:-1] if core.endswith("v") else core
    return core[0].upper() + core[1:]


def spec_premium_chart(ins: dict) -> None:
    above = ins["families_above"][:8]
    below = ins["families_below"][:5]
    rows = above + below
    labels = [f"{r['provider']} {_family_label(r)} ({r['cpu_vendor']})" for r in rows]
    gaps = [r["median_gap_pct"] for r in rows]
    colors = [UP if g > 0 else DOWN for g in gaps]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    y = np.arange(len(rows))
    ax.barh(y, gaps, color=colors)
    for yi, g in zip(y, gaps):
        ax.text(g + (1.5 if g >= 0 else -1.5), yi, f"{g:+.0f}%", va="center",
                ha="left" if g >= 0 else "right", fontsize=9)
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.axhline(len(above) - 0.5, color="#cbd2d9", lw=1, ls="--")
    ax.set_xlim(min(gaps) - 15, max(gaps) + 15)
    ax.set_xlabel("List price vs what the specs justify (median across sizes and cities, %)")
    ax.set_title("Who charges more than the specs justify", loc="left",
                 fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS / "spec_premium.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    ins = json.loads((HERE / "data" / "insights.json").read_text())
    city_chart(ins)
    chip_provider_chart(ins)
    spec_premium_chart(ins)
    print(f"Charts written to {ASSETS}")


if __name__ == "__main__":
    main()
