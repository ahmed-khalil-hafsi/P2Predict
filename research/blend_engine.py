"""Blend against the classic search, on public data only.

    python research/blend_engine.py [repeats] [workers]

Each repeat trains both engines on the same random parts, letting each pick its
own specs as the product does, and prices the same unseen parts. The two tiny
samples in ``case-studies/`` are split 80/20; the larger sets are cut down to 300
training parts, the size of a typical category. Three more public price lists
(computers, diamonds, houses) are read from the Rdatasets project.

Prints the table in ``blend_engine.md`` and in the case studies.
"""
import os
import sys
import warnings
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import joblib
import numpy as np
import pandas as pd

SAMPLES = Path(__file__).parents[1] / "case-studies"
SETS = {
    "Battery ICs (30 parts)": (
        "battery-management-ics/data-sample/bmics_sample.csv",
        "unit_price_at_1_usd", ["price_at_1k_usd"],
    ),
    "Aerospace fasteners (60 parts)": (
        "aerospace-fasteners/data-sample/bolts_sample.csv", "unit_price_each_usd", [],
    ),
    "Used cars": ("used-cars/data-sample/vehicles_sample.csv", "price", []),
    "Heavy equipment": (
        "heavy-equipment-sales/data-sample/bulldozers_sample.csv", "sale_price_usd", [],
    ),
}


RDATASETS = os.environ.get(
    "RDATASETS", "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/"
)
PUBLIC = {
    "Computers": ("Ecdat/Computers.csv", "price"),
    "Diamonds": ("ggplot2/diamonds.csv", "price"),
    "Houses": ("Ecdat/Housing.csv", "price"),
}


def load() -> dict:
    out = {}
    for name, (path, target, drop) in SETS.items():
        out[name] = (pd.read_csv(SAMPLES / path).drop(columns=drop), target)
    for name, (path, target) in PUBLIC.items():
        try:
            out[name] = (pd.read_csv(RDATASETS + path, index_col=0), target)
        except OSError:
            print(f"(no connection, leaving out {name})", file=sys.stderr)
    return out


def one_repeat(name, data, target, repeat) -> list[dict]:
    warnings.filterwarnings("ignore")
    import p2predict

    data = data[data[target] > 0]
    order = np.random.default_rng(repeat).permutation(len(data))
    n = min(300, int(len(data) * 0.8))
    known, unseen = data.iloc[order[:n]], data.iloc[order[n:n + 2000]]
    actual, rows = unseen[target].to_numpy(dtype=float), []
    for engine in ("search", "blend"):
        with joblib.parallel_config(n_jobs=1):
            model = p2predict.train(known, target, algorithm=engine, log_target="on")
        ranges = model.predict_interval(unseen, 0.90)
        estimate = np.array([r.prediction for r in ranges])
        low, high = (np.array([getattr(r, side) for r in ranges]) for side in ("low", "high"))
        rows.append({
            "set": name, "repeat": repeat, "engine": engine, "specs": len(model.features),
            "log_error": np.abs(np.log(estimate / actual)).mean(),
            "typical_pct": 100 * np.median(np.abs(estimate / actual - 1)),
            "coverage": 100 * np.mean((low <= actual) & (actual <= high)),
            "width": np.median(high / low),
        })
    return rows


def main(repeats=10, workers=4):
    jobs = [
        (name, data, target, repeat)
        for name, (data, target) in load().items() for repeat in range(repeats)
    ]
    rows = pd.DataFrame(sum(
        joblib.Parallel(workers, batch_size=1, verbose=5)(
            joblib.delayed(one_repeat)(*j) for j in jobs
        ), []
    ))
    wide = rows.pivot(index=["set", "repeat"], columns="engine")
    error = wide["log_error"]
    change = 100 * (error["blend"] / error["search"] - 1)
    by_set = pd.DataFrame({
        "typical miss, search %": wide["typical_pct"]["search"].groupby("set").mean(),
        "typical miss, blend %": wide["typical_pct"]["blend"].groupby("set").mean(),
        "error change %": change.groupby("set").mean(),
        "blend better, of runs": (change < 0).groupby("set").mean(),
        "range holds, search %": wide["coverage"]["search"].groupby("set").mean(),
        "range holds, blend %": wide["coverage"]["blend"].groupby("set").mean(),
        "range width, blend vs search": (
            wide["width"]["blend"] / wide["width"]["search"]
        ).groupby("set").mean(),
    })
    print(by_set.round(2).to_string())
    worst = change.idxmax()
    print(f"\n{len(change)} runs: error {change.mean():+.1f}% on average, blend better "
          f"in {100 * (change < 0).mean():.0f}%, worst run {change.max():+.1f}% "
          f"({worst[0]}, repeat {worst[1]})")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
