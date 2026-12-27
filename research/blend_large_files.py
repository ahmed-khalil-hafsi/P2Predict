"""Blend against the classic search above 3,000 parts, on public data only.

    python research/blend_large_files.py results.csv [repeats]

Same rules as ``blend_engine.py``: both engines train on the same random parts,
each picks its own specs as the product does, and both price the same 2,000
unseen parts. Runs go one after the other so the times mean something. Every run
is written to the CSV at once; started again, it continues where it stopped.

The settings for large files were fixed on Diamonds, Computers and the two
case-study samples at 3,000 parts (and Diamonds at 10,000) before the four OpenML
price lists below were ever used.
"""
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

TEST_PARTS = 2_000
OPENML = {      # name: (id, price column, columns that give the price away)
    "King County homes": (42731, "price", []),
    "Miami homes": (43093, "SALE_PRC", ["PARCELNO"]),
    "California districts": (537, "median_house_value", []),
    "Brazil rents": (42688, "rent_amount_(BRL)", ["total_(BRL)", "fire_insurance_(BRL)"]),
}


def load() -> dict:
    from blend_engine import load as load_small
    from sklearn.datasets import fetch_openml

    keep = ("Diamonds", "Computers", "Used cars", "Heavy equipment")
    out = {name: value for name, value in load_small().items() if name in keep}
    for name, (data_id, target, drop) in OPENML.items():
        frame = fetch_openml(data_id=data_id, as_frame=True, parser="auto").frame
        frame = frame.drop(columns=drop)
        text = frame.select_dtypes("category").columns
        out[name] = (frame.astype({c: object for c in text}), target)
    return out


def sizes(n_rows) -> list[int]:
    most = min(int(n_rows * 0.8), n_rows - TEST_PARTS // 2)
    # A size close to the largest one would only repeat it.
    return [n for n in (5_000, 10_000) if n < most * 0.8] + [most]


def one_run(data, target, n, repeat, engine) -> dict:
    import p2predict

    data = data[data[target] > 0]
    order = np.random.default_rng(repeat).permutation(len(data))
    known, unseen = data.iloc[order[:n]], data.iloc[order[n:n + TEST_PARTS]]
    actual = unseen[target].to_numpy(dtype=float)
    start = time.perf_counter()
    model = p2predict.train(known, target, algorithm=engine, log_target="on")
    seconds = time.perf_counter() - start
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "m.model"
        model.save(path)
        size = path.stat().st_size / 1e6
    ranges = model.predict_interval(unseen, 0.90)
    estimate = np.array([r.prediction for r in ranges])
    low, high = (np.array([getattr(r, side) for r in ranges]) for side in ("low", "high"))
    return {
        "seconds": seconds, "file_mb": size,
        "log_error": np.abs(np.log(estimate / actual)).mean(),
        "typical_pct": 100 * np.median(np.abs(estimate / actual - 1)),
        "coverage": 100 * np.mean((low <= actual) & (actual <= high)),
        "width": np.median(high / low),
    }


def table(rows: pd.DataFrame) -> None:
    wide = rows.pivot(index=["set", "parts", "repeat"], columns="engine")
    change = 100 * (wide["log_error"]["blend"] / wide["log_error"]["search"] - 1)
    by = ["set", "parts"]
    out = {"runs": change.groupby(by).size()}
    for label, column in (("typical miss %", "typical_pct"), ("range holds %", "coverage"),
                          ("seconds", "seconds"), ("file MB", "file_mb")):
        for engine in ("search", "blend"):
            out[f"{label}, {engine}"] = wide[column][engine].groupby(by).mean()
    out["error change %"] = change.groupby(by).mean()
    out["blend better"] = (change < 0).groupby(by).sum()
    out["width ratio"] = (wide["width"]["blend"] / wide["width"]["search"]).groupby(by).mean()
    print(pd.DataFrame(out).round(2).to_string())
    print(f"\n{change.count()} pairs: error {change.mean():+.1f}% on average, blend better in "
          f"{(change < 0).sum()}, worst {change.max():+.1f}% {change.idxmax()}")


def main(results, repeats=3, sets=None):
    results = Path(results)
    done = pd.read_csv(results) if results.exists() else pd.DataFrame()
    key = ["set", "parts", "repeat", "engine"]
    seen = set(map(tuple, done[key].to_numpy())) if len(done) else set()
    for repeat in range(int(repeats)):
        for name, (data, target) in (sets or load()).items():
            for n in sizes(int((data[target] > 0).sum())):
                for engine in ("search", "blend"):
                    job = (name, n, repeat, engine)
                    if job in seen:
                        continue
                    row = dict(zip(key, job)) | one_run(data, target, n, repeat, engine)
                    pd.DataFrame([row]).to_csv(
                        results, mode="a", header=not results.exists(), index=False)
                    print(row, flush=True)
    table(pd.read_csv(results))


if __name__ == "__main__":
    main(*sys.argv[1:])
