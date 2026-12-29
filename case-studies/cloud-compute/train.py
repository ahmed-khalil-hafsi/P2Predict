"""Train the cloud server price model through P2Predict's MCP ``train`` tool.

Eight specs, the same for every provider. The price is modelled on a
percentage scale (``log_target="on"``) because cloud prices are multiplicative:
a region or a chip changes the price by a percentage, whatever the server size.

Usage::

    python train.py            # after fetch_data.py and prepare_data.py

The model lands in ``models/`` (git-ignored). Takes a few minutes: the
``thorough`` budget cross-validates Ridge, Random Forest and XGBoost on
~19,000 rows.
"""
from __future__ import annotations

import json

from _mcp import DATA_DIR, call

FEATURES = [
    "provider", "metro", "vcpus", "memory_per_vcpu",
    "cpu_vendor", "workload", "local_ssd", "bare_metal",
]


def main() -> None:
    (result,) = call([("train", {
        "csv_path": str(DATA_DIR / "cloud_compute.csv"),
        "target": "price_per_hour",
        "features": FEATURES,
        "budget": "thorough",
        "log_target": "on",
        "max_features": len(FEATURES),
    })])
    summary = {k: result.get(k) for k in
               ("model_id", "algorithm", "rows_used", "cv_scores", "evaluation")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
