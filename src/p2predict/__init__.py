"""P2Predict — parametric price benchmarking for procurement and engineering.

This is the public Python API. The same functionality is also exposed via
the ``p2predict`` and ``p2predict-train`` console scripts (installed as
entry points), and via the MCP server (``p2predict mcp``). Pick the surface
that fits your workflow:

  • Python API (this module) — embed P2Predict in scripts, notebooks, or
    agent code.
  • CLI — interactive use, batch processing.
  • MCP — let an AI agent call P2Predict on behalf of a procurement user.

Typical Python usage::

    import p2predict

    # A CSV path or a DataFrame. Picks the specs, leaves out part numbers,
    # dates and near-copies of the price, and checks itself on every part.
    model = p2predict.train("purchases.csv", target="Price")
    print(model.quality()["assessment"]["headline"])

    part = {"Weight": 15, "Region": "EU", "Supplier": "A", "Size": "Standard"}
    answer = model.estimate(part)               # estimate, low, high, judgment
    print(answer["judgment"]["say_to_user"])

    model.check_quote(part, quote=14.20)        # is this fair?
    model.what_if(part, {"Supplier": "B"})      # what would a switch change?
    model.explain(part)                         # what drives the price?
    table, summary = model.find_overpriced("rfq.csv", price_column="Quote")

    model.save("models/parts.model")
    model = p2predict.PriceModel.load("models/parts.model")

The functions below (``auto_train``, ``predict_interval``, ``explain`` and so
on) are the building blocks. They work on fitted scikit-learn pipelines.
"""

from p2predict.explain import (
    Explanation,
    explain_batch,
    explain_row as explain,
    top_drivers,
)
from p2predict.intervals import IntervalResult, predict_interval
from p2predict.outliers import (
    POLICIES as OUTLIER_POLICIES,
    apply_feature_outlier_policy,
    apply_outlier_policy,
)
from p2predict.price_model import PriceModel, train
from p2predict.trained_model_io import (
    LoadModel as load_model,
    P2PREDICT_VERSION,
    SaveModel as save_model,
    Serialize_Trained_Model,
)
from p2predict.training import ALGORITHMS, auto_train, start_training
from p2predict.whatif import WhatIfResult, compute_whatif as what_if

__version__ = P2PREDICT_VERSION.lstrip("v")

__all__ = [
    # Start here.
    "train",
    "PriceModel",
    # Training entry points.
    "auto_train",
    "start_training",
    "ALGORITHMS",
    # Prediction utilities (the fitted model itself has `.predict()`; we expose
    # the extras here).
    "predict_interval",
    "explain",
    "explain_batch",
    "top_drivers",
    "what_if",
    # Persistence.
    "save_model",
    "load_model",
    "Serialize_Trained_Model",
    # Outlier handling (also wired into the train CLI; exposed here so
    # programmatic users can run the same policy from Python).
    "apply_outlier_policy",
    "apply_feature_outlier_policy",
    "OUTLIER_POLICIES",
    # Result containers — useful for typed downstream code.
    "Explanation",
    "IntervalResult",
    "WhatIfResult",
    # Version (mirrors the persisted model metadata field).
    "P2PREDICT_VERSION",
    "__version__",
]
