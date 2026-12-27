# Technical Reference

This is the developer reference for P2Predict — CLI flags, Python API, JSON schema, data format, and internals. For an overview of what P2Predict does and why, see the [README](README.md).

---

## Data format

One row per part. One column is the target (price); the rest are the features the model learns from.

```csv
CPN,Weight,Region,Supplier,Size,Price
CP17-17921595,17,EU,supplier A,Standard,1.41
CP2-5580430,2,CN,supplier A,Small,0.18
CP30-19674030,30,SG,supplier A,Large,2.15
```

- **Column types are auto-detected.** Numeric → numerical features; text/boolean → categorical.
- **Target column** is whatever you pass with `--target` (CLI) or tell the agent. Doesn't have to be "Price" — `Cost`, `Revenue`, anything numeric works.
- **Identifier columns** (part numbers, SKUs) are auto-detected as high-variation and flagged.
- **Missing values:** target NAs → row dropped. Feature NAs → XGBoost handles natively; RF/Ridge impute (median for numeric, most-frequent for categorical).
- **Outliers:** Tukey IQR on target (`--outliers`) and features (`--feature-outliers`). Policies: `warn` (default), `drop`, `winsorize`, `keep`. Feature `drop` is row-level; `winsorize` is per-column.
- **Time-ordered data:** `--time-column DATE` enables chronological train/test split and `TimeSeriesSplit` CV.

See [`examples/example.csv`](examples/example.csv) for a working dataset.

---

## Install

```bash
pip install p2predict            # CLI, Python API and the MCP server for AI agents
```

Since v1.4.0 the MCP server is a core dependency. The old `p2predict[mcp]` extra still installs (it is now empty); quote it on a Mac, where zsh globs unquoted square brackets and fails with `no matches found`.

From a clone:

```bash
pip install -e ".[dev,mcp]"    # development with all extras
```

---

## MCP server

The primary interface. See [INSTALL.md](INSTALL.md) for client setup.

Entry point: `p2predict mcp --models-dir /path/to/models` (`p2predict-mcp` is the same server under its older name). Registries and the no-install route run it as `uvx p2predict mcp ...`.

`p2predict-mcp --print-config` emits a ready-to-paste client config for the running install — absolute command path (MCP clients don't inherit `PATH`) with JSON escaping handled, so it is also the reliable way for an agent to register the server on a user's machine.

All 15 tools are documented in [INSTALL.md](INSTALL.md#what-the-agent-can-do-mcp-tools). The server runs over stdio — no network, no data leaves disk. CPU-bound calls (predict, explain, train) run via `asyncio.to_thread()` to keep the event loop responsive.

**Only load `.model` files you trust.** A `.model` file is a joblib (pickle) archive, as for every scikit-learn and XGBoost model, and loading one can run code. Load models you trained yourself or received from someone you trust, never one from an unknown source. The server only reads `.model` files inside `--models-dir`: a `model_id` containing a path separator is rejected as `model_not_found`, and the target column name is made filename-safe when a trained model is saved.

Source: [`src/p2predict/mcp/server.py`](src/p2predict/mcp/server.py)

### The judgment layer

Every answer about a part starts with a `judgment`, computed in [`judgment.py`](src/p2predict/judgment.py), so the quality of the advice does not depend on the agent:

```json
{
  "judgment": {
    "decision": "negotiate",
    "say_to_user": "Your history points to about 14.70. Nine times in ten, a part like this costs between 12.40 and 17.30. Good for opening the conversation, not for fixing the price.",
    "next_step": "Open the conversation with it and ask what justifies a difference. Don't present it as the price.",
    "never_say": ["This part should cost exactly this much.", "The supplier is overcharging."],
    "because": ["the likely range is moderate"]
  }
}
```

| `decision` | The number may be used to | Given when |
|---|---|---|
| `benchmark` | set a target price | the part is like the history, the model is precise and even-handed, and the range is tight |
| `negotiate` | open a conversation | the range is moderate, or something about the part or model is not known |
| `compare_only` | compare options, not levels | the model runs high or low, there are too few parts to check it on, or a supplier or material that matters was seen on fewer than five parts |
| `get_quote` | nothing | the part is unlike the history, or the range is too wide |

Rules only ever lower a decision. The thresholds are judgment calls about how buyers use a number, not measured optima. They sit at the top of `judgment.py` and `quality.py`.

**Quotes.** `check_quote` compares the gap between a quote and its estimate with the model's own misses on parts it had not seen. If at most 5% of those parts were this far above their estimate, the quote is `unusually_high`; up to 25%, `high_side`. A 30% gap is therefore unusual for a precise model and ordinary for a rough one. A quote more than 20 times off is reported as a likely unit or currency mix-up. `find_overpriced` applies the same test to a whole file. Parts that were in the training file are compared with an estimate made without them.

**Your own price list.** A part whose specs the model was trained on is compared
with the estimate from the folds that never saw it (`priced_without_this_part`),
so a price cannot vouch for itself; `check_quote` and `find_overpriced` use the
same rule and so cannot disagree about the same part. `already_bought` counts the
rows whose specs *and* price are in the training file, which is what tells an RFQ
of familiar parts apart from the price list the model learned from. Models trained
with `--engine search` carry these estimates too, from a 5-fold refit, up to
20,000 rows; above that, and for models saved by earlier versions, the screening
summary says it cannot tell. Treat the result as a call list, not a full audit: a
file checked against a model trained on it still hides many overpriced parts.

**What is refused or left out.** A part with a missing spec that matters gets no
likely range and no verdict on a quote: the range was measured on complete parts.
Rows priced at zero or less are left out of training and listed, because that
usually means the price isn't known (`--log-target off` keeps them, for targets
such as a margin). Dates like `03/04/2024` are read only if another row shows
which part is the day. Repeat purchases of one part count once when a model
checks itself and when it counts how well it knows a supplier. With *n* checked
parts a range can promise at most *n*/(*n*+1), so a 99% range on 20 parts is
reported as what it is, 95%.

**Known optimism.** Automatic spec selection looks at every price before the
model checks itself. On files with few parts and many columns the reported error
can look better than it is (up to about a sixth in our tests). Naming the specs
yourself avoids it.

**Careless callers.** `model_id` can be left out when there is one model. Spec names match regardless of case, spaces and underscores. A missing spec comes back as a question to ask the user, a wrong model name as the list of real ones, and an ambiguous price such as `1,234` is refused. Tools never overwrite a file.

---

## CLI reference

Both commands ship full `--help` (`p2predict-train --help`, `p2predict --help`), which is the always-current source of truth for flags and defaults. The tables below mirror it.

### Train

```bash
p2predict-train --input examples/example.csv --target Price
```

Auto-mode trains the [blend](#engines), checks it on every part, and saves the model. It picks up to `--max-features` spec columns itself, never choosing target-leakage columns, ID-like text columns (part numbers, descriptions) or single-value columns, and says what it left out. The MCP `train` and `propose_training_plan` tools use the same rules, so a CSV gets the same specs on every surface. Columns you name with `-tf` are used as given, except single-value ones, which are left out with a note; a leaky `-tf` column aborts unless you pass `--allow-leaky-features`.

| Flag | Description |
|---|---|
| `--input`, `-i` | Path to CSV |
| `--target`, `-t` | Column to predict |
| `--expert`, `-x` | Expert mode — control algorithm and HPO |
| `--algorithm`, `-a` | Algorithm in expert mode: `ridge`, `xgboost`, `random_forest` |
| `--interactive`, `-c` | Guided interactive mode |
| `--verbose`, `-v` | Verbose progress output |
| `--training_features`, `-tf` | Comma-separated features to use |
| `--engine` | Auto mode: `auto` (default), `blend` or `search`. See [Engines](#engines) |
| `--max-features` | Most specs auto mode picks by itself (default 10 for the blend, 6 for the search) |
| `--allow-leaky-features` | Train on a `-tf` column that looks like target leakage (otherwise aborts) |
| `--budget`, `-b` | HPO budget: `fast` (default) or `thorough` |
| `--tune / --no-tune` | Expert mode: run hyperparameter tuning |
| `--outliers` | Target outlier policy: `warn`, `drop`, `winsorize`, `keep` |
| `--feature-outliers` | Feature outlier policy (same options) |
| `--time-column` | Date column → chronological split + TimeSeriesSplit CV |
| `--log-target` | `auto` (default), `on`, or `off` — override the skew-based log-target rule |
| `--report PATH` | Write the model-quality PDF report |
| `--json` | Structured JSON output |

Examples:

```bash
# Interactive guided mode
p2predict-train --interactive

# Thorough HPO search
p2predict-train --input data/parts.csv --target Price --budget thorough

# Expert mode: tuned XGBoost on specific features
p2predict-train --expert --input examples/example.csv \
  --algorithm xgboost --target Price \
  --training_features Weight,Size,Region --tune --budget fast

# With PDF report and JSON output
p2predict-train --input data/parts.csv --target Price \
  --report model_report.pdf --json
```

### Predict

```bash
p2predict -m MODEL_PATH [-p PREDICT_USING] [-i PREDICT_FILE]
```

| Flag | Description |
|---|---|
| `-m, --model` | Path to `.model` file |
| `-p, --predict_using` | Inline features: `"Weight:15,Region:EU"` |
| `-i, --predict_file` | CSV of parts to price. The result is saved next to it as `<name>_priced.csv`; the input file is never changed |
| `--explain` | Per-feature SHAP attribution |
| `--interval N` | Likely range at N% coverage |
| `--whatif "F:V,..."` | Counterfactual comparison |
| `--quote PRICE` | With `-p`: is this supplier price fair? |
| `--volume N` | With `--quote`: pieces a year, to show the gap in money |
| `--screen COLUMN` | With `-i`: which prices in this column are too high for their specs? The input file stays as it is |
| `--id-column`, `--volume-column` | With `--screen`: part number, and pieces a year to rank by money |
| `-o, --output FILE` | With `-i`: the new CSV to save to |
| `--json` | Structured JSON output |

Every `-p` prediction also prints what the number is good for (`judgment` in the JSON).

Examples:

```bash
# Point prediction
p2predict -m models/my_model.model -p "Weight:25,Region:EU,Size:Standard"

# With likely range and SHAP explanation
p2predict -m models/my_model.model \
  -p "Weight:25,Region:EU,Size:Standard" \
  --interval 90 --explain

# What-if: sourcing from CN instead of EU
p2predict -m models/my_model.model \
  -p "Weight:25,Region:EU,Size:Standard" \
  --whatif "Region:CN" --interval 90

# Is this quote fair?
p2predict -m models/my_model.model \
  -p "Weight:25,Region:EU,Size:Standard" --quote 2.40 --volume 20000

# Which lines of this RFQ deserve a call?
p2predict -m models/my_model.model -i rfq.csv \
  --screen Quote --id-column PartNo -o rfq_checked.csv

# Price a whole CSV: writes rfq_lines_priced.csv
p2predict -m models/my_model.model -i rfq_lines.csv --interval 90
```

---

## Engines

| | `blend` (default) | `search` |
|---|---|---|
| What it is | A weighted average of a ridge regression on log specs, extremely randomised trees and XGBoost, all predicting the log of the price. The weights are learned from out-of-fold estimates and add up to 1 | The best of Ridge, Random Forest and XGBoost after a cross-validated parameter search |
| Trained on | every part | 80% of the parts |
| Checked on | every part, each priced by models that never saw its specs (5 folds, 10 with `--budget thorough`) | the other 20% |
| Specs picked automatically | up to 10 | up to 6 |

`auto` uses the blend unless one of these holds: a `--time-column` is given (the blend does not split by date), a price is zero or negative, `--log-target off`, fewer than 20 parts, or more than 40,000 parts, beyond the largest file it was tested on. Above 3,000 parts it uses fewer, coarser forest trees and deeper boosting, which keeps model files small (2–13 MB in the tests). Naming one algorithm (`--expert -a ridge`) works as before.

**Two accuracy figures.** Many price files contain the same specs several times. A model tested on a part whose twin it was trained on looks better than it is on a new part, so the blend keeps identical specs in one fold. When 5% or more of the rows are repeats, the quality report gives both figures: for new parts and for specs already bought.

**Explanations** stay exact. Shapley values add up across a weighted sum of models, so the blend's breakdown is the same weighted sum of its members' breakdowns.

Measurements, limits and how to reproduce them: [research/blend_engine.md](research/blend_engine.md).

---

## Python API

```python
import p2predict

# A CSV path or a DataFrame. Specs are picked for you unless you pass features=[...]
model = p2predict.train("purchases.csv", target="Price")
print(model.quality()["assessment"]["headline"])

part = {"Weight": 15, "Region": "EU", "Supplier": "A", "Size": "Standard"}
answer = model.estimate(part)                  # estimate, low, high, in_domain, judgment
print(answer["judgment"]["say_to_user"])

model.check_quote(part, quote=14.20, annual_volume=5000)
model.judge_what_if(part, {"Supplier": "B"})   # with its judgment
model.explain(part).multiplicative_factors     # what each spec does to the price
model.similar_purchases(part)                  # real purchases, from the training file

table, summary = model.find_overpriced("rfq.csv", price_column="Quote", id_column="PartNo")

model.save("models/parts.model")
model = p2predict.PriceModel.load("models/parts.model")
```

`predict` and `predict_interval` take a dict, a list of dicts or a DataFrame, for plain numbers at any coverage. `.model` files are the same on every surface, and files saved by earlier versions
load. A model file holds the prices it was checked against, a sample of up to 100
parts' specs and how often each category appeared — enough to reconstruct much of
a price list, so treat a shared model file the way you treat the spend data it
came from.

The building blocks (`auto_train`, `start_training`, `explain`, `predict_interval`, `what_if`, `load_model`) are still exported and work on fitted scikit-learn pipelines.

See [`examples/python_api.py`](examples/python_api.py) for an end-to-end walkthrough.

The public API surface is `from p2predict import ...`. Submodule paths (`p2predict.training`, `p2predict.intervals`) are stable but lower-level.

---

## JSON output

Both CLIs accept `--json` — suppresses all Rich output and emits a single JSON document on stdout. Schema documented in [`src/p2predict/json_output.py`](src/p2predict/json_output.py), versioned via `schema_version`.

```bash
p2predict -m my_model.model \
  -p "Weight:15,Region:EU,Supplier:A,Size:Standard" \
  --interval 90 --explain --whatif "Region:CN" \
  --json | jq '.'
```

```json
{
  "schema_version": "1.0",
  "command": "predict",
  "model": {
    "path": "my_model.model",
    "algorithm": "random_forest",
    "target": "Price",
    "version": "v0.9",
    "log_target": false,
    "features": ["Weight", "Region", "Supplier", "Size"]
  },
  "mode": "inline",
  "predictions": [
    {"input": {"Weight": "15", "Region": "EU", "Supplier": "A", "Size": "Standard"},
     "prediction": 1.318}
  ],
  "interval": {
    "coverage": 0.90,
    "per_row": [{"low": 1.04, "prediction": 1.318, "high": 1.59,
                 "band": "predicted 0.80 to 2.10"}],
    "soft_warning": null
  },
  "explanation": [
    {
      "baseline": 1.35,
      "prediction": 1.318,
      "log_target": false,
      "contributions": [
        {"feature": "Weight", "value": -0.059},
        {"feature": "Region", "value": 0.030}
      ],
      "multiplicative_factors": null,
      "dollar_attribution": null,
      "residual": 0.0
    }
  ],
  "whatif": {
    "changes": {"Region": {"from": "EU", "to": "CN"}},
    "base_prediction": 1.318,
    "counterfactual_prediction": 1.250,
    "delta": -0.068,
    "delta_pct": -5.2,
    "changed_contributions": [{"feature": "Region", "value": -0.068}],
    "interaction_contribution": -0.012,
    "interaction_is_material": false,
    "base_interval": {"low": 1.04, "high": 1.59},
    "cf_interval": {"low": 0.97, "high": 1.52}
  }
}
```

Key points:

- **Stable, versioned schema.** Tests in [`tests/test_json_output.py`](tests/test_json_output.py) lock in top-level keys. New fields don't bump the version; renames/removals do.
- **stdout is exclusively JSON.** No banners, spinners, or Rich formatting.
- **Errors are JSON too.** `{"error": {"code": "...", "message": "..."}}` on stdout, exit code 1.
- **`--json` composes** with `--interval`, `--explain`, `--whatif`. Each adds its block.
- **Each interval row carries a `band`** — the price range it was calibrated on, or `null` for global width.
- **Interactive mode is incompatible** with `--json` — errors cleanly instead of prompting.

- **`judgment`** comes with every `-p` prediction, `whatif_judgment` with `--whatif`, `quote` with `--quote` and `screening` with `--screen`.

Train CLI JSON shape (`cv_scores`, `blend_weights`, `assessment`, `evaluation`, `feature_importances`, `model_path`, etc.) documented at the top of [`src/p2predict/json_output.py`](src/p2predict/json_output.py).

---

## Features (detailed)

### Benchmarking / prediction
- Point predictions for single parts or entire CSVs
- **Likely-range intervals** — conformal, calibrated on parts the model had not seen. For the blend these are out-of-fold estimates of every part (cross-conformal), whose coverage is approximate rather than guaranteed. On larger datasets, **banded by predicted price** (Mondrian conformal): widths track where the model is good, and the 90% coverage holds within each band, not just overall. The guarantee assumes future rows resemble the holdout; time-ordered data usually does not, and coverage can fall short
- **Per-prediction explanations** — exact SHAP (TreeExplainer / LinearExplainer). Additive decomposition `baseline + Σ contributions = prediction`, or multiplicative factors for log-target models
- **What-if analysis** — base vs counterfactual with dollar/percent delta and per-feature SHAP decomposition. Composes with intervals
- Robust to unseen categorical values at prediction time

### Model training
- **[Two engines](#engines)**: a blend by default, or cross-validated selection across Ridge, Random Forest and XGBoost via `HalvingRandomSearchCV`
- **Automatic log-target transform** for skewed positive targets (overridable with `--log-target`)
- **Outlier handling** on target and features (Tukey IQR), four policies each
- **Time-aware CV** via `--time-column`
- Auto-detection of predictive features (RF baseline) and low-information features. Auto-mode never selects target-leakage, ID-like text (>90% unique) or single-value columns; the same rule applies on the CLI and the MCP tools (`find_auto_exclusions`)
- `TargetEncoder` for tree categoricals; `OneHotEncoder + StandardScaler` for linear
- Expert mode with algorithm selection and HPO control
- Model-quality PDF report (`--report`)
- Evaluation: R², MAE, RMSE, residual-bias check

---

## Dependencies

Core: click, joblib, numpy, pandas, scipy, scikit-learn (≥ 1.5), xgboost, shap, rich, halo, questionary, matplotlib, seaborn.

MCP extra: [Anthropic MCP SDK](https://modelcontextprotocol.io) (`mcp >= 1.0`).

## Running the tests

```bash
pip install -e ".[dev,mcp]"
pytest tests/
```

CI runs on every push to `main` and on PRs. MCP tests skip gracefully without the `mcp` extra.
