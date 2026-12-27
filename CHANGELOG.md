# Changelog

All notable changes to P2Predict are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- **Training now uses a blend of three models by default.** It averages a price formula, extremely randomised trees and XGBoost, with weights learned on your data, instead of crowning one algorithm. It trains on every part instead of 80% of them, and checks itself on every part instead of the other 20%. On seven public price lists it was more accurate on average on every one, by 2–17% (9% overall), and its likely ranges hold closer to their promise; figures, the worst single run and the limits are in [`research/blend_engine.md`](research/blend_engine.md). The original engine is one switch away (`--engine search`, or `algorithm="search"`) and still runs by itself for `--time-column`, prices at or below zero, `--log-target off`, fewer than 20 or more than 40,000 parts. **Between 3,000 and 40,000 parts** the blend uses coarser trees: on eight public price lists it was more accurate than the original engine in all 48 comparisons (9% less error on average), trained 2–9 times faster, and made model files of 2–13 MB. Existing models keep working unchanged.
- **Accuracy is reported for parts that are new to the model.** Rows with identical specs are kept together when the blend checks itself. A file with many repeat purchases can therefore show a larger error than before: the old figure was partly measured on parts the model had already seen. When 5% or more of the rows are repeats, both figures are shown.
- **A model that is usually more than 15% off is no longer called "trustworthy"**, however high its R². It reads "usable", and price bands and the overall verdict can no longer contradict each other.
- **Automatic selection keeps up to 10 specs for the blend** (6 for the original engine, as before).
- **`predict_batch` and `predict_from_csv` show the first 50 rows.** For the rest, pass `output_path`.
- **`examples/python_api.py` and the documented Python API now match what the package does.** The old package description showed calls that did not exist.

### Added
- **A judgment on every answer about a part**, over MCP, in the CLI and in Python: what the number may be used for (`benchmark`, `negotiate`, `compare_only`, `get_quote`), a sentence to repeat, the next step, and the claims it does not support. The rules are in the package, so a small model gives the same advice as a large one.
- **`check_quote`** (CLI: `--quote`): is this supplier's price fair? The gap is compared with the model's own misses on unseen parts. Likely unit and currency mix-ups are named as such.
- **`find_overpriced`** (CLI: `--screen`): which prices in a file deserve a call, most money first, with the number chance alone would flag.
- **`find_similar_purchases`**: real purchases to back up an estimate.
- **`p2predict.train` and `p2predict.PriceModel`**, a Python API that covers training, estimates, quotes, what-ifs, screening and saving.
- **`predict_from_csv(output_path=...)`** saves every row to a new CSV.
- **A supplier or material seen on fewer than five parts is pointed out.** A what-if resting on a single purchase used to be called solid.

### Fixed
- **A quote for a part you have bought before is no longer compared with a model that learned that part's price.** `check_quote` and `find_overpriced` both use the estimate from the folds that never saw the part, so they also agree about the same part, which they did not before.
- **An RFQ of parts you already buy is no longer reported as your own price list.** The two are told apart by price as well as specs, so "about N would be by chance" comes back where it belongs.
- **Screening works on models trained with `--engine search`.** They now carry out-of-fold estimates too (up to 20,000 rows, and not with a time column), so a part's own price no longer sets its estimate. This helps tree models most and Ridge little. Screening a model's own training file still misses many overpriced parts: with 10 of 200 synthetic parts raised by 60%, the blend flagged 5–6 and `search` 2–5. Models saved by earlier versions have no such estimates, and the summary says so.
- **A spec named in another alphabet is no longer matched to the wrong column.** Name matching kept only `a-z0-9`, so `重量` became an empty key that matched whatever arrived next, and `Tol+` and `Tol-` both answered to `tol`. An ambiguous name is now reported as unknown.
- **A model can no longer be checked on parts whose twins it was trained on.** With fewer distinct specs than folds, the blend fell back to plain row folds and still reported "every part was priced by models that had never seen its specs"; such a model called itself trustworthy at 2% error where the real error on a new part was 54%.
- **A quote is no longer judged when a spec the model prices on was left out.** The estimate is then an average over every value that spec could have had, which made a fair price look unusual.
- **A quote is judged against parts priced like it**, in the same price band the likely range uses, so a quote outside its own range is no longer called "normal" because cheaper parts scatter more.
- **A negative estimate** (an additive model on a cheap part) no longer produces sentences like "1/-7 of the -21.84 your history points to": it asks for a quote.
- **"nan" no longer appears in a sentence meant to be repeated**, and a spec with no value is left out of the drivers and of the questions for the supplier.
- **`explain` no longer states a price the part's own judgment forbids.**
- **`find_similar_purchases` no longer prints the model's price for a part the model can't price.**
- **A what-if between two prices that may not be used is a comparison at most.**
- **A spec column of int16, nullable `Int64`, `string` or `category`** reaches the model instead of being silently dropped; a date column passed as a spec is refused with the reason.
- **The price being predicted can't also be a spec** — that model looked perfect and knew nothing.
- **`--quote` and `--volume` refuse `nan` and `inf`**, `--screen` with `-p` or `--explain` is refused instead of ignored, `-o` into a missing folder is reported, and every input error reaches `--json` as a JSON document instead of a traceback.
- **A quote written as "1.5k", "12 cents" or "12.4 per thousand" is refused** rather than read as 1.50, 12.00 and 12.40. A currency symbol or code is still fine.
- **A half-empty spec column no longer drops rows from the screening of your own price list.**
- **A price or volume column that isn't numbers names the column**, instead of reporting that none of the parts could be judged, or silently losing the ranking by money.
- **Very small files no longer crash training.** With few parts, the original search could compare its candidates on a single part, where the score is undefined. It now compares them on every part. Below that it says there are too few parts, how many it found, and how many to bring.
- **A file that isn't a P2Predict model, or is damaged, is named in a clear error** in the CLI (`unreadable_model`), Python (`ValueError`) and the MCP tools, instead of a traceback.
- **An infinite spec value is refused by name** instead of surfacing scikit-learn's own complaint.

### Fixed after an independent review of this version
- **Pricing a CSV from the command line no longer touches your file.** `p2predict -i rfq.csv` now writes `rfq_priced.csv` (or the file named with `-o`). It used to rewrite the input, and damaged it: part number `000123` became `123` and `1E5` became `100000.0`. This was already so in v1.4.0. Every cell is now copied as typed, a column you already have is never replaced, and each row gets a `decision` and a `note`. **Scripts that read the prices from the input file must read the new one**, where the column is called `<target>_predicted`.
- **A part with a missing spec that matters gets no likely range and no verdict on a quote.** With the main spec missing, a "nine in ten" range held for one part in five.
- **Repeat purchases of one part no longer count as many parts**, neither for how well a supplier is known nor in the checks behind accuracy and ranges. A file with many repeats can show wider ranges than before.
- **`predict` and `check_quote` no longer contradict each other** about a part you have bought before: when your own purchases and similar parts disagree, both figures are given.
- **Prices of zero or less are left out of training and listed**, instead of being learned from.
- **Ambiguous dates are refused** instead of being read month first.
- **A range reports the coverage it can support.** With 20 parts, 90% and 99% ranges were the same range.
- **`find_overpriced`** keeps a part with an unreadable volume visible instead of treating it as zero, recognises a whole file that is off the same way (currency, unit or old prices), asks when there are two price columns, and keeps leading zeros in part numbers.
- **A quote written as `40¢`, `40%`, `~40` or `40 pcs` is refused**; a stated currency is repeated back with a note that nothing was converted.
- **A CSV row longer than its header is refused** instead of shifting every column. `1,200` in a price or volume column is read as 1200.
- **Specs that most parts don't have (no holes, no options) are no longer erased** by `--feature-outliers winsorize`, and a single zero in a size column no longer distorts the price formula.
- **A column whose name starts like another's gets its own credit** in explanations.
- **In small files, the main spec is less often mistaken for a copy of the price.**
- **Columns with thousands of different values train faster**, and long value lists are shortened in agent replies.
- **Every `--json` error is JSON**, including mistyped options. Names with `[`, `$` or `:` no longer break the output, the report or the model's file name, and output through a Windows pipe no longer crashes.
- **Text cells that a spreadsheet would run as a formula** get an apostrophe in the files `--screen` and `find_overpriced` create.

### Improved for small and local models
- The server instructions are a short table of which tool answers which question. `model_id` can be left out when there is one model, spec names match regardless of case and spacing, a missing spec comes back as a question for the user, and errors say what to do next.

### Fixed
- **The same spec gets the same price however it is spelled.** JSON `true` against a CSV's `True`, `8` against `8.0`, or "texas instruments" against "Texas Instruments" did not match the trained category, so the part was priced as an average one and could still be reported as in range. Values are now matched to the trained category first. A number with a unit ("20 pins") was silently treated as blank; it is now refused with a clear message, or flagged `unknown` when it sits in one row of a file.
- **`what_if` no longer vouches for a supplier or a value the model has never seen.** It now returns the same `in_domain` block as `predict`, and that caps its verdict.
- **Batch prediction in the CLI no longer replaces the prices in your file.** Estimates go to `<target>_predicted`, and a failed write leaves no half-written file.
- **An empty or malformed CSV no longer shuts down the MCP server.** The shared CSV loader exited the process, which is right for the CLI and fatal for a server: `train` and `propose_training_plan` never answered and every later call failed. They now return an error.
- **"NA" (North America) and "None" (as in no coating) are kept as values in text columns.** pandas reads both as missing by default, so North American parts lost their region in training and were priced as something else. They still count as missing in number and true/false columns; blanks, `N/A`, `null` and `nan` are missing everywhere. Retrain a model whose data uses these values to benefit; until then it prices those parts as it did before.
- **A part with a blank spec is no longer reported as "looks like the ones the model was built on".** The `in_domain` block now has the status `unknown`, lists the gaps in a new `missing` field, and says the model filled them in.
- **`predict_from_csv` works on files with true/false columns**, and blank cells come back as `null` instead of a bare `NaN`, which is not valid JSON. Same for the CLI's `--json`.
- **Two models trained within the same second no longer overwrite each other.**
- **A model deleted or replaced on disk is no longer served from memory** by a running MCP server.

### Security
- **`generate_report` can no longer overwrite the user's files.** `output_path` must end in `.pdf` and must not exist yet. The default path next to the model can still be regenerated.

### Added
- **Semicolon and tab separated CSVs, decimal commas, thousands separators, gzip and Windows encodings are read automatically**, for training and batch prediction, in the CLI and over MCP. The CLI writes batch results in the format the file came in. A file where `1.250` could mean either 1250 or 1.25 is refused rather than guessed at.

### Performance
- **Auto training is faster on files of up to 5,000 rows, for the same models**: on a 4-core machine about 7.5 s to 5–6 s at 200 rows and 10 s to 9 s at 3,000. Candidates were each starting a thread per core inside a search that already used every core. Larger files train as before.
- **`list_models` reads each model file once** instead of re-reading all but the last five on every call.

### Fixed earlier in this cycle
- **`what_if` no longer calls well-sampled findings "close to a guess".** A changed spec with a small share of overall importance was always labelled `quote` ("barely represented in this data … get a quote"), even when thousands of parts carried each value. Importance share measures how much a spec moves price across the catalogue, not how much data stands behind a comparison, so it broke whenever one spec dominates (vCPU count on cloud server prices). A low-importance change is now `quote` only when the compared values are actually rare in the model's training sample; on common values it is `caution` (`weak_signal_well_sampled`): the direction is solid, the size a guide. The `moderate` message also stopped claiming a spec is "moderately represented". See `research/whatif_reliability_flag.md`.
- **`what_if` on a true/false spec no longer crashes the MCP tool** with `Object of type bool is not JSON serializable`. The from/to values are now converted from NumPy scalars before serialisation.

## [v1.4.0] — 2026-12

### Changed
- **The MCP server is now part of the core install, and `p2predict mcp` starts it.** `mcp` moved from the `[mcp]` extra into the main dependencies, so `pip install p2predict` is enough, and `uvx p2predict mcp --models-dir DIR` runs the server with no Python install. MCP registries launch PyPI servers as `uvx <package> ...`, so this is also what lets P2Predict's entry in the official MCP registry carry a working install command. Nothing existing breaks: `pip install "p2predict[mcp]"` still works (the extra is kept, now empty), `p2predict-mcp` is still the same server, and every other `p2predict` argument reaches the prediction CLI exactly as before. Starting the server does not load the interactive CLI, and the CLI does not load the MCP SDK.

### Fixed
- **`--models-dir` now expands `~`.** MCP clients start the server without a shell, so a `~/P2Predict/models` in a client config or registry entry used to reach P2Predict literally and become a folder named `~` inside whatever directory the client started in. It now resolves to the home folder.
- **`uv.lock` resolved numba 0.53 / llvmlite 0.36, which only install on Python before 3.10,** so `uv sync` failed on every supported Python. A `[tool.uv]` constraint (`numba>=0.60`) fixes the lock; it does not change the published dependencies, and pip and `uvx` installs were never affected.

## [v1.3.0] — 2026-11

### Changed
- **Python 3.10 is no longer supported; the minimum is now 3.11 (`requires-python = ">=3.11,<3.15"`).** Python 3.10 stopped getting security fixes in October 2026, and Pillow (pulled in by matplotlib for charts) fixed a batch of security advisories only in 13.0.0, which needs Python 3.11 or newer, so a 3.10 install was stuck on an affected Pillow. P2Predict never opens image files itself, so the practical exposure was low. Users on 3.10 keep getting v1.2.1 from pip; upgrading Python to 3.11–3.14 picks up this release. The install smoke test and training workflow now use 3.11 as the floor, and `INSTALL.md` says 3.11 to 3.14. No API or behaviour change, and models remain interchangeable across supported Pythons.

## [v1.2.1] — 2026-11

### Fixed
- **MCP `train` and `propose_training_plan` now check only the specs the model trains on for outliers.** The feature-outlier report and `feature_outlier_policy` covered every numeric column except the price, including target-leakage, ID-like and unselected columns. A spike in a column the model never sees could be reported to the user and, under `feature_outlier_policy="drop"`, remove rows from training. Specs are now chosen first and only the chosen numeric specs are checked. Under `winsorize` or `drop`, MCP auto-selection now ranks features on the data as loaded rather than the capped copy, so the picked specs can differ slightly from v1.2.0; the CLI is unchanged.
- **`p2predict-train` no longer floods the console with a scikit-learn `FutureWarning`.** scikit-learn 1.9 deprecated `TargetEncoder.random_state`, which P2Predict used to seed the encoder's folds, and warned on every fit (99 times in one ordinary training run). The seed now goes through the form 1.9 expects; older scikit-learn keeps the old path. Encodings and trained models are unchanged. Without this, training tree models would have failed outright once scikit-learn 1.11 removes the argument.

### Added
- **MCP `train` and `propose_training_plan` report price outliers.** A new `price_outliers` block gives the count, the bounds and the policy applied, and under the default `outlier_policy="warn"` a plain-language line in `warnings` tells the user how many prices sit far outside the rest. `propose_training_plan` gains a `warnings` list for it. Both are additive.

## [v1.2.0] — 2026-10

### Security
- **The MCP server can no longer be pointed at a model file outside its models folder.** A `model_id` is turned into `<models-dir>/<model_id>.model`, and `.model` files are pickles, so an id such as `../../elsewhere/x` could load, and run, a file from anywhere on disk. Ids containing a path separator, or resolving outside `--models-dir`, are now refused as `model_not_found`. Training also put the CSV's target column name into the saved file name unescaped; separators in it are now replaced with `_`, so a model can never be written outside the folder. Exploiting either needed a hostile caller or a hostile CSV header, so the practical risk was low. Existing model ids are unchanged. `TECHNICAL.md` now also says to load `.model` files only from sources you trust.

### Fixed
- **Headless auto-mode no longer trains on part numbers.** `p2predict-train` flagged a text column with almost every row unique (a part number, a description) as "High variation (potentially noisy)", then used it anyway: without `--interactive`, only single-value columns were dropped. On small files the `--max-features` cap (default 6) never cut anything, so the ID went straight into the model. Following the README on `examples/example.csv` did exactly this. The saved model then required a `CPN` value at predict time, and `p2predict -p ...` crashed with a raw traceback, even under `--json`. Models trained in auto-mode on a CSV with an ID column should be retrained; models trained with explicit features are unaffected.
- **A single-value column named in `-tf` or MCP `features` no longer fails with "not in CSV".** The column is in the CSV; it was silently dropped earlier for having one value in every row. It is now left out with a note, and training continues.

### Changed
- **`requirements.txt` now installs from `pyproject.toml` (`.[mcp]`).** It had drifted to v0.4-era pins (numpy 1.24, xgboost 1.7, `shap<0.50`) and one unpinned line, so it no longer matched what `pip install p2predict[mcp]` gives a customer. Packaging is unaffected.
- **Feature choice now follows one set of rules on every training path.** The CLI (auto, expert and `-tf`) and the MCP `train` and `propose_training_plan` tools all go through `choose_training_features`. Before, the same CSV could get different specs on each path: `propose_training_plan` skipped ID columns but `train` did not, and the CLI screened neither IDs nor leakage.
  - **Auto-selection** leaves out target-leakage columns, ID-like text columns and single-value columns, and says why (`warnings`, plus a new additive `excluded_features` list in the CLI's `--json`). Numeric columns that vary a lot stay selectable, since a spec like capacitance can legitimately span orders of magnitude.
  - **Named features** are used as given, including ID-like ones. A named column that looks like target leakage now stops CLI training (`target_leakage` error) as it already did in MCP `train`. Pass `--allow-leaky-features` (CLI) or `allow_leaky_features=true` (MCP) to train on it anyway. **This can break a script that relied on `-tf` with a leaky column.**
  - **`propose_training_plan` takes `outlier_policy` and `feature_outlier_policy`** and prepares the data exactly as `train` does, so the plan's specs match what `train` picks with the same arguments. Before, the plan always read the raw file.
  - **Interactive mode** offers the same columns auto-mode would leave out, pre-ticked with the reason, so accepting the defaults gives the headless result. Expert mode's feature list marks those columns as not recommended.
  - If nothing usable is left, training stops with `no_usable_features` instead of training on nothing.

## [v1.1.1] — 2026-09

### Fixed
- **Training could lose the finished model on a fresh install.** `p2predict-train`'s default save path is `models/{algorithm}_{target}_{timestamp}.model`, but nothing created that directory — a clean checkout or a first run with no `models/` folder yet hit an uncaught `FileNotFoundError` from `joblib.dump` right after training completed, discarding the in-memory model with no way to recover it short of retraining. Under `--json` this also broke the JSON-only stdout contract agent/MCP callers rely on. `SaveModel` now creates the target's parent directory first.
- **`winsorize` feature capping now applies when predicting, not only when training.** `--feature-outliers winsorize` (CLI) and `feature_outlier_policy="winsorize"` (MCP) capped each numeric column in the CSV before training, but the caps were never saved with the model. Every prediction used raw values, so any spec beyond its training cap went straight into the model. Tree models barely notice, but a linear model extrapolates without limit. In a synthetic test where true prices top out near 25, a Ridge model priced a far-out part at **634,843**. On an external time-series study the same setting drove out-of-sample R² to **−17.5**. The caps were also computed on all rows before the train/holdout split, so the holdout had been capped too and the quality metrics hid the problem.
  - The caps now live inside the saved pipeline, as a clipping step at the front of numeric preprocessing (`FeatureClipper`). They are learned from the training rows only (per fold during cross-validation) and applied on every predict path: CLI, MCP, and direct `model.predict` calls from the Python API. Explanations, likely ranges and what-if work unchanged.
  - Holdout metrics for winsorized models are now scored on uncapped rows, so they can read worse than before. The new numbers are the accurate ones.
  - The rescue measured in `research/feature_outlier_visibility.md` still holds: with one absurd cell, `winsorize` still keeps Ridge in `auto_train`'s selection (holdout MAE 1.48, versus 3.70 without capping).
  - **Models trained with `winsorize` before v1.1.1 still predict on raw values. Retrain them.** Models trained with any other policy are unaffected.
  - Feature diagnostics and auto feature ranking still run on the capped copy, so the selected features don't change.

### Changed
- **Likely-range wording no longer overstates the guarantee, and `--time-column` training now warns about it.** The `intervals` docstring and `TECHNICAL.md` described coverage as "mathematically guaranteed". It holds on average, and only when new rows resemble the holdout. Time-ordered data usually breaks that: in the same study, nominal 80% ranges covered 75% of days and 41% of the worst 10%. `p2predict-train --time-column` now prints a warning, and `--json` output gains an additive top-level `warnings` list that carries it.
- **`p2predict train` now points to `p2predict-train`.** Previously it failed with a generic usage error.

### Added
- **The agent is now told when a feature column will quietly cost you the better model.** `p2predict-train` has always printed the feature-outlier summary. The agent path never showed it: `propose_training_plan` did not inspect feature magnitude at all, and `train` computed the summary and bound it to `_`. Since the MCP server is the primary interface and the CLI is a developer surface, that warning reached almost nobody — which is the answer to why agents driving P2Predict never set `feature_outlier_policy` and leaned entirely on `auto_train`. They were not ignoring the control; they had no evidence it was needed.
  - **What it hides.** One absurd cell in one numeric column — a unit mix-up, a weight typed with three extra digits — sends Ridge's cross-validated R² to **−4.6e53** and removes it from `auto_train`'s selection entirely. On data where price is *generated* as a linear function of the specs, so Ridge is the correct answer, the delivered alternative is **2.4× worse** on holdout (MAE 1.49 → 3.64) and nothing anywhere says why. This is not a defect in the preprocessing: the linear path imputes and scales correctly. `StandardScaler` fits on the training fold, a validation-fold row carrying a value orders of magnitude larger earns an astronomical z-score, the linear model extrapolates from it, and selection-by-CV-R² then disqualifies Ridge permanently on the strength of one unrecoverable fold.
  - **No new capability was needed.** The existing `feature_outlier_policy` already fixes it completely — `drop` and `winsorize` both restore the correct model and the original error. The whole gap was that nobody was told.
  - **The alarm keys on magnitude, not on the outlier count, because the obvious version does not work.** Plain Tukey IQR flags **20–25%** of rows on the 50–300-part datasets P2Predict is built for (25.0% on the fastener sample, 20.0% on the battery-IC sample). Surfacing that produces an alarm nobody reads. An IQR-based z-threshold was tried next and also failed: it reported infinity for any near-constant column, and it did not transfer — `threads_per_inch` in the fastener sample sits at z=502, past the boundary where the synthetic case collapses, and is genuinely unaffected in practice.
  - **What shipped is `max|x| / median(|x|)` over non-zero values**, immune to the zero-IQR case, with `EXTREME_MAGNITUDE_RATIO = 1e6`. The threshold is set from data: the highest ratio in any checked-in case-study column is **168** (`threads_per_inch`, which contains a real 4040 where the bulk is 10–32), and the RDKit descriptor that surfaced this sits at **6.4e29**. It is silent on all five case-study samples, with roughly 5,900× of headroom.
  - **Where it appears.** `propose_training_plan` inspects the specs it would actually train on and appends a plain-language question to `questions_for_the_user`, so the decision reaches the user at the point the agent already stops for confirmation. `train` returns a `feature_data_quality` block and names the column and the fixing policy in `warnings`. Both also return the ordinary per-column IQR counts as structured context rather than as an alarm.
  - **The default is unchanged.** `feature_outlier_policy` stays `warn`. Switching it to `winsorize` would fix the measured case silently, but it would also mutate a user's data without asking, which is not what this tool does. Surfacing is reversible; a changed default is a behaviour change on every existing workflow.
  - **Additive.** Two response blocks and one extra question; no model-format change, no retrain, no change to any prediction, interval or attribution. Rationale, both rejected designs and the kill criteria: `research/feature_outlier_visibility.md`, reproducible via `research/feature_outlier_visibility.py`. Surfaced by the external benchmark in `evals/`.

## [v1.1.0] — 2026-09

> **Heads-up for existing users: model verdicts will change.** Models previously
> stamped `unreliable` may now read `trustworthy` — the old gate was measuring
> how much data you had rather than how far the model leaned — and models built
> on a small catalog now carry a stated blind spot alongside a positive verdict.
> Predictions, likely-ranges and explanations are byte-identical; only what
> P2Predict *says about* them has changed. No retrain is needed. Newly trained
> models do gain one extra metadata field (`feature_domain`) — an additive
> change, compatible in both directions; see *Model file format* below.


### Added
- **The predict path now notices a part the model has never seen.** Every answer P2Predict ships was auditable — the attribution decomposes, the interval has a coverage proof, the what-if delta sums — but all three audit *how good* an answer is, and none asked the question that comes first: **was this part answerable at all?** Ask any model for a part outside the data it was built on and you got a confident number, a likely-range, and a reliability verdict, with nothing anywhere in the payload indicating the specs were never observed. On a well-fit model (R² 0.978) a bracket at 900 kg — 225× the heaviest part in the training data — priced at €91.94 and earned `trust`; a part with a 0.00001 mm tolerance (10 picometres, smaller than an atom) priced at €126.04 and was described to the agent as a number to benchmark against with confidence.
  - **The failure inverted, which is why nothing caught it.** Conformal band selection keys on the *predicted* value, so an extrapolated part often prices into a better-sampled segment and comes back with a **narrower** band than a legitimate one — 22% vs 28% on the synthetic model, 80% vs 112% on used cars, 89% vs 116% on heavy equipment. Out-of-domain read as *more* trustworthy. And because a tree has no split beyond its training range, `year = 2×` and `year = 50×` the observed max return bit-identical predictions: there is no runaway number for an agent to notice.
  - **New `in_domain` block** on `predict`, `predict_interval`, `predict_batch` and `predict_from_csv`, naming which specs fell outside and by how much in plain language — *"900 is 225x the largest value in the data (4)"*, *"'Zeta Werke' was never in the data — it is being priced as the catalog average, not as 'Zeta Werke'"*. The commonest case is not exotic: *"what should we pay for this part from a supplier we haven't bought from before?"* is a routine question, and it was being answered with the catalog average presented as that supplier's price.
  - **It caps the per-part verdict.** An out-of-domain part can no longer return `trust`; the interval's `reliability` is forced to `quote` with `capped_by: "in_domain"` and the reason names the offending spec rather than being inferred from band width. Batch calls carry an `out_of_domain_rows` count — one bad line in a 200-line BOM is invisible otherwise.
  - **`unknown` is not an all-clear.** A model whose numeric ranges can't be established reports `status: "unknown"` and says so, rather than a silent pass.
  - **Old models keep working with no retrain.** The categorical half needs no stored state — the fitted encoder already holds the categories it saw, so it covers every model on disk. Numeric ranges are now recorded at train time (`feature_domain`, a few floats, no effect on prediction); models saved before this fall back to approximating the range from `background_sample`, which is a *subset* and therefore errs toward over-reporting rather than missing an out-of-domain part.
  - **Documented limit:** this is a box check, not a convex hull. A part in range on every spec individually but an unobserved *combination* still passes, and a part comfortably inside the ranges can still be mispriced — the check catches extrapolation, not wrongness. A hull or density estimate is a much larger commitment for the remainder.
  - Rationale and measurements: `research/out_of_domain_flag.md`, reproducible via `research/out_of_domain_probe.py`. Tests in `tests/test_domain.py` (21) and `tests/test_mcp.py` (the cap, the batch count, and the unseen-supplier case end to end).

### Changed
- **The model-quality verdict now measures how *big* a model's bias is, not whether the holdout was large enough to detect any.** `assess_model` called a model `unreliable` when a one-sample t-test on dollar residuals cleared `p <= 0.05`. A p-value answers "could this bias be noise?", whose answer depends on sample size — not "is this bias big enough to matter?", which is what the verdict claims to report. So the gate failed in both directions: any systematic offset reaches p < 0.05 once n is big enough (the user with the best price history was the most likely to be told their model can't be trusted), while a small holdout could not reject anything and handed out a free pass. Measured over 891 grid cells with the true bias known by construction, the old gate flagged a genuinely unbiased model **37.3%** of the time and waved through a materially biased one **42.0%** of the time; holding the model fixed and varying only the holdout size, it both passed and flagged the same model (inversion score **0.99** — very nearly a pure measurement of `n`).
  - The gate is now an **equivalence test**: the median *relative* residual (`y/ŷ - 1`) with a distribution-free confidence interval, placed against a ±5% materiality band. Four states, because "we cannot certify" and "we know nothing" are different claims: CI inside the band → even-handed; straddling with the estimate inside → even-handed **with the blind spot stated**; straddling with the estimate outside → `unknown` **with a directional warning**; entirely outside → `unreliable`. Measured on the same grid: false-flag **0.3%** (from 37.3%), miss **5.7%** (from 42.0%), inversion **0.36** (from 0.99).
  - **The four states exist for the typical user, not for tidiness.** Most P2Predict models are trained on 100–300 parts, i.e. a 20–60 part holdout, where a 5% band is never resolvable. Collapsing the straddle case to a flat `unknown` would have handed nearly every real user the same verdict whether their model was good or bad. It is also an overclaim: on a clean 300-part model the point estimate lands on the correct side of the band **95%** of the time. The trade is explicit — at a 30-part holdout a genuinely 10%-biased model is green-lit **20%** of the time rather than 0%, against **76%** under the old gate, and in exchange a good small model earns a usable verdict 58% of the time rather than 1%.
  - **The interval is built from order statistics, not a bootstrap** — a user-facing verdict must not depend on an RNG seed.
  - **The log-space test collapses into it.** The median of `y/ŷ - 1` is a monotone transform of the median log residual, so one rule covers log-target and additive models with no branch. This also retires the failure mode where a median-unbiased log-target model was flagged for a mean it never claimed to estimate: both flagship case studies move `unreliable` → `trustworthy` (median residual +1.7%, CI [+1.2%, +2.3%] and [+1.3%, +2.3%]).
  - **The small-holdout free pass disappears** without a special case. A pass earned on an estimate rather than a proof now ships with its blind spot attached, and the caveat names the exposure that actually matters: *"an error up to about 11% could still be hiding — fine for comparing options and pricing single parts against the likely-range, but sanity-check a whole-basket target against a quote."* For a single part the conformal range already carries the uncertainty; across a basket, random error cancels and a systematic lean does not.
  - **The new numbers are reported, not just used.** `assessment.bias_resolution_pct` is the smallest offset that holdout could have detected — the size of the blind spot — and `assessment.typical_bias_pct` is how far the model runs high or low. The `unreliable` headline now names direction and size ("reads about 14% high on a typical part"), and a `likely_material` model gets a plain warning ("looks like it reads about 15% high … not enough to be sure either way") instead of a silent pass.
  - **Additive and backward-compatible.** `assess_model` gains a keyword-only `bias` argument; omitted, it reproduces the legacy p-value behaviour bit-for-bit, and the new keys stay absent. No model-format change and no retrain — the verdict is recomputed at read time from residuals already stored. The CLI's train-time bias warning and the MCP tool guidance were moved onto the same gate so the surfaces can't drift.
  - **What changed on screen in `p2predict-train`.** The old warning — *"Residuals show systematic bias — consider expert mode for tuning"* — fired whenever the p-value cleared 0.05, i.e. increasingly often the more price history you had. It now fires on the *size* of the lean (*"This model reads about 8% high on a typical part"*), and a thin holdout gets a different line saying what it couldn't rule out (*"Too few parts held back to rule out a systematic error smaller than ±11%"*). Expert mode additionally prints the median relative residual with its confidence interval alongside the existing p-value, which is retained. The per-price-band calibration block keeps its independent veto, which is the safeguard for feature-dependent bias a single median can understate.
  - Rationale, the derivation of the 5% band, and the measured operating characteristics: `research/bias_gate_materiality.md` (2026-09-11 addendum), reproducible via `research/bias_gate_equivalence.py`. Regression tests in `tests/test_quality.py` cover the two properties the change exists to guarantee — a materially biased model is never called `trustworthy` at any holdout size, and the verdict never inverts as the holdout grows — plus determinism, the denominator-invariance of the median, the degenerate-input paths, and the legacy compatibility contract.

### Model file format
- **The saved model gains one field: `feature_domain`.** It records the min and max of each numeric training feature — the box the model was actually built in — because that is what lets P2Predict say *"900 kg is 225× the largest part in the data"*. A trained estimator does not remember the range it was fitted on, so the range has to be written down at training time. (Observed *categories* need no stored state, which is why the commonest out-of-domain case — an unseen supplier — works on every model you already have.)
  - **The model itself is unchanged.** `training.py`, `preprocessing.py`, `intervals.py`, `explain.py`, `whatif.py`, `model_utils.py`, `hpo_training.py`, `outliers.py`, `feature_selection.py` and `prepare_data.py` are byte-identical to v1.0.1. This is a metadata addition to the *container*, not a change to the model, the pipeline, or any prediction.
  - **Compatible in both directions.** An old model under new code falls back to approximating the range from `background_sample` (a subset, so it errs toward over-reporting rather than missing an out-of-domain part) or reports `unknown`. A new model under older code is read exactly as before — the extra key is ignored.
- **`P2PREDICT_VERSION` bumped `v0.9` → `v1.1.0`**, the model-format stamp written into every saved model as `p2predict_version` — moved because the persisted schema gained `feature_domain` above, which is what that stamp is for. It is displayed-only (`list_models`, `predict --json`, the model-info payload); nothing compares or gates on it, so older models keep loading unchanged.
  - *Known wart, scheduled for the next release:* `__version__` in `__init__.py` is currently derived from this same constant, so the package version moves whenever the model-format stamp does. The two will be separated — a dedicated `MODEL_FORMAT_VERSION` for the artifact, and `__version__` read from installed package metadata so it can never drift.

### Fixed
- **A benchmark test flaked on CI roughly one run in three.** `test_explain_batch_cost_grows_sublinearly_in_rows` times `explain_batch` over N and 2N rows and asserts the ratio stays under 1.8×. Both durations are ~20ms, where a single GC pause or scheduler slice on a shared runner is a large fraction of the measurement — and taking the *ratio* of two such numbers amplifies that noise rather than cancelling it. Timed on `main` and on an unrelated feature branch, both produced the same pattern: two clean runs near 1.0× and one spike past 2×. Now takes the minimum over 5 repeats of each measurement, since noise can only ever *add* time. The signal is unaffected: a reintroduced per-row explainer rebuild inflates every repeat of the 2N measurement, so the ratio still moves to ~2× and the test still fails.

### Documentation
- **All three case studies re-measured against the new verdict.** Their published trust ratings were stale the moment the gate changed. Both flagship models moved `unreliable` → `trustworthy`, re-measured with each study's own algorithm and reproducing the published R² to within 0.003: **used cars** (random forest, R² 0.778) reads +0.9% low on a typical car, CI [+0.6%, +1.1%]; **heavy equipment** (XGBoost, R² 0.737) reads +1.7% low, CI [+1.3%, +2.3%].
  - The heavy-equipment study built a *"comparator, not appraiser"* framing on a bias that turned out to be an artifact of the log back-transform. That caution is **rebased on the reason that still holds** — per-lot error (~18% at the median) and much worse at the price extremes — rather than dropped.
  - The battery-management-IC study reported `p = 0.09` and called the model *"statistically unbiased."* That is the exact inferential error this release removes from the code: failing to detect a lean on 30 held-back parts does not establish there isn't one. It now reports the measured lean (−0.8%) together with the blind spot (±11%).
  - **No insight changed** in any study — feature importances, supplier premiums, depreciation curves and cost levers are identical, because the predictions are identical. The generated PDFs and charts carry no verdict text, so no assets needed regenerating.
- **ROADMAP updated.** Item 6 (log-target back-transform) is now marked half-shipped: the mislabelling half landed here, while the estimator half — whether the shipped number should target the mean or the median — remains open and unscheduled, since it moves every price P2Predict outputs and needs the conformal intervals recalibrated alongside. Out-of-domain detection added as item 7, shipped.

## [v1.0.1] — 2026-08

### Changed
- **`what_if` now grades how far to trust the *direction* of a change, closing a gap where it was the only MCP action shipping a result with no reliability flag.** `predict_interval` and `get_model_quality` already self-flag; `what_if` did not, so a change landing on a thinly-sampled spec — or a swing driven by knock-on interaction effects rather than the change itself — came back as a confident `"direction": "saves"` with no caveat, leaving the safeguard to the driving agent rather than the data. The `what_if` summary now carries a `reliability` verdict (`trust` | `caution` | `quote`) and a plain-language `say_to_user` line, mirroring the interval verdict. The judgment reuses the quality report's per-feature signal thresholds (thin-data check) and the already-computed changed-vs-interaction decomposition (an interaction-dominance check and a sign-flip check where the changed spec's own effect opposes the headline) — no new tunables. On the battery-management-IC model this flags the two silent failure cases (a multi-cell change whose swing is interaction-driven → `caution`; a chemistry change whose headline "saves" contradicts its own driver → `quote`) while a clean, well-sampled driver stays `trust`. The flag catches *instability*, not a wrong domain sign, so a `trust` result should still be sign-checked against intuition. Additive and backward-compatible: `compute_whatif` gains an optional `feature_importances` argument, and the reliability fields appear only when it is supplied — the CLI path, which passes none, is unchanged. Rationale documented in `research/whatif_reliability_flag.md`; regression tests in `tests/test_whatif.py` cover the six single-spec cases (including the documented limit and the flat-move guard) plus the serialization plumbing.

## [v1.0.0] — 2026-08

### Added
- **MCP server — 10 typed tools for AI agent integration.** `pip install p2predict[mcp]` adds the `p2predict-mcp` command, a local stdio-transport MCP server that lets Claude, Cursor, and custom agents call P2Predict as typed tools. The procurement user talks to their agent; the agent calls P2Predict; the answer flows back in plain English. Tools: `list_models`, `get_model_info`, `predict`, `predict_batch`, `explain`, `predict_interval`, `what_if`, `predict_from_csv`, `train`, `generate_report`. Trained models are also exposed as MCP resources (`model://{model_id}`). All data stays on the user's machine — nothing leaves disk.
  - **`ModelRegistry`** (`p2predict.mcp.registry`) scans a models directory, lazy-loads `.model` files with an LRU cache (max 5), and exposes `ModelInfo` metadata (algorithm, target, features, feature types, categories, calibration status).
  - **`model_utils.py`** — shared helpers extracted from `cli/predict.py` so both CLI and MCP call the same code: `inner_pipeline()`, `extract_feature_info()` (enhanced to handle `TargetEncoder` pipelines alongside `OneHotEncoder`/`OrdinalEncoder`), `coerce_features()`, `interval_to_dicts()`, `explanation_to_dict()`, `whatif_to_dict()`.
  - **`train` tool** stores `holdout_y_test` and `holdout_y_pred` in the model metadata so `generate_report` can produce the PDF without re-deriving the test set.
  - **`generate_report` tool** uses `matplotlib.use("agg")` for thread-safe PDF generation via `asyncio.to_thread()`.
  - **34 integration tests** in `tests/test_mcp.py` covering all tools and error paths. Guarded by `pytest.importorskip("mcp")` for graceful skip when the extra isn't installed.
  - **CI updated** to install `.[dev,mcp]` + `pytest-asyncio` and run a `p2predict-mcp --help` smoke check.
  - **`pyproject.toml`**: `mcp = ["mcp>=1.0"]` optional dependency; `p2predict-mcp` console script entry point.
- **Banded (Mondrian) conformal calibration for likely-range intervals.** A single global conformal quantile gives every prediction the same width, letting the noisiest price segment set the width for everyone (on the fasteners catalog: one ×225 band for all parts, inflated by near-random sub-$5 bolts). When the calibration set has ≥150 points, `predict_interval` now partitions it into three bands by *predicted* value and computes a separate quantile per band, so the range width tracks where the model is actually good — and the ~90% coverage guarantee holds *within each band*, not just on average (the banding rule depends only on the model's prediction, never on calibration labels). `compute_calibration_residuals` additionally stores the calibration predictions; `IntervalResult` gains an optional `band` description; the predict `--json` interval rows gain a `band` field. Fallbacks reproduce the old behaviour bit-for-bit: model files saved before this version (no stored predictions), calibration sets under 150 points, and degenerate prediction distributions all use the single global quantile with `band: null`. Tests in `tests/test_intervals.py` (banded width tracking, per-band empirical coverage, positivity, all three fallbacks).

### Changed
- **`predict_batch` and `predict_from_csv` now reach the full breadth of the single-part tools.** Both batch tools were point-estimate only at the inline-dict level (`predict_batch`) and silently lenient at the file level (`predict_from_csv` swallowed explanation errors and dropped intervals when a model lacked calibration). They now share one contract: an opt-in `coverage` (1–99) adds a per-row likely-range (the same conformal interval, `reliability` and `say_to_user` read as `predict_interval`), and `with_explanation` adds per-row price drivers (the same `explanation` shape as `explain`). Defaults are plain point predictions on both (`coverage=None`); an explicit `coverage` on an uncalibrated model returns a clear `no_calibration` error rather than silently dropping the range, and explanation failures surface as `explain_error` instead of being swallowed. This lets an agent get ranges and drivers across many parts without a per-part fan-out or a CSV round-trip. Tests in `tests/test_mcp.py` cover both enrichments, the default point-only path, and the `bad_coverage`/`no_calibration` error paths for each tool.
- **Tree models now target-encode categoricals instead of ordinal integer codes.** `build_preprocessor` fed `RandomForest`/`XGBoost` an `OrdinalEncoder`, which assigns each category an *arbitrary alphabetical integer*. A tree can only threshold-split that code, so it lumps alphabetically-adjacent categories into the same leaf — which destroys the signal for high-cardinality *nominal* features (supplier, manufacturer, brand: the most common procurement categorical). The concrete failure, found in the used-cars case study: XGBoost priced a 2021 like-new **Tesla at ~$6k** (≈ the prediction for a Toyota — the alphabetically adjacent code) where the realistic figure is ~$40–55k. Categoricals are now passed through `TargetEncoder` (cross-fitted, smoothed mean target per category), so the code *orders by price* and a single split separates premium from commodity. Measured effect: used-cars Tesla **$6k → $42,246** (with the tightest conformal band of the three test vehicles) and holdout R² 0.634 → **0.781**; BMIC (150 parts) R² 0.512 → **0.691** because `smooth="auto"` shrinks sparse categories toward the global mean (an empirical-Bayes prior) instead of overfitting them. One numeric column per categorical, so SHAP/`--explain`, feature importances, and conformal intervals are unaffected. A most-frequent imputer precedes the encoder (TargetEncoder rejects a NaN category unseen at fit), and `_AdaptiveTargetEncoder` shrinks the cross-fitting fold count to the sample size so small datasets and HalvingRandomSearchCV's early rungs don't crash. Linear models (Ridge/Lasso) keep one-hot encoding. Regression test `test_tree_prices_sparse_premium_category_via_target_encoding` asserts a sparse premium category is priced >2.5× its commodity neighbour (ordinal collapses it toward 1×). (Root-caused from the used-cars Tesla anomaly.)

### Fixed
- **Install no longer fails on Python 3.14 (now the default download on python.org).** The `shap>=0.44,<0.50` ceiling resolved to shap 0.49.1, which ships no cp314 wheel, so `pip install "p2predict[mcp]"` on Python 3.14 fell back to building shap from source and died with `error: Microsoft Visual C++ 14.0 or greater is required` on machines without a C++ toolchain (reported on a locked-down corporate Windows box). The shap ceiling is raised to `<0.53`: pip now resolves per-interpreter — Python 3.10/3.11 keep shap 0.49.1 (unchanged), while 3.12–3.14 get shap 0.52.0's `abi3` wheel, so 3.14 installs from wheels with no compiler. Verified: full test suite (199 passed, 1 skipped) against shap 0.52.0, and the cross-platform install smoke test now spans Linux/macOS/Windows × Python 3.10/3.13/**3.14**. No code changes — the SHAP explainer path (including the XGBoost 3.x `base_score` patch) is unaffected.
- **`requires-python` capped to `>=3.10,<3.15`.** With no upper bound, an unsupported-newer Python (e.g. a future 3.15) would attempt a source build and fail cryptically; the cap makes pip refuse up front with a clear "requires a different Python" message. Classifiers now list 3.13 and 3.14.
- **HPO and algorithm selection no longer decided on a 90-row resource floor.** `_tune()` in `p2predict.training` ran `HalvingRandomSearchCV` with the default `min_resources='smallest'`, which for cv=5 regression scheduled candidate resources `10 → 30 → 90` samples *regardless of dataset size*. On the 15,197-row aerospace-fasteners training set the winner-deciding rung saw only 90 rows (`search.n_resources_ == [10, 30, 90]`, best CV score −1.18), so CV scores were meaningless and the selected algorithm flipped between identical runs (XGBoost vs random_forest, ~0.06 log-R² apart). Now passes `min_resources='exhaust'` so the final rung uses the full training set and selection is reproducible. Regression test `test_tune_decides_on_full_training_set_not_resource_floor` asserts the largest rung equals the full training size. (Found by the independent verification in PR #14.)
- **CV is now scored in log space when the log-target wrap is active.** `_tune()` hard-coded `scoring="r2"` on a `TransformedTargetRegressor`, so candidate selection happened in raw price space even when the model was trained on `log(price)`. On a 5.36-skew target this selected a model scoring log-R² −0.25 / 265% median error, where scoring in log space yields log-R² 0.337 / 80% median error. A new `log_r2_scorer` (`make_scorer` of R² on `log(y_true)` vs `log(clip(y_pred))`) is used whenever `log_target` is true, plain `"r2"` otherwise, selected via `_scoring_for(log_target)`. Regression tests `test_log_space_r2_rewards_model_good_in_log_space` and `test_scoring_for_uses_log_scorer_only_under_log_target`. (PR #14.)
- **All-NA-row dropping at CSV load no longer discards data or corrupts `--json` output.** `check_csv_sanity()` ran `df.dropna()` over *all* columns at load, silently discarding rows with NAs in columns that were not even selected as features — 48% of the fasteners catalogue (36,668 → 18,997 rows), and the dropped half became scoreable at predict time. NA handling is now surgical:
  - `check_csv_sanity()` keeps every row and only *reports* NA counts (routed to **stderr** so `p2predict-train --json` stdout stays pure JSON — the warning previously printed to stdout before the `{`, making the document unparseable).
  - The train CLI drops only rows with NA in the **target** column (after feature selection), and aborts cleanly (`all_target_na`) if that empties the data.
  - `build_preprocessor` now handles feature NAs per family so auto mode (which compares all three algorithms on the same data) works end to end: XGBoost receives NaNs natively (passthrough), while random_forest and ridge/lasso get `SimpleImputer` (median for numerics, most-frequent for categoricals) ahead of the encoder/scaler.
  - The train `--json` `input` block gains `rows_dropped_target_na` and `rows_used` fields (additive; `rows_loaded` and `rows_after_outlier_handling` keep their meaning).
  - Regression tests in `tests/test_cli.py` (`test_train_keeps_rows_with_feature_only_nas`, `test_train_drops_only_target_na_rows`, `test_train_json_stdout_is_pure_json_with_nas`, `test_train_auto_mode_handles_feature_nas_across_all_algorithms`), `tests/test_input_checks.py`, and `tests/test_preprocessing.py`. (PR #14.)

- **`TargetEncoder` cross-fitting no longer crashes on scikit-learn 1.5–1.8.** The initial `_AdaptiveTargetEncoder` passed a `KFold` splitter object as `cv`, which works on sklearn ≥ 1.9 but raises `TypeError` on 1.5–1.8 (where `cv` must be a plain `int`). Now sets `cv` as an int and seeds the fold shuffle via `random_state` instead. CI runs Python 3.10 with older sklearn, which caught this. (PR #19.)

### Compatibility
- No model-format change; `p2predict_version` unchanged. The `--json` train schema only gains fields (`rows_dropped_target_na`, `rows_used`); existing fields are unchanged. Python-API default behaviour is preserved except that the log-target CV scorer and full-resource HPO now produce better, reproducible selections.
- Supported Python is now **3.10–3.14** (`requires-python` capped to `>=3.10,<3.15`), so a newer interpreter fails fast with a clear pip message instead of a source build. No API or behaviour change; models trained on any supported Python are interchangeable.

## [v0.9.6] — 2026-08

### Added
- **`p2predict-mcp --print-config` writes your MCP client config for you.** Hand-writing the Claude Desktop block was the most error-prone step of setup, and it fails silently: the client needs an *absolute* command path (MCP clients don't inherit the shell's `PATH`, so a bare `p2predict-mcp` resolves in the terminal but not in the client), and on Windows every backslash has to be doubled because the config is JSON. The flag prints the whole block with the running install's real paths already filled in, escaped by `json.dumps` rather than by the user. It resolves the command by preferring the `p2predict-mcp` console script next to the running interpreter, falling back to `<python> -m p2predict.mcp` where the console script was never placed on disk or never landed on `PATH`. Also flags a models directory that doesn't exist yet (harmless — it's created at first train). Six tests in `tests/test_mcp.py`.

### Changed
- **Package license metadata now reflects the internal-use exception.** `LICENSE` grants any organization — explicitly including for-profit corporations — the right to use P2Predict internally for its own operations, procurement, and benchmarking at no cost, but `pyproject.toml` still declared the bare SPDX id `PolyForm-Noncommercial-1.0.0`. That is the string PyPI displays and that corporate license scanners read, so the package advertised "Noncommercial" to exactly the enterprise users the exception is meant to welcome — a policy auto-block in many compliance workflows. Changed to `LicenseRef-PolyForm-Noncommercial-1.0.0-with-Internal-Use-Exception`, a valid PEP 639 custom identifier that routes scanners to read the bundled `LICENSE` instead of matching a restrictive id. No change to the license terms themselves.
- **README and INSTALL state the internal-use grant plainly.** The license badge read "PolyForm Noncommercial"; the licensing section and FAQ said "free for internal use" without saying that for-profit companies are covered. Both now say so explicitly, and INSTALL gains a "Do I need to pay for this?" section for the non-technical reader.
- **INSTALL's client-setup step now leads with `--print-config`**, replacing the manual "copy these two paths, then substitute YOURNAME into this JSON" flow. The three hand-editing rules it required (absolute path, doubled backslashes, merge don't replace) collapse to one instruction plus a note about merging into an existing file.

### Compatibility
- No model-format change, no API change, no change to any existing flag. `--print-config` prints and exits without starting the server or touching the registry. `p2predict_version` unchanged.

## [v0.9.5] — 2026-08

### Fixed
- **Unbounded `mcp>=1.0` floor let pip install `mcp` 2.x, breaking `p2predict-mcp` on every fresh install.** The `mcp` package's 2.0 release moved `mcp.server.fastmcp`, so `from mcp.server.fastmcp import FastMCP` at `p2predict/mcp/server.py:14` raised `ModuleNotFoundError: No module named 'mcp.server.fastmcp'` and the server died at startup. Since the MCP server is the primary interface, this blocked new users at setup — `pip install "p2predict[mcp]"` produced a package that could not start. Existing installs with an already-resolved `mcp` 1.x were unaffected, and no prediction path was involved, so no numbers were ever wrong. Extra pinned to `mcp>=1.0,<2` (verified against `mcp` 1.29.0).

### Added
- **`--version` on all three entry points.** `p2predict --version`, `p2predict-train --version`, and `p2predict-mcp --version` now report the installed release. Previously there was no way to tell which version you were on without `pip show`, which made version-dependent troubleshooting advice circular.

### Changed
- **[INSTALL.md](INSTALL.md) rewritten for non-technical users**, with separate step-by-step Mac and Windows walkthroughs, an admin-rights summary, and troubleshooting organized by literal error message. The install now uses a self-contained folder (`~/P2Predict`) and absolute paths, which sidesteps three failure modes the old one-line `pip install` hit: zsh globbing unquoted `p2predict[mcp]`, PEP 668 `externally-managed-environment` on Homebrew Python, and MCP clients not inheriting the shell `PATH`.
- Quoted the `"p2predict[mcp]"` extra in [TECHNICAL.md](TECHNICAL.md) for the same zsh globbing reason.

### Compatibility
- No model-format change, no behavior change, no API change. `p2predict_version` unchanged. Anyone whose environment already resolved `mcp` 1.x sees no difference.

## [v0.9.4] — 2026-07

### Fixed
- **`matplotlib>=3.7` floor let pip resolve a pre-NumPy-2.0 wheel alongside NumPy 2.x, breaking `p2predict-train` on fresh installs.** matplotlib's compiled `_path` extension needs 3.9+ for NumPy 2.x C-API compatibility; older wheels crash on import with `AttributeError: _ARRAY_API not found`, surfacing as `ImportError: numpy.core.multiarray failed to import`. Only `p2predict-train` was affected — it imports `p2predict.plotting` → `matplotlib.pyplot`; the `p2predict` predict-side CLI never touches matplotlib. Floor raised to `matplotlib>=3.9`.

### Compatibility
- No model-format change, no behavior change for anyone already on matplotlib ≥3.9 (the common case). `p2predict_version` unchanged.

## [v0.9.3] — 2026-06

### Added
- **`--log-target {auto,on,off}` flag in `p2predict-train`.** Overrides the automatic skew-based decision in `should_log_target` (`scipy.stats.skew(y_train) > 1.0`). `auto` (default) preserves existing behaviour; `on` always wraps the target with `TransformedTargetRegressor(np.log, np.exp)` regardless of sample skew (with the same safety check — aborts cleanly if any `y_train <= 0`); `off` never wraps. The right default for any multiplicative positive-quantity target (prices, costs, weights, lead times) is `on`: SHAP attribution composes multiplicatively, conformal intervals stay strictly positive, and a 10% move means the same thing at $1 and $1000. The Battery Management ICs case study surfaced this — a 150-part dataset with skew 0.12 left auto-mode log-target off, producing a 90% conformal interval of `-$1.40` to `$4.95` on a $1.77 prediction (the negative bound is meaningless for a part price). `--log-target on` fixes that without touching the auto rule for everyone else.
- **`log_target_decision` field in the train `--json` response.** String taking one of `"auto:skew=<value>"`, `"manual:on"`, or `"manual:off"` so consumers (agents, CI dashboards, the case studies) can see *why* the wrap was applied (or not) without re-running `scipy.stats.skew` themselves. Sits alongside the existing `log_target` bool.
- **`resolve_log_target(y, mode)` helper in `p2predict.training`.** Returns `(log_target: bool, decision: str)`. Threaded through `auto_train`, `start_training`, and `hyper_parameter_tuning` via a new optional `log_target=` override parameter; the legacy callers that don't pass it fall back to the original `should_log_target` rule, so the Python API is backwards compatible.
- **Three integration tests in `tests/test_cli.py`** asserting (a) `--log-target on` activates the wrap on low-skew clean data, (b) `--log-target off` disables it on heavily-skewed log-normal data, and (c) `auto` reports the numeric skew in the JSON decision string.

### Changed
- Case-study `case-studies/battery-management-ics/README.md` reproduction recipe now uses `--log-target on` and documents the negative-interval failure mode the flag fixes.

### Compatibility
- Default behaviour unchanged: without `--log-target`, the skew rule still decides. No model-format change. `p2predict_version` unchanged from v0.9.

## [v0.9.2] — 2026-06

### Added
- **`--report PATH` flag in `p2predict-train`.** Writes the procurement-style 3-page PDF model-quality report (provenance, performance metrics, predicted-vs-actual scatter, error-by-target-band chart, feature-importance bar chart) to PATH after training. Works in both auto and expert mode, and with or without `--interactive` — the report was previously reachable only via the expert + interactive prompt, which hid it from auto-mode users and from non-interactive callers (CI, agents, scripted runs). Surfaced by the used-cars case study, which was shelling out to `plot_results_pdf` via a separate `generate_quality_report.py` script because the CLI couldn't produce the PDF itself.
- **`report_path` field in the train `--json` response.** String when `--report` wrote a PDF, `null` otherwise — so agents calling `p2predict-train --json --report ...` know exactly where the PDF landed without parsing terminal output.
- **Integration test `test_train_auto_writes_pdf_report_when_requested`** in `tests/test_cli.py` asserts that `--report` produces a non-trivially-sized PDF on disk in auto mode and that the JSON payload's `report_path` matches.

### Changed
- The expert + interactive "Generate the model quality PDF report?" prompt still works as a fallback when `--report` is not passed. When `--report PATH` is passed in interactive mode, the prompt is skipped to avoid asking the same question twice.
- Case-study `case-studies/used-cars/README.md` reproduction recipe now uses `--report assets/model_quality_report.pdf` in the train step. The separate `generate_quality_report.py` script becomes optional (PNG-preview generation only).

### Compatibility
- No model-format change. `p2predict_version` unchanged from v0.9.

## [v0.9.1] — 2026-06

### Added
- **First end-to-end case study: used vehicle pricing.** `case-studies/used-cars/` now ships a full reproducible build on the 426k-row Craigslist Cars+Trucks dataset (CC0). `fetch_data.py` uses the new-style Kaggle API token + `kagglehub`; `prepare_data.py` cleans and samples; `predict_examples.py` walks through point estimates, 90% likely ranges, SHAP multiplicative attribution, and a what-if counterfactual on three realistic listings. The README documents both reproducibility paths (full Kaggle + 5k-row checked-in sample) and the results: Ridge wins auto-selection at CV R² 0.520 with log-target active, holdout R² 0.634, MAE $5,381.
- **`--max-features N` flag in `p2predict-train`** for auto mode. Defaults to 6 (prior behaviour). Raises the cap on how many top-ranked features auto-selection keeps — the silent 6-cap was masking real signal on wider datasets. The used-cars case study exposed this: passing the 10 curated columns lifted CV R² from 0.34 → 0.52 (and unlocked the log-target transform that the 6-cap was hiding). Expert mode is unaffected (features are picked interactively or via `-tf`).
- **Drop-notice in auto mode.** When the ranker returns more features than the cap, the CLI now prints `Auto-selected N of M features (use --max-features to override or pass -tf).` so the dropped columns aren't invisible.

### Fixed
- **SHAP `LinearExplainer` crashed on Ridge/Lasso models with high-cardinality categoricals.** When the OneHotEncoder columns dominate, `ColumnTransformer` returns a scipy sparse matrix; `np.asarray` on that matrix wraps it in a 0-d object array, breaking every downstream `len()` and indexing call inside SHAP. Surfaced by the used-cars case study (10 categoricals → ~140 OHE columns → sparse output). Fixed via a `_to_dense_2d` helper at the SHAP boundary in `explain.py`; regression test `test_ridge_explain_works_with_high_cardinality_categoricals` deliberately trips the sparse path so this can't regress.
- **SHAP + XGBoost 3.x `base_score` parse error.** XGBoost ≥ 3.0 serialises `base_score` as a stringified one-element list (e.g. `'[9.567467E0]'`); SHAP 0.49.x's `XGBTreeModelLoader` calls `float(...)` on it and raises `ValueError` ([shap/shap#4184](https://github.com/shap/shap/issues/4184)). Worked around with an idempotent monkeypatch in `_build_explainer` that coerces the field inside the UBJ payload before the loader sees it. Patch goes away once the upstream fix ships. Regression test `test_xgboost_local_accuracy` locks in the SHAP local-accuracy axiom on XGBoost.

### Compatibility
- Default behaviour unchanged: auto mode still caps at 6 unless `--max-features` is passed.
- No model-format change. `p2predict_version` unchanged from v0.9.

## [v0.9] — 2026-06

### Added
- **`--json` flag on both CLIs** for machine-readable structured output, replacing Rich-formatted tables. Designed for AI agents, scripts, and downstream tooling that need to ingest P2Predict's output without regexing terminal text. Closes ROADMAP item #1 (the agent-readiness prerequisite for the MCP server shipped in v1.0).
- **`p2predict.json_output` module** documents the stable response schema for both `predict` and `train`. Every response carries `schema_version: "1.0"` so consumers can evolve safely as fields are added.
- **JSON error path** — when `--json` is set, abort cases emit `{"error": {"code": "...", "message": "..."}}` on stdout with exit 1 instead of Rich abort messages, so an agent piping output gets a parseable failure document.
- **Composability** — `--json` works alongside `--interval`, `--explain`, and `--whatif`; each adds its block to the response without affecting the others. Interactive mode is rejected with a clear error under `--json` (it would require prompts no agent can answer).
- **15 new tests in `tests/test_json_output.py`** assert the schema shape for every documented field, on both CLIs, on success and on failure. The schema is now a tested contract, not a docstring.

### Changed
- Train CLI no longer starts the import-time Halo spinner under `--json` (sniffs `sys.argv` early so the spinner doesn't write to stdout before Click parses the flag).
- The Rich `Console` used by both CLIs is redirected to `/dev/null` under `--json` as a belt-and-suspenders measure — guards on individual `console.print` calls are the primary defence; the redirect catches anything that escapes.

### Compatibility
- `p2predict_version` bumped to `v0.9`. No persisted metadata schema change; older models load and predict unchanged.
- Default (non-JSON) output is unchanged. Existing scripts and workflows continue to work without modification.

## [v0.8] — 2026-06

### Added
- **Pip-installable as the `p2predict` package.** `pyproject.toml` with `[project.scripts]` entries registers `p2predict` and `p2predict-train` as console scripts. Closes ROADMAP item #5. Install with `pip install -e .` (development) or `pip install p2predict` (once published).
- **Public Python API.** `from p2predict import auto_train, explain, predict_interval, what_if, save_model, load_model, ...` — the same functionality the CLI exposes, callable from scripts / notebooks / agent code without shelling out. This is the surface the MCP server (v1.0) and AI agents call.
- **`python -m p2predict`** invokes the predict CLI without needing the console script entry point (useful for sandboxed environments or one-off use).
- **`examples/python_api.py`** — end-to-end walkthrough loading `examples/example.csv`, training, persisting, reloading, and demonstrating all four programmatic entry points.

### Changed
- **Package layout: `modules/` → `src/p2predict/`.** Standard PEP 517 / 518 src-layout. The internal module rename `modules.p2predict_feature_selection` → `p2predict.feature_selection` drops a redundant package-name prefix now that everything lives under the `p2predict` namespace. Git history is preserved via `git mv`.
- **CI workflow now installs via `pip install -e ".[dev]"`** and runs an install-time smoke check (`p2predict --help` / `p2predict-train --help`), so the install path is validated on every push, not just the test path.
- **Root scripts:** `p2predict_train.py` stays as a thin shim that delegates to `p2predict.cli.train`. The old `p2predict.py` is gone — it collided with the package name. Use the `p2predict` console script or `python -m p2predict`.

### Compatibility
- `p2predict_version` bumped to `v0.8`. No model-format change. v0.7 and earlier models load and predict unchanged.
- **Breaking for direct CLI invocation:** `python3 p2predict.py ...` no longer works (the package name collided with the script). Use `p2predict ...` (after install) or `python -m p2predict ...`. `python3 p2predict_train.py ...` still works.

## [v0.7] — 2026-06

### Added
- **`--feature-outliers {keep,warn,drop,winsorize}` flag in `p2predict_train.py`** for catching outliers in the numerical *feature* columns (Tukey IQR per column). Closes the silent-data-bug gap from v0.3 where target outliers were handled but a misrecorded `Weight = 100000` would still pull the model around. Categorical features are ignored — "outlier" doesn't have a clean meaning for a discrete code.
- **`modules.outliers.apply_feature_outlier_policy()`** — public API matching `apply_outlier_policy()`. Reports per-column counts and bounds. `drop` is row-level: any row with an outlier in any numerical feature gets removed. `winsorize` is per-column: each column gets capped at its own IQR bounds independently.

### Fixed
- **`detect_outliers()` no longer misses outliers in near-constant columns.** Previously a column like `[10]*20 + [10_000]` would return zero outliers because IQR was zero. The Tukey rule degenerates in that case; the new behaviour treats anything not equal to the central point as an outlier (since by definition it sits outside the central 50%). Affects both target-side and feature-side detection.

### Compatibility
- `p2predict_version` bumped to `v0.7`. No model-format change. CLI changes are additive — existing scripts run unchanged because the new `--feature-outliers` defaults to `warn`.

## [v0.6] — 2026-06

### Added
- **`--whatif "Feature:NewValue,..." flag in `p2predict.py`** for design-review cost trade-off comparisons. Takes the base scenario from `-p` and overrides one or more features; renders a side-by-side comparison of base vs counterfactual predictions, the delta in dollars and percent (and for log-target models, the multiplicative factor), and a SHAP-attributed decomposition of where the change came from feature by feature. Composes with `--interval` (shifts in the likely range) and `--explain` (full attribution of the base prediction). Inline-only — not supported with `-i` batch mode.
- **`modules/whatif.py`** — comparison + SHAP-delta decomposition. Uses the local-accuracy axiom on the difference of two predictions: `f(x') - f(x) = Σ (φᵢ(x') - φᵢ(x))`. Features the user *didn't* change can still show non-zero contributions when there are real interactions in the model — surfaced as a single "other interaction effects" row only when material (>5% of total delta) to avoid floating-point noise.

### Notes
- For log-target models the decomposition is multiplicative in price space: `cf_price / base_price = ∏ exp(Δφᵢ)`. Per-feature factors and the interaction factor multiply to the total change ratio — locked in by the test suite.
- No model-format change; v0.5 models work with `--whatif` immediately.

## [v0.5] — 2026-06

### Added
- **`--interval N` flag in `p2predict.py`** for likely-range prediction intervals (default coverage 90). Inline mode prints a labelled low/predicted/high table with plain-English framing ("the price for about 9 in 10 similar parts falls in this range"). Batch mode adds `<target>_low` and `<target>_high` columns to the output CSV.
- **`modules/intervals.py`** — split-conformal prediction intervals calibrated on the training holdout. Coverage is mathematically guaranteed under the same exchangeability assumption the rest of the metrics already rely on; no extra calibration split required. For log-target models the calibration happens in log space, yielding multiplicative intervals in price space (constant percentage width, natural for procurement data spanning multiple orders of magnitude).
- Empirical-coverage tests at 80% / 90% / 95% target rates assert the intervals actually cover the right fraction of held-out points to within ±5pp.

### Changed
- Model metadata gains a `calibration` field carrying the holdout residuals (and an `in_log_space` flag) so the user can ask for any coverage level at predict time without retraining. v0.4 and earlier models still load and predict; `--interval` refuses to run on them with a helpful message.

### Compatibility
- `p2predict_version` bumped to `v0.5`. Pipeline / preprocessor schema unchanged.

## [v0.4] — 2026-06

### Added
- **`--explain` flag in `p2predict.py`** for per-prediction SHAP attribution. Inline mode prints a full breakdown (`baseline + Σ contributions = prediction`); batch mode adds `top1_driver` / `top2_driver` / `top3_driver` columns to the output CSV.
- **`modules/explain.py`** — exact Shapley value computation. `LinearExplainer` (closed-form) for Ridge / Lasso; `TreeExplainer` with `tree_path_dependent` (exact in $O(TLD^2)$) for Random Forest / XGBoost. No KernelExplainer fallback.
- Model files now persist a **100-row background sample of `X_train`** so `LinearExplainer` can compute $E[x_i]$ at explain time without access to the original CSV.
- Redesigned **procurement-style PDF model-quality report** (`plot_results_pdf`). Three pages: provenance + headline metrics + Predicted-vs-Actual scatter / absolute %-error distribution + median error by target-value band / top-N feature importance. Restrained navy/amber palette, consistent page chrome, one-line glossary for non-ML readers.

### Changed
- **Log-target wrap switched from `log1p / expm1` to `log / exp`.** This makes SHAP's multiplicative axiom in price space hold strictly — a per-feature multiplicative factor of 1.18 now means "this feature multiplies the predicted price by 1.18". Safe because `should_log_target()` only fires when targets are strictly positive.
- PDF report titles and axis labels now follow the user's actual `target_name` instead of being hardcoded to "Procurement Price".
- The model-quality PDF now uses the true holdout (`X_test` / `y_test`) instead of `data[target]` concatenated with predictions on the full dataset — previously the "performance" plots silently leaked training data.

### Fixed
- `plot_histograms` no longer crashes on a single-column DataFrame.
- PDF `/Info` metadata is now strictly ASCII so the target name (e.g. "Revenue") appears as plain text in file properties instead of UTF-16BE hex.

### Removed
- `plot_results_html` (was dead code; nothing called it).
- `mpld3` runtime dependency (was only used by `plot_results_html`).
- `documentation/getting_started.md` (had wrong flag names, wrong feature-separator, missing every CLI option added in v0.2–v0.4; the README has accurate equivalents).

### Compatibility
- `p2predict_version` bumped to `v0.4`. v0.2 and v0.3 models still load and predict — the new `background_sample` field is optional and absent on older models. `--explain` on an older model works for tree-family models (no background needed) and errors helpfully on linear-family models.

## [v0.3] — 2026-05

### Added
- **`pytest` suite (50 tests)** covering preprocessor, log-target detection, save/load round-trip, auto-train, outlier handling, time-aware CV, CSV sanity check, evaluation metrics, feature-selection ranking, predict CLI handling of unseen categories. CI runs them on every push.
- **CLI integration tests** via `click.testing.CliRunner` covering both `p2predict_train.py` and `p2predict.py` end-to-end.
- **Outlier handling** on the target column (Tukey IQR rule) with four policies: `warn`, `drop`, `winsorize`, `keep`. New `--outliers` CLI flag.
- **Time-aware cross-validation** via `--time-column`. Chronological train/test split + `TimeSeriesSplit` for HPO. Prevents look-ahead bias on time-ordered data. Opt-in; random k-fold remains the default.
- `ROADMAP.md` laying out the path to 8/10 robustness.

### Changed
- Abort paths now exit with non-zero status code (was `raise SystemExit` with no argument → exit 0). Makes the CLIs properly scriptable.

### Fixed
- (None directly; the v0.3 cycle focused on closing test-coverage and data-honesty gaps rather than bug fixing.)

## [v0.2] — 2026-05

### Added
- **CV-based model selection** in auto-mode. `HalvingRandomSearchCV` across Ridge, Random Forest, and XGBoost picks the best model *and* hyperparameters. Auto-mode no longer hardcoded to a default Random Forest.
- **Hyperparameter tuning in expert mode actually replaces the saved model** (previously it printed scores and threw the tuned model away).
- **Automatic log-target transform** via `TransformedTargetRegressor` when the target is strictly positive and skewed (`skew(y) > 1`).
- Tree models use `OrdinalEncoder` (fast, handles high-cardinality categoricals); linear models continue to use `OneHotEncoder + StandardScaler`.
- `--budget {fast,thorough}` flag for HPO search size.
- Evaluation now reports R², MAE, RMSE, and a residual-bias check.

### Changed
- Saved-model filename in non-interactive mode now includes a timestamp (`models/<algo>_<target>_<timestamp>.model`) instead of a random-int suffix that occasionally collided.
- README repositioned as **parametric price benchmarking for engineering and procurement design trade-offs** — explicitly disambiguated from bottom-up should-cost tools. "What it is (and isn't)" section added.

### Fixed
- Feature-importance grouping no longer mis-splits names containing underscores (e.g., `weight_g` was incorrectly grouped with `weight`).
- `evaluate_model` previously ran an independent-samples t-test on `y_test` vs `predictions`. Replaced with a residual-bias check (`ttest_1samp(residuals, 0)`).
- `find_high_variation_features` no longer divides by raw `mean()` (which is undefined for symmetric / near-zero distributions); now uses `abs(mean)` with a zero-guard.
- `check_csv_sanity` no longer reads the file three times. Vectorized NA check; warns and drops NA rows instead of aborting.
- Non-interactive auto-mode saves no longer produce `None_*.model` filenames.

### Breaking
- Pipeline structure changed (new shared preprocessor, optional `TransformedTargetRegressor` wrap). **v0.1 models will not load — retrain them.** Metadata format gains a `log_target` field.

## [v0.1] — 2024

Initial public release.
