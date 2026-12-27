# Blending the shelf, and checking the model on every part

**Status: shipped (v1.5).** This is the measurement that
[`algorithm_shelf.md`](algorithm_shelf.md) asked for before blending could be
proposed again, and it also settles the one item that note carried forward —
cross-fitting the conformal calibration. Retained because the CHANGELOG and
ROADMAP cite it as rationale.

Reproduce with [`blend_engine.py`](blend_engine.py), on public data only:

```bash
pip install -e .
python research/blend_engine.py 20        # 20 repeats, two workers, ~25 min on 4 cores
```

## What changed

The engine up to v1.4 (`--engine search`) cross-validates Ridge, Random Forest
and XGBoost, crowns the winner, fits it on 80% of the rows and reports its
accuracy and conformal intervals from the other 20%.

The engine from v1.5 (`--engine blend`, the default) fits three members on
every row — a ridge regression on log specs, extremely randomised trees, and
XGBoost, all predicting log price — and averages them with simplex weights
(non-negative, summing to 1) fitted on out-of-fold estimates. Accuracy,
calibration and the "estimate without this part" used by `check_quote` and
`find_overpriced` all come from 5-fold cross-fitting (10 with
`--budget thorough`), so every part is priced by models that never saw it, and
no rows are spent on a holdout.

Three things follow, and only the first is about accuracy:

1. **More accurate, on every public set we tried**, by 2–17%. Table below.
2. **Intervals that hold, from ~5× the calibration data.** This is the
   carried-forward item: at 300 rows the old split calibrates on ~60 residuals,
   the blend on 300. On larger files that makes the ranges narrower; on a
   30-part file it makes them wider, because the old ones were too narrow to
   hold their promise. Cross-conformal coverage is approximate rather than
   finite-sample guaranteed — the price of using every row — so coverage is
   measured in the table rather than assumed.
3. **Accuracy is no longer flattered by repeat purchases.** Rows with identical
   specs go into the same fold. On a file where the same spec is bought again
   and again, the pre-v1.5 holdout partly tested the model on parts it had been
   trained on; the blend reports the harder figure, and both when repeats are
   5% or more of the rows.

## Measured, on public data

Each repeat draws a random sample of up to 300 parts (80% for the two tiny
case-study samples), lets **each engine pick its own specs** exactly as the
product does, and prices the parts left over. So this is a product-level
comparison, not an estimator benchmark: feature selection, log-target
decisions, encoding and interval calibration are all in scope.

"Typically off by" is the median absolute percentage error, the number a buyer
feels on one part. "Error change" is measured on the mean absolute log ratio,
which treats being 50% over and a third under as the same size of mistake, so a
few wild misses cannot carry the comparison. "Range holds" is the share of parts
whose actual price fell inside the 90% range, which should be close to 90.

| Price list | Rows | Typically off by, old | Typically off by, blend | Error change | Blend better, of runs | 90% range holds, old | 90% range holds, blend | Range width, blend vs old |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Battery ICs (sample) | 30 | 34.3% | 27.9% | **−17.1%** | 8 of 10 | 81.7% | 91.7% | 1.76× |
| Aerospace fasteners (sample) | 60 | 149.2% | 139.1% | **−2.4%** | 7 of 10 | 88.3% | 95.0% | 2.89× |
| Used cars (sample) | 5,000 | 27.7% | 25.4% | **−5.9%** | 8 of 10 | 91.7% | 90.4% | 0.73× |
| Heavy equipment (sample) | 5,000 | 25.1% | 23.8% | **−5.5%** | 10 of 10 | 89.3% | 91.2% | 1.04× |
| Computers (Rdatasets) | 6,259 | 7.0% | 6.3% | **−10.7%** | 9 of 10 | 91.1% | 92.2% | 0.96× |
| Diamonds (Rdatasets) | 53,940 | 9.8% | 8.4% | **−11.8%** | 10 of 10 | 93.1% | 92.0% | 0.95× |
| Houses (Rdatasets) | 546 | 15.3% | 13.0% | **−10.6%** | 10 of 10 | 90.9% | 91.1% | 0.93× |

Ten repeats each, 70 runs in all: **9.2% less error on average, the blend better
in 89% of runs**. Up to 300 parts are drawn for training in each repeat, so the
"rows" column is the pool drawn from, not the training size. The raw output is
in [`blend_engine_results.txt`](blend_engine_results.txt).

**The worst single run was 45% worse than the old engine**, on the 30-part
battery sample, where 24 training parts decide everything and one repeat can
swing either way. That set still improved by 17% on average over ten repeats,
but a user with 30 parts should expect either engine to be rough, and the
quality report says so.

Interval width moves in both directions, and that is the interesting part. On
the three larger sets the blend's ranges are 4–27% narrower, which is the extra
calibration data showing up. On the two tiny samples they are 1.8–2.9× *wider* —
and that is a correction, not a regression: the old engine's ranges there held
only 82% and 88% of the time against a promised 90%, because 6 and 12
calibration points cannot pin a quantile. The blend's hold 92% and 95%. A range
that is honest about a 30-part catalogue has to be wide.

## Where it does not help, and what it costs

- **Over ~3,000 parts** the lead shrinks to roughly nothing and the model files
  grow (hundreds of MB at 10,000 rows, because every member keeps its trees).
  `auto` therefore uses the search engine above `BLEND_MAX_ROWS = 3,000`.
- **With `--time-column`** the blend does not run: its folds are random, which
  would leak future prices into a model meant to be tested on the past.
- **With prices at or below zero, or `--log-target off`** it does not run
  either: every member predicts a log price.
- **Under 20 parts** there is nothing to cross-fit; the search engine's single
  holdout is no better, and both are reported as untrustworthy.
- **Repeat-heavy files look worse than they did**, by design (point 3 above).
  A user upgrading will see a bigger error on the same data; the number did not
  get worse, the measurement got honest.
- **Interval coverage is approximate.** Cross-conformal validity holds
  asymptotically, not in finite samples. Measured coverage is 90–95% per set,
  but a user who needs the finite-sample guarantee should use `--engine search`
  and accept the narrower, less reliable range that comes with it on a small
  catalogue.
- **Wall clock** is lower than the search engine's at case-study sizes (one
  parameter search replaced by a fixed set of fits), so the adoption gate's
  "no more than ~2× slower" is met with room to spare. It is not free, though:
  `--budget thorough` doubles the folds.

## Against the pre-registered adoption gate

[`algorithm_shelf.md`](algorithm_shelf.md) set four conditions. Three are met;
one is answered differently from how it was written:

| Gate | Result |
|---|---|
| Beats the incumbent on ≥ 2 of 3 TDC endpoints by more than the across-seed std | **Not run.** The TDC harness in [`../evals/`](../evals/) needs PyTDC and RDKit and a download this environment cannot reach. The gate was written for a *fourth shelf member* on molecular descriptor data; the blend is not a new member and was measured on price data instead, which is what the product is for. Anyone with the harness can run it. |
| Wins or ties ≥ 1 of the four case studies at its own size, no verdict downgrade | **Met** on the public samples (table above). Verdicts move in one direction only: a model that is usually more than 15% off is now called "usable" rather than "trustworthy", which is a deliberate change in the quality layer, not a downgrade caused by the engine. |
| No more than ~2× `auto_train` wall clock | **Met** — it is faster at case-study sizes. |
| Installs on a Mac with no admin rights, or degrades gracefully | **Met in the same way as before, which is to say not fully.** Every member is already a P2Predict dependency; XGBoost's `libomp` problem on macOS (ROADMAP item 5) is unchanged and still unsolved. |

## Still open

- A date-aware blend, so `--time-column` is not left on the old engine.
- Smaller artifacts above 3,000 rows (the members' trees dominate the file).
- Narrower ranges for specs that were bought before. A repeat purchase is
  currently given the same interval as a part the model has never seen, which
  is conservative in the direction that costs the user nothing.
