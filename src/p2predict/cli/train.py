import datetime
import os
import sys
from pathlib import Path

# Check for --json *before* starting any module-level Halo spinner or
# Rich output — under JSON mode stdout must be exclusively the response
# document. Light-touch argv sniffing is fine here because Click won't
# rewrite "--json" in any way that breaks this check.
_JSON_MODE_FROM_ARGV = "--json" in sys.argv

from halo import Halo

# In a file or a pipe the spinner is noise, and on Windows it crashed.
_CAN_SPIN = bool(getattr(sys.stdout, "isatty", lambda: False)())

if not _JSON_MODE_FROM_ARGV and _CAN_SPIN:
    spinner = Halo(text="Loading P2Predict", spinner="pong")
    spinner.start()
else:
    spinner = None

import click
import pandas as pd
import questionary
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from p2predict import plotting
from p2predict.cmdline_io import print_feature_stats, print_feature_weights, print_logo
from p2predict.json_output import JSON_SCHEMA_VERSION, JsonErrorCommand, emit, emit_error
from p2predict.engine import ENGINES, fit_price_model, spec_limit
from p2predict.model_evals import evaluate_estimates
from p2predict.outliers import (
    POLICIES as OUTLIER_POLICIES,
    apply_feature_outlier_policy,
    apply_outlier_policy,
)
from p2predict.feature_selection import (
    FeatureChoiceError,
    choose_training_features,
    find_auto_exclusions,
    find_high_variation_features,
    find_no_variation_features,
    get_most_predictable_features,
)
from p2predict.prepare_data import (
    Get_Column_Types,
    read_dates,
    rows_with_a_price,
    zero_price_note,
)
from p2predict.quality import bias_assessment, build_quality_report, r2_quality_label
from p2predict.trained_model_io import (
    SaveModel,
    load_csv_file,
    safe_filename_part,
    save_new_model,
)
from p2predict.training import ALGORITHMS
from p2predict.ui_console import print_dataframe

if spinner is not None:
    spinner.stop()


TIME_SERIES_INTERVAL_WARNING = (
    "Likely ranges assume new rows resemble the holdout rows. Time-ordered data "
    "is usually correlated and drifts, so a period unlike the holdout can see "
    "coverage well below the stated level. Check coverage on a later period "
    "before relying on the ranges."
)


_MEMBER_NAMES = {
    "log_linear": "price formula", "extra_trees": "averaged trees",
    "xgboost": "boosted trees",
}


def _abort(json_mode: bool, console, code: str, message: str) -> None:
    """Same shape as predict.py — emit JSON error or red Rich abort."""
    if json_mode:
        emit_error("train", code, message)
    console.print(f"Aborted: {message}", style="bold red")
    raise SystemExit(1)


def _outlier_summary_block(summary: dict) -> dict:
    """Coerce the target-side outlier summary into JSON-shaped values."""
    return {
        "policy": summary.get("policy"),
        "applied": summary.get("applied"),
        "n_outliers": int(summary.get("n_outliers", 0)),
        "n_total": int(summary.get("n_total", 0)),
        "lower": (None if pd.isna(summary.get("lower", float("nan")))
                  else float(summary.get("lower"))),
        "upper": (None if pd.isna(summary.get("upper", float("nan")))
                  else float(summary.get("upper"))),
    }


def _feature_outlier_summary_block(summary: dict) -> dict:
    return {
        "policy": summary.get("policy"),
        "applied": summary.get("applied"),
        "n_outliers_total": int(summary.get("n_outliers_total", 0)),
        "n_total": int(summary.get("n_total", 0)),
        "per_column": {
            col: {
                "n_outliers": int(stats.get("n_outliers", 0)),
                "lower": (None if pd.isna(stats.get("lower", float("nan")))
                          else float(stats.get("lower"))),
                "upper": (None if pd.isna(stats.get("upper", float("nan")))
                          else float(stats.get("upper"))),
            }
            for col, stats in summary.get("per_column", {}).items()
        },
    }


class _TrainCommand(JsonErrorCommand):
    json_name = "train"


@click.command(cls=_TrainCommand)
@click.version_option(package_name="p2predict", message="%(prog)s %(version)s")
@click.option("-i", "--input", type=click.Path(exists=True, dir_okay=False), default=None,
              help="Path to the CSV file containing the training dataset.")
@click.option("-t", "--target",
              help='Name of the feature to predict (e.g., "Price").')
@click.option("-x", "--expert", is_flag=True, default=None,
              help="Enable Expert Mode for more control over the training process.")
@click.option("-a", "--algorithm", type=click.Choice(list(ALGORITHMS)),
              help="ML algorithm for expert mode.")
@click.option("--engine", type=click.Choice([e for e in ENGINES if e not in ALGORITHMS]),
              default="auto", show_default=True,
              help="Auto mode only. 'blend' combines a formula model with two tree "
                   "models and checks itself on every part. 'search' picks one "
                   "algorithm and checks it on a fifth of the parts (the "
                   "original engine). 'auto' uses the blend unless there is a "
                   "--time-column, --log-target off, or a "
                   "very small or very large file.")
@click.option("-v", "--verbose", is_flag=True, default=None,
              help="Enable verbose output.")
@click.option("-c", "--interactive", is_flag=True, default=None,
              help="Enable interactive mode for guided input.")
@click.option("-tf", "--training_features",
              help='Comma-separated list of features (e.g., "Weight,Size,Color").')
@click.option("-b", "--budget", type=click.Choice(["fast", "thorough"]), default="fast",
              help="HPO search budget. 'fast' = small search, 'thorough' = wider search (slower).")
@click.option("--max-features", "max_features", type=click.IntRange(min=2), default=None,
              help="Auto mode only: how many specs automatic selection keeps at most. "
                   "By default 10 for the blend and 6 for the search. Pass -tf to "
                   "pick them yourself. Ignored in expert mode.")
@click.option("--allow-leaky-features", is_flag=True, default=False,
              help="Train on a -tf column even though it looks like target leakage "
                   "(a near-duplicate of the price, e.g. the price at another "
                   "quantity break). Without this, such a column aborts training.")
@click.option("--tune/--no-tune", default=None,
              help="Expert mode only: run HPO on the chosen algorithm and save the tuned model.")
@click.option("--outliers", type=click.Choice(list(OUTLIER_POLICIES)), default="warn",
              help="How to handle outliers in the target column (Tukey IQR rule). "
                   "'warn' (default) = report only; 'drop' = remove rows; "
                   "'winsorize' = cap values; 'keep' = silent.")
@click.option("--feature-outliers", type=click.Choice(list(OUTLIER_POLICIES)), default="warn",
              help="How to handle outliers in the numerical feature columns "
                   "(Tukey IQR per column). 'drop' removes any row that has an "
                   "outlier in any feature column; 'winsorize' caps each column "
                   "at its own IQR bounds. 'warn' (default) = report only. "
                   "Categorical features are ignored.")
@click.option("--time-column", default=None,
              help="Name of a date/time column. When given, the train/test split and CV "
                   "become chronological (TimeSeriesSplit), which prevents look-ahead bias "
                   "for time-ordered data. The column is excluded from features.")
@click.option("--log-target", "log_target_mode",
              type=click.Choice(["auto", "on", "off"]), default="auto",
              show_default=True,
              help="Override the automatic skew-based decision on whether to wrap "
                   "the target with log/exp. 'auto' = wrap when scipy.stats.skew(y) > 1.0 "
                   "(the prior behaviour). 'on' = always wrap (the right default for "
                   "multiplicative quantities like prices/costs/weights, regardless of "
                   "sample skew — keeps conformal intervals strictly positive and SHAP "
                   "factors multiplicative). 'off' = never wrap, for a target such as a "
                   "margin that can be zero or negative; otherwise rows priced at "
                   "zero or less are left out as having no price.")
@click.option("--report", "report", type=click.Path(), default=None,
              help="Write the procurement-style PDF model-quality report to PATH "
                   "after training. Works in both auto and expert mode, and with "
                   "or without --interactive — pass this whenever you want the "
                   "PDF without answering an interactive prompt.")
@click.option("--json", "json_mode", is_flag=True, default=False,
              help="Emit machine-readable JSON to stdout instead of "
                   "Rich-formatted output. Useful for agents and scripts. "
                   "See p2predict.json_output for the schema.")
def train(input, target, expert, algorithm, engine, verbose, interactive, training_features,
          budget, max_features, allow_leaky_features, tune, outliers, feature_outliers, time_column,
          log_target_mode, report, json_mode):

    # Redirect Rich to /dev/null under --json so any console.print that
    # escapes a guard cannot corrupt the JSON document on stdout.
    if json_mode:
        console = Console(file=open(os.devnull, "w"))
    else:
        console = Console()

    response: dict = {
        "schema_version": JSON_SCHEMA_VERSION,
        "command": "train",
    }
    warnings: list[str] = []

    if not json_mode:
        print("")
        print_logo()
        print("")

    mode_label = "Expert mode" if expert else "Auto mode"
    response["mode"] = "expert" if expert else "auto"
    if not json_mode:
        console.print(f"Welcome to P2Predict! '{mode_label}' is active.", style="bold blue")

    # Interactive mode is incompatible with --json (it would prompt).
    if json_mode and interactive:
        _abort(json_mode, console, "interactive_with_json",
               "interactive mode is not supported with --json.")

    if interactive:
        if not input:
            input = questionary.path("Enter CSV file path").ask()
            if not input:
                _abort(json_mode, console, "missing_input",
                       "You must provide an input file.")
    else:
        if not input:
            _abort(json_mode, console, "missing_input",
                   "You must provide --input. Use -c for interactive mode.")
        if not target:
            _abort(json_mode, console, "missing_target",
                   "You must provide --target. Use -c for interactive mode.")

    if expert:
        if interactive and not algorithm:
            algorithm = questionary.select(
                "Please choose an ML algorithm:", choices=list(ALGORITHMS)
            ).ask()
            if not algorithm:
                _abort(json_mode, console, "missing_algorithm",
                       "You must select a training algorithm.")
        elif not interactive:
            if not algorithm:
                _abort(json_mode, console, "missing_algorithm",
                       "You must pre-select --algorithm in expert mode (or use -c).")
            if not training_features:
                _abort(json_mode, console, "missing_features",
                       "You must provide --training_features in expert mode (or use -c).")

    if report and not Path(report).expanduser().parent.is_dir():
        _abort(json_mode, console, "bad_output_path",
               f"there is no folder for the report '{report}'.")
    data = load_csv_file(input)
    rows_loaded = int(data.shape[0])

    if not json_mode:
        print("")
        console.print(
            f"Training file '{input}' imported into P2Predict > "
            f"{data.shape[0]} rows  x {data.shape[1]} columns loaded."
        )
        print("")

    if not target:
        target = questionary.select("Enter target column", choices=data.columns.tolist()).ask()
        if not target:
            _abort(json_mode, console, "missing_target",
                   "A target feature is required.")

    if time_column is not None and time_column == target:
        _abort(json_mode, console, "bad_time_column",
               "--time-column and --target can't be the same column.")
    if time_column is not None and time_column not in data.columns:
        _abort(json_mode, console, "bad_time_column",
               f"--time-column '{time_column}' not found in CSV.")
    if time_column is not None:
        try:
            data[time_column] = read_dates(data[time_column], time_column)
        except ValueError as exc:
            _abort(json_mode, console, "bad_time_column", str(exc))
        warnings.append(TIME_SERIES_INTERVAL_WARNING)
        if not json_mode:
            console.print(
                f"Time-aware mode: train/test split and CV will be chronological on "
                f"'{time_column}'.",
                style="bold blue",
            )
            console.print(TIME_SERIES_INTERVAL_WARNING, style="italic yellow")

    if target not in data.columns:
        _abort(json_mode, console, "unknown_target",
               f"--target '{target}' not found in CSV.")

    # Drop only rows whose TARGET is NA — those rows can't supervise training
    # and can't be scored. Rows with NAs only in *feature* columns are kept:
    # XGBoost handles them natively and the random_forest/ridge preprocessors
    # impute (see build_preprocessor). This replaces the old blanket
    # df.dropna() at CSV load, which silently discarded ~half the catalogue.
    rows_dropped_target_na = int(data[target].isna().sum())
    try:
        data, not_a_price = rows_with_a_price(data, target, log_target_mode)
    except ValueError as exc:
        _abort(json_mode, console, "bad_target", str(exc))
    if data.empty:
        _abort(json_mode, console, "all_target_na",
               f"every row has a missing value in target column '{target}', or a "
               "price of zero or less.")
    if not_a_price:
        note = zero_price_note(target, not_a_price)
        warnings.append(note)
        if not json_mode:
            console.print(note, style="bold yellow")
    if rows_dropped_target_na > 0 and not json_mode:
        console.print(
            f"Dropped {rows_dropped_target_na} row(s) with a missing "
            f"'{target}' value; {data.shape[0]} rows remain.",
            style="yellow",
        )

    data, outlier_summary = apply_outlier_policy(data, target, policy=outliers)
    if outlier_summary["n_outliers"] > 0 and not json_mode:
        pct = 100.0 * outlier_summary["n_outliers"] / max(outlier_summary["n_total"], 1)
        action_msg = {
            "keep": "kept as-is",
            "warn": "kept as-is — pass --outliers drop or winsorize to mitigate",
            "drop": "dropped",
            "winsorize": "winsorized to the IQR bounds",
        }[outliers]
        console.print(
            f"Outliers in '{target}': {outlier_summary['n_outliers']} of "
            f"{outlier_summary['n_total']} rows ({pct:.1f}%) outside "
            f"[{outlier_summary['lower']:.2f}, {outlier_summary['upper']:.2f}] — {action_msg}.",
            style="bold yellow",
        )
        print("")

    feature_outlier_candidates = [
        c for c in data.columns if c != target and c != time_column
    ]
    # Under winsorize the model learns and applies the caps itself (from the
    # training split only), so training runs on the uncapped rows. The capped
    # copy still drives the diagnostics and feature ranking below.
    winsorize_features = feature_outliers == "winsorize"
    uncapped_data = data
    data, feature_outlier_summary = apply_feature_outlier_policy(
        data, feature_outlier_candidates, policy=feature_outliers
    )
    if feature_outlier_summary["n_outliers_total"] > 0 and not json_mode:
        pct = (
            100.0 * feature_outlier_summary["n_outliers_total"]
            / max(feature_outlier_summary["n_total"], 1)
        )
        feature_action_msg = {
            "keep": "kept as-is",
            "warn": "kept as-is — pass --feature-outliers drop or winsorize to mitigate",
            "drop": "rows dropped",
            "winsorize": "capped per column; the model applies the same caps when predicting",
        }[feature_outliers]
        affected = {
            col: stats for col, stats in feature_outlier_summary["per_column"].items()
            if stats["n_outliers"] > 0
        }
        affected_details = ", ".join(
            f"{col} ({stats['n_outliers']})" for col, stats in affected.items()
        )
        console.print(
            f"Outliers in feature columns: {feature_outlier_summary['n_outliers_total']} "
            f"of {feature_outlier_summary['n_total']} rows ({pct:.1f}%) affected "
            f"[{affected_details}] — {feature_action_msg}.",
            style="bold yellow",
        )
        print("")

    feature_data = data.drop(columns=[time_column]) if time_column else data
    high_vars = find_high_variation_features(feature_data)
    low_vars = find_no_variation_features(feature_data)
    exclusions = find_auto_exclusions(feature_data, target)

    if not json_mode:
        print("")
        console.print("Low-information features detected:")
        console.print(f"No information content: {low_vars}")
        console.print(f"High variation (potentially noisy): {high_vars}")
        print("")

    # Interactive: show the same columns auto-mode would leave out, pre-ticked
    # with the reason, plus wide-ranging numeric columns (usually real specs)
    # unticked. The user's final choice replaces the automatic screen.
    auto_exclude = True
    if interactive:
        excluded_names = {e["column"] for e in exclusions}
        choices = [
            questionary.Choice(f"{e['column']} — {e['reason']}", value=e["column"], checked=True)
            for e in exclusions
        ] + [
            questionary.Choice(f"{c} — varies a lot, but numeric specs often do", value=c)
            for c in high_vars
            if c != target and c not in excluded_names
        ]
        if choices:
            to_remove = questionary.checkbox(
                "Which features would you like to remove? ", choices=choices
            ).ask() or []
            data = data.drop(to_remove, axis=1)
            auto_exclude = False

    feature_data = data.drop(columns=[time_column]) if time_column else data

    requested = None
    allow_leaky = allow_leaky_features
    if training_features:
        requested = [c.strip() for c in training_features.split(",")]
    elif expert:
        best_features_ranked = get_most_predictable_features(feature_data, target)
        if not json_mode:
            console.print("Best features detected for prediction:", style="bold white")
            print("")
            print_dataframe(best_features_ranked)

        reasons = {e["column"]: e["reason"] for e in exclusions}
        options = [
            questionary.Choice(
                f"{c} — not recommended: {reasons[c]}" if c in reasons else c, value=c
            )
            for c in feature_data.columns.tolist() if c != target
        ]
        requested = questionary.checkbox(
            "Select the features for training: ", choices=options
        ).ask()
        if not requested:
            _abort(json_mode, console, "missing_features",
                   "You must select training features.")
        # The list showed any leakage warning next to the column itself.
        allow_leaky = True

    # One chooser for every path (CLI auto, expert, -tf, and the MCP tools):
    # auto-selection never picks a leakage, ID-like or single-value column.
    try:
        choice = choose_training_features(
            feature_data, target, requested,
            max_features=max_features or spec_limit(
                data[target], engine=engine, time_aware=time_column is not None,
                log_target_mode=log_target_mode,
            ),
            allow_leaky=allow_leaky, auto_exclude=auto_exclude,
        )
    except FeatureChoiceError as e:
        _abort(json_mode, console, e.code, str(e))
    if choice.leaky_requested:
        _abort(json_mode, console, "target_leakage",
               "; ".join(f"'{d['feature']}' {d['reason']}" for d in choice.leaky_requested)
               + " Remove it from -tf, or pass --allow-leaky-features to train on it anyway.")
    for note in choice.notes:
        warnings.append(note)
        if not json_mode:
            console.print(note, style="yellow")
    selected_columns = choice.selected

    if requested is None and not json_mode:
        n_candidates = feature_data.shape[1] - 1 - len(choice.excluded)
        console.print(
            f"Auto-selected features for training: {selected_columns}", style="bold blue"
        )
        if n_candidates > len(selected_columns):
            console.print(
                f"Auto-selected {len(selected_columns)} of {n_candidates} features "
                f"(use --max-features to override or pass -tf).",
                style="italic",
            )
        print("")

    target_column = target

    if time_column is not None and time_column in selected_columns:
        selected_columns = [c for c in selected_columns if c != time_column]

    training_data = (
        uncapped_data.loc[data.index, data.columns] if winsorize_features else data
    )
    if log_target_mode == "on" and not (
        pd.to_numeric(training_data[target], errors="coerce") > 0
    ).all():
        _abort(json_mode, console, "log_target_non_positive",
               "--log-target on requires every price to be above zero.")

    if expert and interactive:
        if questionary.confirm("Plot histograms of the selected features?").ask():
            plotting.plot_histograms(data[selected_columns])
        if not json_mode:
            print("")

    if expert and not json_mode:
        console.print("Numerical feature analysis:", style="bold white")
        print("")
        print_feature_stats(data[list(Get_Column_Types(data[selected_columns])[0])])
        print("")

    if expert:
        if tune is None and interactive:
            tune = questionary.confirm(
                "Run hyperparameter tuning (slower, usually higher accuracy)?"
            ).ask()
        tune = bool(tune)
        engine = algorithm

    def fit(tune):
        try:
            return fit_price_model(
                training_data, selected_columns, target_column, engine=engine,
                tune=tune, budget=budget, log_target_mode=log_target_mode,
                time_column=time_column, winsorize_features=winsorize_features,
                source_csv=os.path.abspath(input),
            )
        except ValueError as e:
            _abort(json_mode, console, "training_failed", str(e))

    spinner = None
    if not json_mode and _CAN_SPIN:
        spinner = Halo(text=f"Training ({engine}, budget={budget})...", spinner="pong")
        spinner.start()
    fitted = fit(tune if expert else None)
    if spinner is not None:
        spinner.stop()
    if not json_mode:
        if expert:
            print_feature_weights(fitted.importances or [])
        elif fitted.algorithm == "blend":
            console.print("Built a blend: " + ", ".join(
                f"{_MEMBER_NAMES[name]} {weight:.0%}" for name, weight in fitted.scores.items()
            ))
        else:
            console.print(f"Selected best algorithm: [bold]{fitted.algorithm}[/bold]")
            for name, score in fitted.scores.items():
                console.print(f"  {name}: CV R² = {round(score, 3)}")
        console.print("Training finished.", style="green")
        print("")

    mae, r2, p_value, rmse = evaluate_estimates(
        fitted.checked_actual, fitted.checked_estimate
    )

    # Quality label, computed once and used in both the Rich and JSON paths.
    # Shared with the MCP layer via p2predict.quality (single source of truth).
    quality_label = r2_quality_label(r2)
    # Same gate the MCP verdict uses, so the two surfaces can't drift.
    # Scored before any tuning below, so it is consistent with the R2/MAE
    # printed beside it.
    bias = bias_assessment(fitted.checked_actual, fitted.checked_estimate)

    if not json_mode:
        if expert:
            console.print("Model Key Performance Metrics:", style="bold white")
            console.print(f"Model R² Score: {round(r2, 2)}")
            console.print(f"Mean Absolute Error: {round(mae, 2)}")
            console.print(f"RMSE: {round(rmse, 2)}")
            console.print(f"Residual bias p-value: {round(p_value, 4)}")
            if bias["ci_pct"] is not None:
                console.print(
                    f"Median relative residual: {bias['median_pct']:+.1f}% "
                    f"(95% CI {bias['ci_pct'][0]:+.1f}% to {bias['ci_pct'][1]:+.1f}%) "
                    f"— {bias['status']} vs the ±{bias['band_pct']:.0f}% band"
                )
            print("")
        else:
            console.print("Model Performance Summary:", style="bold white")
            style = {"Excellent": "bold green",
                     "Good": "bold yellow",
                     "Needs Improvement": "bold red"}[quality_label]
            console.print(f"Model Quality: {quality_label}", style=style)
            console.print(f"R² Score: {round(r2 * 100, 1)}%")
            console.print(f"Mean Absolute Error: {round(mae, 2)}")
            console.print(f"RMSE: {round(rmse, 2)}")
            # Judged on how BIG the bias is, not on whether n was large enough
            # to detect any at all -- see research/bias_gate_materiality.md.
            if bias["status"] == "material":
                way = "low" if (bias["median_pct"] or 0) > 0 else "high"
                console.print(
                    f"This model reads about {abs(bias['median_pct']):.0f}% {way} on a "
                    "typical part — consider expert mode for tuning.",
                    style="italic bold yellow",
                )
            elif bias["status"] == "unresolved" and bias["resolution_pct"] is not None:
                console.print(
                    f"Too few parts were checked to rule out a systematic error "
                    f"smaller than ±{bias['resolution_pct']:.0f}% — treat single-part "
                    "numbers as indicative.",
                    style="italic yellow",
                )
            if quality_label == "Needs Improvement":
                console.print(
                    "Recommendation: try expert mode with --tune, or collect more data.",
                    style="bold",
                )
            print("")

    # Fallback prompt for the legacy expert+interactive flow. Skip it if
    # the user already passed --report PATH — we'll write the report after
    # save and don't want to ask twice.
    if expert and interactive and report is None:
        if questionary.confirm("Generate the model quality PDF report?").ask():
            report = Prompt.ask("Enter PDF name (e.g., report.pdf)")

    if expert and interactive and not tune:
        if questionary.confirm(
            "Run hyperparameter tuning now to try for a better model?"
        ).ask():
            tune_spinner = Halo("Tuning...", spinner="pong")
            tune_spinner.start()
            tuned = fit(True)
            tune_spinner.stop()
            mae_t, r2_t, _, _ = evaluate_estimates(
                tuned.checked_actual, tuned.checked_estimate
            )
            console.print(
                f"Tuned R²={round(r2_t, 3)} (was {round(r2, 3)}), "
                f"MAE={round(mae_t, 2)} (was {round(mae, 2)})"
            )
            if r2_t > r2:
                console.print("Keeping tuned model.", style="bold green")
                fitted, mae, r2 = tuned, mae_t, r2_t
            else:
                console.print("Tuned model did not improve; keeping original.", style="italic")
            print("")

    algorithm = fitted.algorithm
    model_metadata = fitted.metadata()
    quality = build_quality_report(model_metadata, fitted.importances)
    importances_block = [
        {"feature": k, "importance": float(v)} for k, v in fitted.importances or []
    ]
    if not json_mode:
        console.print(Panel(quality["assessment"]["headline"], title="Can you trust it?"))
        if "two_error_figures" in quality["metrics"]:
            console.print(quality["metrics"]["two_error_figures"], style="italic")
        print("")

    saved_model_path: str | None = None
    if interactive:
        if questionary.confirm("Save the model?").ask():
            model_name = questionary.text("Enter model name (e.g., my_model.model)").ask()
            SaveModel(model_metadata, model_name)
            saved_model_path = model_name
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"{algorithm}_{safe_filename_part(target)}_{timestamp}"
        saved_model_path = model_name = save_new_model(
            model_metadata, Path("models"), stem
        ).as_posix()
        if not json_mode:
            console.print(f"Model saved to {model_name}", style="bold green")

    report_path: str | None = None
    if report:
        plotting.plot_results_pdf(
            fitted.checked_actual,
            fitted.checked_estimate,
            report,
            target_name=target,
            model_name=algorithm,
            n_train=fitted.n_trained,
            training_date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            feature_importances=fitted.importances,
        )
        report_path = report
        if not json_mode:
            console.print(f"PDF report written to {report}", style="bold green")

    if not json_mode:
        print("")
        return

    # ---- JSON path ----
    response.update({
        "input": {
            "csv_path": str(input),
            "rows_loaded": rows_loaded,
            "rows_dropped_target_na": rows_dropped_target_na,
            "rows_used": int(data.shape[0]),
            "rows_after_outlier_handling": int(data.shape[0]),
            "target": target,
        },
        "time_column": time_column,
        "outliers": {
            "target": _outlier_summary_block(outlier_summary),
            "features": _feature_outlier_summary_block(feature_outlier_summary),
        },
        "low_info_features": {
            "no_information": list(low_vars),
            "high_variation": list(high_vars),
        },
        "features_selected": list(selected_columns),
        "excluded_features": list(choice.excluded),
        "algorithm_selected": algorithm,
        "log_target": fitted.log_target,
        "log_target_decision": fitted.log_target_decision,
        "cv_scores": {} if algorithm == "blend" else fitted.scores,
        "blend_weights": fitted.scores if algorithm == "blend" else {},
        "assessment": quality["assessment"],
        "feature_importances": importances_block,
        "evaluation": {
            "r2": float(r2),
            "mae": float(mae),
            "rmse": float(rmse),
            "residual_bias_p_value": float(p_value),
            "quality_label": quality_label,
        },
        "model_path": saved_model_path,
        "report_path": report_path,
        "warnings": warnings,
    })
    emit(response)


if __name__ == "__main__":
    train()
