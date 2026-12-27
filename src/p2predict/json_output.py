"""Stable JSON output schema for P2Predict's CLIs.

When either CLI is invoked with ``--json``, all human-facing output is
suppressed and a single JSON document is emitted to stdout instead.
Stderr stays clean (no spinner, no logo). Exit code is 0 on success,
1 on error — including on errors, where a JSON-shaped error document
is still emitted to stdout so an agent that piped the output can parse
it instead of seeing a Rich-formatted abort message.

Schema versioning
-----------------
Every JSON document includes a top-level ``schema_version`` field
(currently "1.0"). When fields are added we can leave the version
alone; when fields are renamed or removed we bump the major number.
Tests in tests/test_json_output.py lock in the field names so this
doesn't drift accidentally.

Predict (``p2predict ... --json``)
----------------------------------
::

    {
      "schema_version": "1.0",
      "command": "predict",
      "model": {
        "path": str,
        "algorithm": str,
        "target": str,
        "version": str,            # the p2predict_version saved in the model
        "log_target": bool,
        "features": [str, ...]
      },
      "mode": "inline" | "batch" | "screen" | "interactive",
      "predictions": [             # one entry per input row
        {
          "input": {feature: value, ...},
          "prediction": float,
          "decision": str,         # batch mode only, as in "judgment" below
          "note": str              # batch mode only: a spec that is missing,
                                   # unreadable or new to the model, or ""
        },
        ...
      ],
      "interval": null | {         # present when --interval N was passed; null
                                   # when this model can't give one, and why is
                                   # in "interval_unavailable"
        "coverage": float,         # e.g. 0.90
        "coverage_supported": float,  # less when too few parts were checked
        "per_row": [
          {"low": float, "high": float, "prediction": float},
          ...
        ],
        "soft_warning": str | null # non-null when calibration is small
      },
      "explanation": [             # present when --explain was passed
        {                          # one entry per input row
          "baseline": float,
          "prediction": float,
          "log_target": bool,
          "contributions": [{"feature": str, "value": float}, ...],
          "multiplicative_factors":     # only for log-target models
              [{"feature": str, "factor": float}, ...] | null,
          "dollar_attribution":         # only for log-target models, labelled
                                        # approximate in the README
              [{"feature": str, "value": float}, ...] | null,
          "residual": float
        },
        ...
      ],
      "whatif": {                  # present when --whatif "Feature:NewVal,..." was passed
        "changes": {feature: {"from": value, "to": value}, ...},
        "base_prediction": float,
        "counterfactual_prediction": float,
        "delta": float,
        "delta_pct": float,
        "log_target": bool,
        "multiplicative_factor": float | null,
        "changed_contributions": [{"feature": str, "value": float}, ...],
        "interaction_contribution": float,
        "interaction_is_material": bool,
        "base_interval": {"low": float, "high": float} | null,
        "cf_interval": {"low": float, "high": float} | null
      },
      "judgment": {                # with -p, and with -i --screen
        "decision": "benchmark" | "negotiate" | "compare_only" | "get_quote",
        "say_to_user": str, "next_step": str,
        "never_say": [str, ...], "because": [str, ...]
      },
      "whatif_judgment": {...},    # the same block for the --whatif comparison
      "quote": {                   # present when --quote PRICE was passed
        "quote": float, "estimate": float | null, "gap": float | null,
        "gap_pct": float | null, "position": str,
        "this_far": int | null, "of": int,   # checked parts at least this far off
        "gap_per_year": float,               # with --volume
        "priced_without_this_part": bool,    # true when the model was trained on
                                             # these specs, so the estimate came
                                             # from folds that never saw them
        "ask_the_supplier": [str, ...],      # when the quote is on the high side
        "judgment": {...}, "low": float, "high": float, "in_domain": {...}
      },
      "screening": {               # present in screen mode (-i --screen COLUMN)
        "n_parts": int, "worth_a_call": int, "expected_by_chance": int | null,
        "already_bought": int,       # rows whose specs AND price are in the
                                     # training file: your own price list
        "check_units": int, "not_judged": int, "saved_to": str | null,
        "price_column_used": str,
        "without_volume": int,       # flagged parts with no readable volume
        "parts": [{"id", "paid", "estimate", "low", "high", "over_pct",
                   "money_over", "position", "this_far", "decision", "note"}, ...]
      },
      "batch": {                   # present in batch mode (-i)
        "csv_path": str,           # where predictions got written
        "n_rows": int,
        "needs_attention": int,    # rows with a "note"
        "prediction_column": str   # the names the added columns got
      }
    }

Train (``p2predict-train ... --json``)
--------------------------------------
::

    {
      "schema_version": "1.0",
      "command": "train",
      "input": {
        "csv_path": str,
        "rows_loaded": int,
        "rows_after_outlier_handling": int,
        "target": str
      },
      "mode": "auto" | "expert",
      "time_column": str | null,
      "outliers": {
        "target": {
          "policy": str,           # keep / warn / drop / winsorize
          "applied": str,          # the action that actually changed data
          "n_outliers": int,
          "n_total": int,
          "lower": float | null,
          "upper": float | null
        },
        "features": {
          "policy": str,
          "applied": str,
          "n_outliers_total": int,
          "per_column": {col: {"n_outliers": int,
                               "lower": float,
                               "upper": float}, ...}
        }
      },
      "low_info_features": {
        "no_information": [str, ...],
        "high_variation": [str, ...]
      },
      "features_selected": [str, ...],
      "excluded_features": [             # auto-mode only; empty with -tf/expert
        {"column": str,
         "kind": "leakage" | "id_like" | "constant",
         "reason": str},
        ...
      ],
      "algorithm_selected": str,
      "log_target": bool,
      "log_target_decision": str,        # "auto:positive_price" | "auto:skew=<value>" |
                                         # "manual:on" | "manual:off"
      "cv_scores": {algo: float, ...},   # auto-mode with the search engine
      "blend_weights": {member: float},  # auto-mode with the blend, adding up to 1
      "assessment": {"verdict": str, "headline": str, ...},   # can it be trusted?
      "feature_importances": [
        {"feature": str, "importance": float},
        ...
      ],
      "evaluation": {
        "r2": float,
        "mae": float,
        "rmse": float,
        "residual_bias_p_value": float,
        "quality_label": "Excellent" | "Good" | "Needs Improvement"
      },
      "model_path": str | null,    # null if not saved (interactive declined)
      "report_path": str | null,   # null unless --report PATH was passed
      "warnings": [str, ...]       # e.g. interval caveat when --time-column is set
    }

Errors (any command, when --json is set)
----------------------------------------
::

    {
      "schema_version": "1.0",
      "command": "predict" | "train",
      "error": {
        "code": str,                # short identifier, e.g. "missing_input"
        "message": str              # human-readable description
      }
    }
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import click

JSON_SCHEMA_VERSION = "1.0"


def to_json(payload: Any, **kwargs: Any) -> str:
    """Serialise to standards-compliant JSON, for the CLIs and the MCP server.

    A blank spec reaches us as NaN, which ``json`` would print as a bare
    ``NaN`` that strict parsers reject. Those become ``null``.
    """
    try:
        return json.dumps(payload, default=_json_default, allow_nan=False, **kwargs)
    except ValueError:
        return json.dumps(
            _nan_to_none(payload), default=_json_default, allow_nan=False, **kwargs
        )


def _nan_to_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if not isinstance(obj, float):
        try:
            return _nan_to_none(_json_default(obj))
        except TypeError:
            return obj
    return obj if math.isfinite(obj) else None


def emit(payload: dict[str, Any]) -> None:
    """Write the JSON payload to stdout. Single source of truth so the
    serialisation options stay consistent across the two CLIs."""
    # A pipe on Windows can't carry every letter; \u escapes always get through.
    encoding = (getattr(sys.stdout, "encoding", None) or "utf-8").lower()
    escape = not encoding.replace("-", "").startswith("utf")
    sys.stdout.write(to_json(payload, indent=2, ensure_ascii=escape))
    sys.stdout.write("\n")
    sys.stdout.flush()


def tolerate_any_letter() -> None:
    """Print a "?" rather than crash on a letter the terminal or pipe can't show."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass            # captured or replaced by the caller


class JsonErrorCommand(click.Command):
    """A command whose ``--json`` errors are JSON too, whatever went wrong: a
    mistyped option, a file that can't be opened, a value that can't be read."""

    json_name = ""

    def main(self, args=None, prog_name=None, complete_var=None,
             standalone_mode=True, **extra):
        args = list(sys.argv[1:] if args is None else args)
        tolerate_any_letter()
        if not standalone_mode:
            return super().main(args, prog_name, complete_var, False, **extra)
        as_json = "--json" in args
        try:
            if not as_json:
                return super().main(args, prog_name, complete_var, True, **extra)
            result = super().main(args, prog_name, complete_var, False, **extra)
        except click.ClickException as exc:
            emit_error(self.json_name, "bad_options", exc.format_message())
        except (OSError, ValueError) as exc:
            # What the system says about a file, or the model stack about a value.
            code = "file_error" if isinstance(exc, OSError) else "invalid_input"
            if as_json:
                emit_error(self.json_name, code, str(exc))
            click.echo(f"Aborted: {exc}", err=True)
            raise SystemExit(1)
        # --version and --help return their exit code; a command, its result.
        raise SystemExit(result if type(result) is int else 0)


def emit_error(command: str, code: str, message: str, exit_code: int = 1) -> None:
    """Emit a JSON error document and exit non-zero.

    Used in place of ``console.print('Aborted: ...'); raise SystemExit(1)``
    when ``--json`` is active so callers piping stdout to ``jq`` (or an
    agent) still get a parseable document on failure.
    """
    emit({
        "schema_version": JSON_SCHEMA_VERSION,
        "command": command,
        "error": {"code": code, "message": message},
    })
    raise SystemExit(exit_code)


def _json_default(obj: Any) -> Any:
    """Coerce non-JSON-native types we routinely return from the model
    stack (numpy scalars, pandas/numpy timestamps, dataclasses) into
    plain Python so json.dump doesn't choke.

    Anything that survives this and still isn't serialisable will raise
    TypeError, which is what we want — better an explicit failure than a
    silent string-cast that lies about the field's type.
    """
    # numpy scalars
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover — numpy is a hard dep
        pass
    # pandas timestamps
    try:
        import pandas as pd
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
    except ImportError:  # pragma: no cover — pandas is a hard dep
        pass
    # dataclasses
    if hasattr(obj, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(obj)
    raise TypeError(
        f"Cannot serialise object of type {type(obj).__name__} to JSON. "
        "Coerce it in the CLI before emitting."
    )
