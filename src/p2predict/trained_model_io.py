import datetime
import itertools
import os
import re
from pathlib import Path

import joblib
import sklearn

from p2predict.input_checks import check_csv_sanity, read_parts_csv  # noqa: F401


def _package_version() -> str:
    """The installed package version, from pyproject.toml via its metadata.

    This used to be a hard-coded string that fell behind the releases (it
    said v1.1.0 while pyproject said 1.3.0). An editable install only
    refreshes its metadata on reinstall, so a dev checkout can still lag
    until `pip install -e .` / `uv sync` runs again.
    """
    import importlib.metadata

    try:
        return "v" + importlib.metadata.version("p2predict")
    except importlib.metadata.PackageNotFoundError:
        return "v0.0.0+unknown"


# Stamped into every saved model as `p2predict_version`.
P2PREDICT_VERSION = _package_version()


def SaveModel(model_metadata, model_name):
    # joblib.dump doesn't create missing parent directories (e.g. a fresh
    # install's default "models/" folder), and would otherwise crash after
    # training already finished, losing the in-memory model.
    parent = Path(model_name).parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_metadata, model_name)


_NOT_IN_A_FILE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def safe_filename_part(text: str) -> str:
    """``text`` fit to be part of a file name on every system. For values that
    come from the user's data, such as a column name in a model's file name.
    Spaces and other letters stay."""
    return _NOT_IN_A_FILE_NAME.sub("_", str(text))[:60].strip(" .") or "price"


def save_new_model(model_metadata, folder: Path, stem: str) -> Path:
    """Save under ``stem``, or ``stem_2``, ``stem_3``... if that is taken.

    Two trainings can finish within the same second, even at the same time, so
    the name is claimed atomically. The file appears complete or not at all.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for n in itertools.count(1):
        path = folder / (f"{stem}.model" if n == 1 else f"{stem}_{n}.model")
        try:
            path.touch(exist_ok=False)
            break
        except FileExistsError:
            continue
    partial = path.with_suffix(".partial")
    try:
        joblib.dump(model_metadata, partial)
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        raise
    return path


def LoadModel(model_file):
    """The saved model. A file that isn't one raises ValueError; a file that
    can't be opened keeps its own OSError (missing, no permission)."""
    name = Path(model_file).name
    try:
        loaded = joblib.load(model_file)
    except (OSError, MemoryError):
        raise
    except Exception as exc:  # unpickling arbitrary bytes can raise anything
        raise ValueError(
            f"'{name}' can't be opened as a P2Predict model. It may be another kind "
            "of file (such as the CSV), be damaged, or have been saved with "
            "incompatible package versions. Choose a .model file, or train the "
            f"model again. (Cause: {type(exc).__name__}: {str(exc)[:120]})"
        ) from exc
    if not isinstance(loaded, dict) or not {"model", "target_feature"} <= loaded.keys():
        raise ValueError(
            f"'{name}' is not a P2Predict model. Choose a .model file made by "
            "p2predict-train."
        )
    return loaded


def Serialize_Trained_Model(
    algorithm,
    selected_columns,
    target_column,
    model,
    r2,
    log_target=False,
    background_sample=None,
    calibration=None,
    feature_domain=None,
):
    """Pack a trained model and provenance metadata.

    ``background_sample`` is a small (typically ~100-row) DataFrame of raw
    pre-preprocessor feature rows. It is required for SHAP's LinearExplainer
    on linear models (which needs it to estimate E[x_i]); it is ignored by
    TreeExplainer.

    ``calibration`` is the dict returned by
    ``p2predict.intervals.compute_calibration_residuals`` — the test-set
    residuals (in log space when log-target is active, target space
    otherwise) used by split-conformal to compute likely-range intervals.

    ``feature_domain`` is ``{column: {"min": float, "max": float}}`` over the
    numeric training features — the box the model was actually built in, used
    by ``p2predict.domain`` to tell a user when a part sits outside it. A few
    floats; no effect on prediction. Models saved without it fall back to
    approximating the range from ``background_sample``, which is a subset and
    so errs toward over-reporting rather than missing an out-of-domain part.

    All three fields are optional for backwards compatibility. Older models
    still load and predict; ``--explain`` and ``--interval`` refuse to
    run on models that lack the relevant field, with a helpful message.
    """
    return {
        "model": model,
        "features": list(selected_columns),
        "target_feature": target_column,
        "model_name": algorithm,
        "r2": str(r2),
        "log_target": bool(log_target),
        "training_date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scikit_learn_version": sklearn.__version__,
        "p2predict_version": P2PREDICT_VERSION,
        "background_sample": background_sample,
        "calibration": calibration,
        "feature_domain": feature_domain,
    }


def load_csv_file(file):
    return check_csv_sanity(file)
