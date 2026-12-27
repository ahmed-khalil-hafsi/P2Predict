import re

import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data(data, selected_columns, target_column, time_column=None, test_size=0.2):
    """Split into train/test. When time_column is given, the split is
    chronological (last `test_size` of rows after sorting by date is the test
    set) and the time column is excluded from features.
    """
    selected_columns = list(selected_columns)
    if time_column is not None:
        # Avoid leaking the time column into model features and ensure
        # downstream CV is also chronological.
        selected_columns = [c for c in selected_columns if c != time_column]
        # The index is kept: callers look rows up in the table they passed in.
        data = data.sort_values(time_column, kind="stable")

    X = normalise_types(data[selected_columns])
    y = data[target_column]
    numerical_cols, categorical_cols = Get_Column_Types(X)

    if time_column is not None:
        n_test = max(1, int(len(data) * test_size))
        split_at = len(data) - n_test
        X_train, X_test = X.iloc[:split_at], X.iloc[split_at:]
        y_train, y_test = y.iloc[:split_at], y.iloc[split_at:]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=0
        )

    return X_train, X_test, y_train, y_test, numerical_cols, categorical_cols


_SLASHED_DATE = re.compile(r"\s*(\d{1,2})([./-])(\d{1,2})\2(\d{4}|\d{2})(?!\d)")


def read_dates(column, name) -> pd.Series:
    """A time column as something that sorts by time.

    Text dates sort by their first digits, so 15/03/2021 came after 02/11/2024
    and "tested on the latest parts" was not true. And 03/04/2024 is March in
    one country and April in another: the other rows settle it, or it is refused.
    """
    if pd.api.types.is_datetime64_any_dtype(column) or (
        pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
    ):
        dates = column
    else:
        text = column.where(column.notna(), None)
        parts = [
            m.groups() for m in (_SLASHED_DATE.match(str(v)) for v in text if v is not None)
            if m
        ]
        day_first = any(int(a) > 12 for a, *_ in parts)
        month_first = any(int(b) > 12 for _, _, b, _ in parts)
        if day_first and month_first:
            raise ValueError(
                f"Column '{name}' mixes day-first and month-first dates. "
                "Write them all as YYYY-MM-DD."
            )
        if parts and not day_first and not month_first:
            if all(sep == "." for _, sep, _, _ in parts):
                day_first = True        # only ever written day first
            else:
                example = "".join((parts[0][0], parts[0][1], parts[0][2], parts[0][1],
                                   parts[0][3]))
                raise ValueError(
                    f"Can't tell day from month in column '{name}' (for example "
                    f"{example}). Write the dates as YYYY-MM-DD."
                )
        try:
            dates = pd.to_datetime(text, format="mixed", dayfirst=day_first)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Column '{name}' can't be read as dates. Write them as YYYY-MM-DD."
            ) from e
    blank = int(dates.isna().sum())
    if blank:
        raise ValueError(
            f"{blank} row(s) have no date in '{name}', so they can't be put in order. "
            "Fill them in or leave those rows out."
        )
    return dates


def rows_with_a_price(data, target, log_target_mode="auto"):
    """``(rows, not_a_price)``: the rows to train on, and the labels of those left
    out because their price is zero or less.

    A zero in a price list means "not known yet". Trained on as a price, a few
    of them ruined the model without a word. ``log_target_mode="off"`` keeps
    them, for a target such as a margin that can really be zero or below.
    """
    data = data[data[target].notna()]
    price = pd.to_numeric(data[target], errors="coerce")
    unread = price.isna()
    if unread.any():
        raise ValueError(
            f"{int(unread.sum())} value(s) in '{target}' can't be read as a price, "
            f"for example '{data.loc[unread, target].iloc[0]}'. Write the number "
            "alone, without currency or unit, or leave the cell blank."
        )
    data = data.assign(**{target: price})
    if log_target_mode == "off":
        return data, []
    zero = price <= 0
    return data[~zero], list(data.index[zero])


def zero_price_note(target, rows) -> str:
    """What was left out and where to look for it. ``rows``: 0-based labels of the
    file's own rows, so the header makes the first one line 2."""
    lines = ", ".join(str(int(r) + 2) for r in rows[:10])
    return (
        f"{len(rows)} row(s) have a '{target}' of zero or less and were left out: "
        f"that usually means the price isn't known yet (line {lines}"
        f"{' and more' if len(rows) > 10 else ''})."
    )


def select_features(data, columns):
    return data[columns]


def normalise_types(X):
    """Specs as the pipeline reads them: every number a float64, everything
    else an object column of labels.

    A DataFrame handed in from Python can carry int16, nullable Int64, string
    or category columns. Those used to fall through ``Get_Column_Types``, so a
    spec that drives the price was silently given to no transformer at all and
    every part was priced as if it had the same value.
    """
    out = {}
    for name in X.columns:
        column = X[name]
        if pd.api.types.is_bool_dtype(column) or isinstance(
            column.dtype, pd.CategoricalDtype
        ):
            out[name] = column.astype(object)
        elif pd.api.types.is_numeric_dtype(column):
            out[name] = pd.to_numeric(column, errors="coerce").astype("float64")
        elif pd.api.types.is_string_dtype(column) and column.dtype != object:
            out[name] = column.astype(object).where(column.notna(), None)
        else:
            out[name] = column
    return pd.DataFrame(out, index=X.index)


def Get_Column_Types(X):
    numerical_cols = X.select_dtypes(include=["number"]).columns
    # On current pandas (2.x/3.x), "object" implicitly covers string columns.
    # Pandas 4 plans to change that — we'll add "str" / pd.StringDtype here
    # when the runtime exposes it without raising on older versions.
    categorical_cols = X.select_dtypes(
        include=["object", "bool", "category", "string", "boolean"]
    ).columns
    unusable = [
        c for c in X.columns
        if c not in numerical_cols and c not in categorical_cols
    ]
    if unusable:
        kinds = ", ".join(f"'{c}' ({X[c].dtype})" for c in unusable)
        raise ValueError(
            f"P2Predict can't price on {kinds}. Drop the column, or pass a date "
            "column as the time column instead of as a spec."
        )
    return numerical_cols, categorical_cols
