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
        data = data.sort_values(time_column).reset_index(drop=True)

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
