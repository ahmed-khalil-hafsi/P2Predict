"""Reading and writing the user's CSV files."""

from __future__ import annotations

import codecs
import csv
import gzip
import io
import itertools
import os
import re
import tempfile
import warnings
from pathlib import Path

import pandas as pd
from rich.console import Console

# Route warnings to stderr so that `--json` callers get a pure-JSON stdout.
# A module-level Console() on stdout used to print the NA warning *before*
# the JSON document, making `p2predict-train --json` output unparseable.
console = Console(stderr=True)

# Text pandas reads as "missing" by default but that is a real value in parts
# data: NA is North America, None is a finish ("no coating"). They stay missing
# in numeric and true/false columns, where they can't be anything else.
REAL_TEXT_VALUES = frozenset({"NA", "None"})

_COMMA_DECIMAL = re.compile(r"[+-]?(\d{1,3}(\.\d{3})+|\d+),\d+")
_POINT_DECIMAL = re.compile(r"[+-]?\d*\.\d+")
# 1.250 is 1250 in Germany and 1.25 in Britain. 0.125 can only be a decimal.
_THOUSANDS_OR_DECIMAL = re.compile(r"[+-]?[1-9]\d{0,2}(\.\d{3})+")
_WHOLE = re.compile(r"[+-]?\d+")


class CsvReadError(ValueError):
    """A CSV that can't be used, with a message fit to show the user."""


def _missing_markers() -> list[str]:
    from pandas._libs.parsers import STR_NA_VALUES

    return sorted(STR_NA_VALUES - REAL_TEXT_VALUES)


def _decode(file) -> tuple[str, str]:
    """The file's text and the encoding it was in."""
    raw = Path(file).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if raw[:4] == b"PK\x03\x04":
        raise CsvReadError(
            f"'{file}' is an Excel workbook or a zip archive. Save it as CSV first"
        )
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16"), "utf-16"
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), "cp1252"


def _find_separator(text: str) -> str:
    """The separator that splits the first rows into the same columns as the
    header, quotes respected. Comma when in doubt."""
    lines = list(itertools.islice(
        (line for line in io.StringIO(text) if line.strip()), 50
    ))

    def fit(sep):
        rows = list(csv.reader(lines, delimiter=sep))
        width = len(rows[0]) if rows else 0
        if width < 2:
            return 0.0, 0
        return sum(len(r) == width for r in rows) / len(rows), width

    best = ","
    for sep in (";", "\t"):
        if fit(sep) > fit(best):
            best = sep
    return best


def _refuse_longer_rows(text: str, sep: str) -> None:
    """A row with more values than the header has columns means a separator inside
    a value. Every value after it would land in the wrong column."""
    rows = csv.reader(io.StringIO(text), delimiter=sep)
    width = len(next(rows, []))
    for row in rows:
        if any(cell.strip() for cell in row[width:]):
            raise CsvReadError(
                f"Line {rows.line_num} has more values than there are columns. Is there "
                f"a '{sep}' inside a value? Put quotes around it"
            )


def _localise_numbers(df: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Settle what "1,5" and "1.250" mean in a semicolon or tab separated file.

    pandas would read 1.250 as 1.25 even next to a column of 12,5: a price a
    thousand times too low. So the file's own cells decide, and a file that
    gives no clue is refused instead of guessed at.
    """
    markers = set(_missing_markers()) | REAL_TEXT_VALUES
    numeric: dict[int, list[str]] = {}
    for i in range(raw.shape[1]):
        cells = [c for c in (str(v).strip() for v in raw.iloc[:, i]) if c not in markers]
        if cells and all(
            _WHOLE.fullmatch(c) or _COMMA_DECIMAL.fullmatch(c)
            or _POINT_DECIMAL.fullmatch(c) or _THOUSANDS_OR_DECIMAL.fullmatch(c)
            for c in cells
        ):
            numeric[i] = cells

    def has_points(cells):
        return any(
            _POINT_DECIMAL.fullmatch(c) and not _THOUSANDS_OR_DECIMAL.fullmatch(c)
            for c in cells
        )

    commas = {i for i, cells in numeric.items() if any(map(_COMMA_DECIMAL.fullmatch, cells))}
    points = {i for i, cells in numeric.items() if has_points(cells)}
    unclear = {
        i for i, cells in numeric.items()
        if i not in commas | points and any(map(_THOUSANDS_OR_DECIMAL.fullmatch, cells))
    }
    if commas & points or (unclear and bool(commas) == bool(points)):
        i = min(commas & points or unclear)
        example = next(
            c for c in numeric[i]
            if _THOUSANDS_OR_DECIMAL.fullmatch(c) or _COMMA_DECIMAL.fullmatch(c)
        )
        raise CsvReadError(
            f"Can't tell how numbers are written in column '{df.columns[i]}': "
            f"'{example}' could use '.' or ',' for thousands or for decimals. "
            "Save the file without thousands separators and try again"
        )

    for i in commas | (unclear if commas else set()):
        cells = raw.iloc[:, i].astype(str).str.strip()
        cells = cells.where(~cells.isin(markers))
        numbers = pd.to_numeric(
            cells.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        )
        df.isetitem(i, numbers.to_numpy())
    # With no decimals at all to go by, a semicolon means a comma-decimal Excel.
    return df, "." if points and not commas else ","


_THOUSANDS = re.compile(r"[+-]?[1-9]\d{0,2}(,\d{3})+(\.\d+)?")
_PLAIN = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def read_thousands(column: pd.Series) -> pd.Series:
    """A text column with "250,000" in it, as numbers. Left alone otherwise, and
    when another cell shows that the comma is a decimal ("12,5").

    One such cell turns the whole column into text. Its volume then counted as
    nothing and its weight as unknown, on the biggest lines of the file. Cells
    that aren't numbers at all ("20 pins", "TBD") stay as they are.
    """
    if pd.api.types.is_numeric_dtype(column):
        return column
    text = column.map(lambda v: v.strip() if isinstance(v, str) else v)
    cells = [v for v in text if isinstance(v, str) and v]
    grouped = {v for v in cells if _THOUSANDS.fullmatch(v)}
    numbers = [v for v in cells if v in grouped or _PLAIN.fullmatch(v)]
    if not grouped or any(
        "," in v and re.fullmatch(r"[+-]?[\d.,]+", v) for v in cells if v not in grouped
    ):
        return column
    # Mostly words with a stray "1,200" among them is a text column.
    if 2 * len(numbers) < len(cells):
        return column
    out = text.map(
        lambda v: v.replace(",", "") if isinstance(v, str) and v in grouped else v
    )
    if len(numbers) == len(cells):
        return pd.to_numeric(out.where(out != "", None))
    return out


def read_parts_csv(file, text_columns=(), as_written=()) -> pd.DataFrame:
    """Read a CSV of parts, for training or for batch prediction.

    The single reader behind every path that takes a CSV, so the same file
    means the same thing everywhere. On top of ``pd.read_csv`` it keeps "NA"
    and "None" as values in text columns, and reads semicolon or tab separated
    files, decimal commas, and files saved by Windows programs.

    ``text_columns`` names columns known to hold text, such as a model's
    categories: a column with nothing but "NA" in it looks empty otherwise.

    ``as_written`` names columns to return exactly as typed, such as the part
    number: 000123 is not 123.

    Raises :class:`CsvReadError`, or ``FileNotFoundError`` when there is no file.
    """
    text, encoding = _decode(file)
    declared = re.match(r"sep=(.)\r?\n", text)  # a line Excel adds for itself
    if declared:
        text = text[declared.end():]
    sep = declared.group(1) if declared else _find_separator(text)

    try:
        # index_col=False: with a separator at the end of every row, pandas would
        # take the first column for row names and shift all the others by one.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)
            df = pd.read_csv(io.StringIO(text), sep=sep, index_col=False)
        _refuse_longer_rows(text, sep)
        if df.empty:
            raise CsvReadError("CSV file is empty")
        gaps = [
            i for i, col in enumerate(df.columns)
            if df.iloc[:, i].isna().any() and (
                col in text_columns or (
                    df.dtypes.iloc[i] == object
                    and df.iloc[:, i].dropna().map(lambda v: isinstance(v, str)).all()
                )
            )
        ]
        decimal = "."
        if sep == ",":
            for i in range(df.shape[1]):
                df.isetitem(i, read_thousands(df.iloc[:, i]))
        if gaps or sep != "," or any(c in df.columns for c in as_written):
            raw = pd.read_csv(
                io.StringIO(text), sep=sep, dtype=str, keep_default_na=False,
                index_col=False,
            )
            if len(raw) == len(df) and raw.shape[1] == df.shape[1]:
                if sep != ",":
                    df, decimal = _localise_numbers(df, raw)
                markers = _missing_markers()
                for i in gaps:
                    if df.dtypes.iloc[i] == object or df.iloc[:, i].isna().all():
                        cells = raw.iloc[:, i]
                        df.isetitem(i, cells.where(~cells.isin(markers)).to_numpy())
                for i, col in enumerate(df.columns):
                    if col in as_written:
                        df.isetitem(i, raw.iloc[:, i].to_numpy())
    except pd.errors.EmptyDataError:
        raise CsvReadError("CSV file is empty") from None
    except pd.errors.ParserError as e:
        raise CsvReadError(f"Invalid CSV format in '{file}': {e}") from e

    empty_header_positions = [
        i + 1 for i, col in enumerate(df.columns)
        if isinstance(col, str) and col.strip() == ""
    ]
    if empty_header_positions:
        raise CsvReadError(
            f"CSV file contains empty column(s) at position(s): {empty_header_positions}"
        )
    # What write_parts_csv needs to save it the way it came.
    df.attrs["csv_format"] = {"sep": sep, "decimal": decimal, "encoding": encoding}
    return df


def unused_name(name: str, taken) -> str:
    """``name``, or ``name_2``, ``name_3``... if the file already has it."""
    names, n = set(taken), 1
    while (name if n == 1 else f"{name}_{n}") in names:
        n += 1
    return name if n == 1 else f"{name}_{n}"


def add_columns_to_csv(source, columns: dict, output) -> dict[str, str]:
    """Save the CSV ``source`` to ``output`` with ``columns`` added at the end.

    Every cell of the user's file stays exactly as typed: read as numbers and
    written back, 000123 became 123 and part number 1E5 became 100000.0. A
    column the file already has is never replaced. Returns the name each new
    column got.
    """
    text, encoding = _decode(source)
    csv_format = read_parts_csv(source).attrs["csv_format"]
    declared = re.match(r"sep=(.)\r?\n", text)
    if declared:
        text = text[declared.end():]
    table = pd.read_csv(
        io.StringIO(text), sep=csv_format["sep"], dtype=str, keep_default_na=False,
        index_col=False,
    )
    # pandas renames a repeated or blank header; the user's own goes back.
    header = next(csv.reader(io.StringIO(text), delimiter=csv_format["sep"]))
    own = header[: table.shape[1]] if len(header) >= table.shape[1] else list(table.columns)
    given, taken = {}, [*own, *table.columns]
    for name, values in columns.items():
        given[name] = unused_name(name, taken)
        taken.append(given[name])
        table[given[name]] = list(values)
    table.columns = [*own, *given.values()]
    write_parts_csv(table, output, csv_format)
    return given


def without_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Text cells that a spreadsheet would run get an apostrophe in front. For
    files P2Predict makes out of names and part numbers someone else typed."""
    def quiet(value):
        if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
            return "'" + value
        return value

    return df.apply(lambda c: c.map(quiet) if not pd.api.types.is_numeric_dtype(c) else c)


def write_parts_csv(df: pd.DataFrame, file, csv_format: dict) -> None:
    """Save to ``file`` in the format :func:`read_parts_csv` found it in, so it
    still opens in the user's Excel. The old file stays until the new one is
    complete: a failed write must not leave the user with neither."""
    path = Path(file)
    handle, partial = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(handle)
    try:
        # Always plain text; pandas would otherwise infer from the name.
        kwargs = {"index": False, "compression": "gzip" if path.suffix == ".gz" else None}
        try:
            df.to_csv(partial, **kwargs, **csv_format)
        except UnicodeEncodeError:
            df.to_csv(partial, **kwargs, **{**csv_format, "encoding": "utf-8-sig"})
        if path.exists():
            os.chmod(partial, path.stat().st_mode)
        os.replace(partial, path)
    except BaseException:
        os.unlink(partial)
        raise


def check_csv_sanity(file):
    """Load and sanity-check a CSV for the CLI. Returns the loaded DataFrame.

    Aborts the process on empty files, malformed CSV, or missing files, so it
    must never run inside the MCP server: use :func:`read_parts_csv` there.
    Missing values are *reported* (to stderr) but not dropped here: dropping
    rows over all columns at load time silently discarded data — including NAs
    in columns that aren't even selected as training features. Row dropping /
    imputation is decided downstream (in the train CLI), once the target
    and feature columns are known, so only the relevant NAs matter.
    """
    try:
        df = read_parts_csv(file)
    except FileNotFoundError:
        console.print(f"Aborted: File '{file}' not found", style="red")
        raise SystemExit(1)
    except CsvReadError as e:
        console.print(f"Aborted: {e}", style="red")
        raise SystemExit(1)

    na_counts = df.isna().sum()
    columns_with_na = na_counts[na_counts > 0]
    if not columns_with_na.empty:
        details = ", ".join(f"{col} ({n})" for col, n in columns_with_na.items())
        console.print(
            f"Warning: CSV contains missing values in: {details}. "
            "Rows are not dropped at load time — NAs in the target column are "
            "dropped at training, and NAs in feature columns are handled by "
            "the model (XGBoost natively; imputed for random_forest/ridge).",
            style="yellow",
        )

    return df
