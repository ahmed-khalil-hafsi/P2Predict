import pandas as pd
import pytest

from p2predict.input_checks import CsvReadError, check_csv_sanity, read_parts_csv, write_parts_csv


def test_check_csv_sanity_loads_clean_csv(csv_path_clean):
    df = check_csv_sanity(csv_path_clean)
    assert not df.empty
    assert "Price" in df.columns


def test_check_csv_sanity_aborts_on_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        check_csv_sanity(str(tmp_path / "does_not_exist.csv"))


def test_check_csv_sanity_aborts_on_empty_file(csv_path_empty):
    with pytest.raises(SystemExit):
        check_csv_sanity(csv_path_empty)


def test_check_csv_sanity_keeps_na_rows(csv_path_with_nas):
    # NAs are no longer dropped at load time — that decision moved downstream
    # (target-NA drop + per-family feature handling) so we don't silently
    # discard rows whose only NA is in an unselected column.
    df = check_csv_sanity(csv_path_with_nas)
    # The fixture has 4 rows, 2 with NA values. All 4 must survive load.
    assert len(df) == 4
    assert df.isna().sum().sum() > 0


def test_check_csv_sanity_na_warning_goes_to_stderr_not_stdout(
    csv_path_with_nas, capsys
):
    # Under `--json` the train CLI's stdout must stay pure JSON. The NA
    # warning is routed to stderr so it can't precede/corrupt the document.
    check_csv_sanity(csv_path_with_nas)
    captured = capsys.readouterr()
    assert "missing values" in captured.err
    assert captured.out == ""


# --- read_parts_csv ---------------------------------------------------------


def _write(tmp_path, text, encoding="utf-8"):
    p = tmp_path / "parts.csv"
    p.write_bytes(text.encode(encoding))
    return str(p)


def test_na_and_none_stay_values_in_text_columns(tmp_path):
    df = read_parts_csv(_write(
        tmp_path, "Region,Finish,Price\nNA,None,1\nEU,Zinc,2\n,N/A,3\n"
    ))
    assert df["Region"].tolist()[:2] == ["NA", "EU"]
    assert df["Finish"].tolist()[:2] == ["None", "Zinc"]
    # A blank and N/A are still gaps.
    assert df["Region"].isna().tolist() == [False, False, True]
    assert df["Finish"].isna().tolist() == [False, False, True]


def test_na_is_still_missing_in_number_and_flag_columns(tmp_path):
    df = read_parts_csv(_write(
        tmp_path, "Weight,Coated,Price\n1.5,True,1\nNA,NA,2\n3,False,3\n"
    ))
    assert pd.api.types.is_numeric_dtype(df["Weight"])
    assert df["Weight"].isna().tolist() == [False, True, False]
    assert df["Coated"].isna().tolist() == [False, True, False]


def test_european_csv_reads_like_the_english_one(tmp_path):
    df = read_parts_csv(_write(tmp_path, "Weight;Region;Price\n1,5;EU;2,25\n3,0;CN;4,5\n"))
    assert df["Weight"].tolist() == [1.5, 3.0]
    assert df["Price"].tolist() == [2.25, 4.5]


def test_semicolon_file_with_decimal_points(tmp_path):
    df = read_parts_csv(_write(tmp_path, "Weight;Price\n1.5;2.25\n3.0;4.5\n"))
    assert df["Weight"].tolist() == [1.5, 3.0]


def test_comma_file_with_a_semicolon_in_a_name(tmp_path):
    df = read_parts_csv(_write(tmp_path, "Weight,Region;Site,Price\n1,EU,2\n"))
    assert list(df.columns) == ["Weight", "Region;Site", "Price"]


def test_windows_encoded_file(tmp_path):
    df = read_parts_csv(_write(tmp_path, "Supplier,Price\nMüller,1\n", "cp1252"))
    assert df["Supplier"].tolist() == ["Müller"]


def test_unusable_files_raise_instead_of_exiting(csv_path_empty, tmp_path):
    with pytest.raises(CsvReadError):
        read_parts_csv(csv_path_empty)
    with pytest.raises(CsvReadError):
        read_parts_csv(_write(tmp_path, "Weight,Price\n"))
    with pytest.raises(FileNotFoundError):
        read_parts_csv(str(tmp_path / "nope.csv"))


# --- number formats, separators, encodings ---------------------------------


def _write(tmp_path, text, encoding="utf-8", name="f.csv"):
    f = tmp_path / name
    f.write_bytes(text.encode(encoding))
    return f


@pytest.mark.parametrize("text, column, expected", [
    ("Weight;Region\n1.234,56;EU\n12,50;EU\n", "Weight", [1234.56, 12.5]),
    ("Price;W\n1.250;12,5\n980;3,5\n", "Price", [1250, 980]),
    ("Price;W\n1.250;0.5\n980;3.5\n", "Price", [1.25, 980]),
])
def test_the_files_own_cells_decide_what_a_dot_means(tmp_path, text, column, expected):
    assert read_parts_csv(_write(tmp_path, text))[column].tolist() == expected


@pytest.mark.parametrize("text", [
    "Price;Region\n1.250;EU\n980;EU\n",
    "Price;W\n1,5;0.5\n2,5;3.5\n1.250;1\n",
])
def test_an_ambiguous_number_is_refused_or_settled_never_guessed(tmp_path, text):
    if "Region" in text:
        with pytest.raises(CsvReadError, match="1.250"):
            read_parts_csv(_write(tmp_path, text))
    else:
        assert read_parts_csv(_write(tmp_path, text))["Price"].tolist() == [1.5, 2.5, 1250]


def test_separators_inside_quotes_do_not_count(tmp_path):
    f = _write(tmp_path, '"Size (L; W; H; mm)",Weight,Price\nx,1,2\n')
    assert list(read_parts_csv(f)) == ["Size (L; W; H; mm)", "Weight", "Price"]
    f = _write(tmp_path, '"Weight, kg";Price\n1;2\n')
    assert list(read_parts_csv(f)) == ["Weight, kg", "Price"]
    f = _write(tmp_path, "sep=;\nWeight;Price\n1;2\n")
    assert list(read_parts_csv(f)) == ["Weight", "Price"]


def test_excel_unicode_text_and_gzip_read_correctly(tmp_path):
    import gzip

    f = _write(tmp_path, "Région\tP\nMünchen\t1\n", "utf-16")
    assert read_parts_csv(f)["Région"].tolist() == ["München"]
    g = tmp_path / "f.csv.gz"
    g.write_bytes(gzip.compress("Région,P\nMünchen,1\n".encode()))
    assert read_parts_csv(g)["Région"].tolist() == ["München"]


def test_a_known_text_column_of_only_na_is_not_empty(tmp_path):
    f = _write(tmp_path, "W,Region\n1,NA\n2,NA\n")
    assert read_parts_csv(f, text_columns=["Region"])["Region"].tolist() == ["NA", "NA"]


def test_a_failed_write_leaves_the_file_alone(tmp_path, monkeypatch):
    f = _write(tmp_path, "W;P\n1;2\n")
    before = f.read_bytes()
    df = read_parts_csv(f)
    monkeypatch.setattr("os.replace", lambda *a: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        write_parts_csv(df, f, df.attrs["csv_format"])
    assert f.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["f.csv"]


def test_a_price_symbol_the_old_encoding_lacks_is_still_written(tmp_path):
    f = _write(tmp_path, "W;Ort\n1;München\n", "cp1252")
    df = read_parts_csv(f)
    df["Price ₹"] = 1.5
    write_parts_csv(df, f, df.attrs["csv_format"])
    assert f.read_text(encoding="utf-8-sig").splitlines()[1] == "1;München;1,5"


def test_simultaneous_saves_never_share_a_name(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    import joblib

    from p2predict.trained_model_io import save_new_model

    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda i: save_new_model({"i": i}, tmp_path, "m"), range(40)))
    assert [joblib.load(p)["i"] for p in paths] == list(range(40))


def test_older_models_keep_pricing_na_as_the_gap_they_learned():
    import numpy as np

    from p2predict.model_utils import coerce_features

    part = pd.DataFrame({"Region": ["NA", "EU"]})
    kind = {"Region": "Categorical"}
    old = coerce_features(part.copy(), kind, {"Region": ["EU", np.nan]})
    new = coerce_features(part.copy(), kind, {"Region": ["EU", "NA", np.nan]})
    assert pd.isna(old["Region"][0]) and new["Region"][0] == "NA"
