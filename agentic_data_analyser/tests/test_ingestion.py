import io

import pandas as pd
import pytest

from analyser.ingestion import IngestionError, load_file


def csv_bytes(text: str, encoding: str = "utf-8") -> bytes:
    return text.encode(encoding)


def test_basic_csv_types():
    res = load_file(csv_bytes("a,b,c\n1,x,2024-01-05\n2,y,2024-02-10\n"), "t.csv")
    df = res.df
    assert df.shape == (2, 3)
    assert pd.api.types.is_integer_dtype(df["a"])
    assert pd.api.types.is_datetime64_any_dtype(df["c"])
    assert df["b"].tolist() == ["x", "y"]


def test_currency_and_thousands_become_numeric():
    res = load_file(csv_bytes('price,qty\n"$1,200.50",3\n"$99",4\n'), "t.csv")
    assert res.df["price"].tolist() == [1200.50, 99.0]


def test_percent_becomes_fraction():
    res = load_file(csv_bytes("rate\n15%\n7.5%\n"), "t.csv")
    assert res.df["rate"].tolist() == pytest.approx([0.15, 0.075])


def test_accounting_negative():
    res = load_file(csv_bytes('amt\n"(1,000)"\n500\n'), "t.csv")
    assert res.df["amt"].tolist() == [-1000, 500]


def test_ids_stay_text():
    res = load_file(csv_bytes("id\nORD-001\nORD-002\n"), "t.csv")
    assert not pd.api.types.is_numeric_dtype(res.df["id"])
    assert not pd.api.types.is_datetime64_any_dtype(res.df["id"])


def test_duplicate_and_blank_headers():
    res = load_file(csv_bytes("a,a,,b\n1,2,3,4\n"), "t.csv")
    assert list(res.df.columns) == ["a", "a_2", "column_3", "b"]
    assert any("duplicate" in w for w in res.warnings)
    assert any("blank" in w for w in res.warnings)


def test_empty_rows_and_columns_dropped():
    res = load_file(csv_bytes("a,b,c\n1,,2\n,,\n3,,4\n"), "t.csv")
    assert list(res.df.columns) == ["a", "c"]
    assert len(res.df) == 2


def test_semicolon_delimiter():
    res = load_file(csv_bytes("a;b\n1;2\n3;4\n"), "t.csv")
    assert list(res.df.columns) == ["a", "b"]
    assert any("separator" in w for w in res.warnings)


def test_latin1_encoding():
    res = load_file(csv_bytes("city,n\nMünchen,1\nZürich,2\n", "latin-1"), "t.csv")
    assert res.df["city"].tolist() == ["München", "Zürich"]


def test_empty_file_rejected():
    with pytest.raises(IngestionError, match="empty"):
        load_file(b"", "t.csv")


def test_header_only_rejected():
    with pytest.raises(IngestionError, match="no data rows"):
        load_file(csv_bytes("a,b,c\n"), "t.csv")


def test_unsupported_extension():
    with pytest.raises(IngestionError, match="Unsupported"):
        load_file(b"hello", "t.txt")


def test_size_limit():
    with pytest.raises(IngestionError, match="limit"):
        load_file(csv_bytes("a\n" + "1\n" * 1000), "t.csv", max_bytes=100)


def test_bytes_need_filename():
    with pytest.raises(IngestionError):
        load_file(b"a\n1\n")


def test_xlsx_multi_sheet(sample_xlsx_bytes, sample_df):
    res = load_file(sample_xlsx_bytes, "sales.xlsx")
    assert res.sheet_names == ["Sales", "ReadMe"]
    assert res.sheet_name == "Sales"
    assert res.df.shape == sample_df.shape
    assert pd.api.types.is_datetime64_any_dtype(res.df["order_date"])
    assert pd.api.types.is_numeric_dtype(res.df["revenue"])
    other = load_file(sample_xlsx_bytes, "sales.xlsx", sheet_name="ReadMe")
    assert list(other.df.columns) == ["note"]


def test_xlsx_unknown_sheet(sample_xlsx_bytes):
    with pytest.raises(IngestionError, match="not found"):
        load_file(sample_xlsx_bytes, "sales.xlsx", sheet_name="Nope")


def test_xlsx_with_title_rows_above_header():
    buf = io.BytesIO()
    pd.DataFrame([[None, None], ["name", "score"], ["a", 1], ["b", 2]]).to_excel(
        buf, index=False, header=False
    )
    res = load_file(buf.getvalue(), "t.xlsx")
    assert list(res.df.columns) == ["name", "score"]
    assert res.df["score"].tolist() == [1, 2]


def test_corrupt_xlsx():
    with pytest.raises(IngestionError, match="Could not open"):
        load_file(b"not really excel", "t.xlsx")


def test_sample_data_has_planted_q3_dip(sample_df):
    q = sample_df.assign(q=sample_df["order_date"].dt.quarter)
    by_q = q.groupby("q")["revenue"].sum()
    assert by_q[3] < by_q[2]
    elec = q[q["product_category"] == "Electronics"]
    west = elec[elec["region"] == "West"].groupby("q")["revenue"].sum()
    assert west[3] < 0.5 * west[2]


# ---------------------------------------------------------------- Phase 4: scale features


def test_parquet_input(tmp_path, sample_df):
    path = tmp_path / "s.parquet"
    sample_df.to_parquet(path, index=False)
    res = load_file(path.read_bytes(), "s.parquet")
    assert res.df.shape == sample_df.shape
    assert pd.api.types.is_datetime64_any_dtype(res.df["order_date"])


def test_load_path_and_cache(tmp_path):
    from analyser.ingestion import load_path

    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,x\n2,y\n")
    first = load_path(path, cache_dir=tmp_path / "cache")
    assert first.cache_path and first.df["a"].tolist() == [1, 2]
    second = load_path(path, cache_dir=tmp_path / "cache")
    assert any("cache" in w for w in second.warnings)
    assert second.df.equals(first.df)


def test_load_path_missing_file(tmp_path):
    from analyser.ingestion import load_path

    with pytest.raises(IngestionError, match="not found"):
        load_path(tmp_path / "nope.csv")


def test_fast_csv_path_keeps_header_cleanup(monkeypatch):
    import analyser.ingestion as ing

    monkeypatch.setattr(ing, "FAST_CSV_BYTES", 1)
    res = load_file(csv_bytes('a,a,,price\n1,2,3,$4.50\n5,6,7,"$1,000.00"\n'), "t.csv")
    assert list(res.df.columns) == ["a", "a_2", "column_3", "price"]
    assert res.df["price"].tolist() == [4.5, 1000.0]


def test_fast_csv_falls_back_on_bad_file(monkeypatch):
    import analyser.ingestion as ing

    monkeypatch.setattr(ing, "FAST_CSV_BYTES", 1)
    res = load_file(csv_bytes('a,b\n"multi\nline",2\nz,3\n'), "t.csv")  # newline inside quotes: pyarrow rejects it
    assert res.df["a"].tolist() == ["multi\nline", "z"]


def test_type_detection_on_sample(monkeypatch):
    import analyser.ingestion as ing

    monkeypatch.setattr(ing, "COERCE_SAMPLE", 10)
    s = pd.Series([str(i) for i in range(100)], dtype=object)
    out, kind, _ = ing._coerce_column(s)
    assert kind.startswith("integer") and out.tolist() == list(range(100))
    text = pd.Series(["alpha"] * 100, dtype=object)
    assert ing._coerce_column(text)[1] is None


def test_optimize_dtypes():
    from analyser.ingestion import optimize_dtypes

    df = pd.DataFrame({"n": [1, 2, 3, 4] * 10, "cat": ["x", "y"] * 20, "ids": [f"id{i}" for i in range(40)],
                       "f": [0.5] * 40})
    out, notes = optimize_dtypes(df)
    assert str(out["n"].dtype) == "int8"
    assert str(out["cat"].dtype) == "category"
    assert out["ids"].dtype != "category"
    assert out["f"].dtype == "float64" and notes


def test_memory_guard():
    from analyser.ingestion import check_memory

    with pytest.raises(IngestionError, match="memory"):
        check_memory(1_000_000_000, ".csv", available=1_000_000_000)
    check_memory(1_000, ".csv", available=1_000_000_000)
