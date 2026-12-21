import pandas as pd
import pytest

from stage0b_global_matching import canonicalize, read_raw_table


def test_csv_keeps_leading_zeros_and_suffixes(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("cell,date,val\n0102,2020-05-01,1\n102A,2020-05-02,2\n102,2020-05-03,3\n", encoding="utf-8")
    df = read_raw_table(p)
    assert list(df["cell"]) == ["0102", "102A", "102"]
    assert all(isinstance(v, str) for v in df["val"])


def test_xlsx_read_as_string(tmp_path):
    pytest.importorskip("openpyxl")
    p = tmp_path / "a.xlsx"
    pd.DataFrame({"cell": ["0102", "102A"], "date": ["2020-01-01", "2020-01-02"]}).to_excel(p, index=False)
    df = read_raw_table(p)
    assert list(df["cell"]) == ["0102", "102A"]


def test_canonicalize_does_not_alter_identifier():
    raw = pd.DataFrame({"CELL_ID": ["0102", "102A"], "D": ["2020-01-01", "bad"]})
    out, n_bad = canonicalize(raw, {"cell": "CELL_ID", "date": "D"})
    assert n_bad == 1
    assert list(out["cell"]) == ["0102"]


def test_unmapped_column_is_an_error_not_a_guess():
    raw = pd.DataFrame({"A": ["1"], "D": ["2020-01-01"]})
    with pytest.raises(KeyError):
        canonicalize(raw, {"cell": "CELL", "date": "D"})


def test_unverified_schema_blocks_loading():
    from stage0b_global_matching import SchemaNotVerifiedError, load_yaml, require_verified, REPO
    schema = load_yaml(REPO / "config" / "data_schema.yaml")
    with pytest.raises(SchemaNotVerifiedError):
        require_verified(schema, "mnroad_obsi")
