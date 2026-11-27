import pandas as pd
import pytest
from core.data_io import parse_table, validate_dataset, csv_bytes, iris_frame


@pytest.mark.parametrize("sep", [";", ",", "\t"])
def test_import_headers(sep):
    text = sep.join(["x", "Класс"]) + "\n" + sep.join(["1", "А"]) + "\n" + sep.join(["2", "Б"])
    df = parse_table(text.encode("utf-8-sig"))
    assert df.columns.tolist() == ["_id", "x", "Класс"]
    assert df.x.tolist() == [1, 2]


def test_no_header_cp1251():
    df = parse_table("1;первый\n2;второй".encode("cp1251"), header=False)
    assert df.columns[-1] == "Класс" and df.iloc[1, -1] == "второй"


@pytest.mark.parametrize("text", [b"", b"abc", b"x;y\n1;2;3", b"x;x\n1;2", b"\x00\x01"])
def test_bad_files(text):
    with pytest.raises(ValueError):
        parse_table(text)


def test_validation_missing_and_classes():
    df = parse_table(b"x;y\n1;0\n2;0\n3;1\n;1")
    with pytest.raises(ValueError, match="пропуски"):
        validate_dataset(df, "y", ["x"])
    validate_dataset(df, "y", ["x"], "median")
    df["y"] = 1
    with pytest.raises(ValueError, match="два класса"):
        validate_dataset(df, "y", ["x"], "median")


def test_reimport_own_csv_keeps_ids():
    original = iris_frame()
    restored = parse_table(csv_bytes(original))
    pd.testing.assert_frame_equal(original, restored)
