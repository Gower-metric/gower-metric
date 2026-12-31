# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction
from itertools import product
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.cpp import HAS_FLOAT16
from gower_metric.utils.matrix.distance import calculate_matrix

DAYS = [*pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"])]
MOMENTS = [day + pd.Timedelta(1, "ns") for day in DAYS]
SPANS = [pd.Timedelta(days=days) for days in (1, 2, 30)]
# 02:30 comes twice in Warsaw on the last Sunday of October
HOURS = [pd.Timestamp(f"2021-10-31 0{hour}:30", tz="UTC") for hour in (0, 4, 1)]
LOCAL = [hour.tz_convert(ZoneInfo("Europe/Warsaw")) for hour in HOURS]
FORMS: dict[str, list[Sequence[Any]]] = {
    "days": [
        DAYS,
        [day.date() for day in DAYS],
        [day.to_pydatetime() for day in DAYS],
        [np.datetime64(day.date()) for day in DAYS],
        [*pd.Index(DAYS).to_numpy("datetime64[ns]")],
    ],
    "nanoseconds": [MOMENTS, [*pd.Index(MOMENTS).to_numpy()]],
    "spans": [
        SPANS,
        [span.to_pytimedelta() for span in SPANS],
        [np.timedelta64(span.days, "D") for span in SPANS],
        [*pd.Index(SPANS).to_numpy("timedelta64[ns]")],
    ],
    "hours": [HOURS, LOCAL, [hour.to_pydatetime() for hour in LOCAL]],
    "numbers": [
        [Decimal(1), Decimal(2), Decimal("3.3")],
        [*map(Decimal, (1.0, 2.0, 3.3))],
        [Fraction(1), Fraction(2), Fraction(33, 10)],
        [1.0, 2.0, 3.3],
    ],
    "whole numbers": [
        [*map(Decimal, (2, 1, 2**60 + 1))],
        [2.0, 1.0, 2.0**60],
        [*np.array([2, 1, 2**60 + 1])],
    ],
    "tuples": [[("a", 1), ("b", 1), ("b", 2)]],
}


def _tables(labels: Sequence[Any]) -> list[Any]:
    """Give a table with typed columns, and its rows as lists."""
    numbers = [0.0, 2.0, 5.0, 10.0]
    column = pd.Series([*labels], dtype=object).infer_objects()
    rows = [[*row] for row in zip(labels, numbers, strict=True)]
    return [pd.DataFrame({0: column, 1: numbers}), rows]


@pytest.mark.parametrize("kind", ["categorical_nominal", "binary_symmetric"])
@pytest.mark.parametrize("name", FORMS)
def test_a_label_is_found_in_every_form(name: str, kind: str) -> None:
    """The distances are those of the same table with text labels."""
    config = Config(feature_types={0: kind, 1: "numeric"})
    order = [0, 2, 0, 2] if kind == "binary_symmetric" else [0, 1, 2, 1]
    text, _ = _tables(["abc"[i] for i in order])
    want = calculate_matrix(Gower(config).fit(text), text)
    tables = [_tables([form[i] for i in order]) for form in FORMS[name]]
    for (X, x), (Y, y) in product(tables, repeat=2):
        for fitted, asked in product((X, x), (Y, y)):
            gower = Gower(config).fit(fitted)
            np.testing.assert_array_equal(calculate_matrix(gower, fitted), want)
            # two rows of numbers may look like a table of codes
            few = calculate_matrix(gower, asked[:2], Y=fitted)
            np.testing.assert_array_equal(few, want[:2])
            for i, j in product(range(4), repeat=2):
                assert gower(y[i], x[j]) == want[i, j]


@pytest.mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]"])
@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_an_array_in_nanoseconds_reads_like_its_table(kind: str, feature: str) -> None:
    """NumPy makes whole numbers of such an array, pandas makes dates."""
    array = np.array([[5], [7], [5]], dtype=kind)
    table = pd.DataFrame(array)
    forms: list[Any] = [array, table, table.astype(object)]
    for fitted, asked in product(forms, repeat=2):
        gower = Gower(Config(feature_types={0: feature})).fit(fitted)
        distances = calculate_matrix(gower, asked, Y=fitted)
        np.testing.assert_array_equal(distances, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])


@pytest.mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]"])
def test_an_integer_nanosecond_is_not_the_code_of_the_second_label(kind: str) -> None:
    data = np.array([[1], [2]], dtype=kind)
    model = Gower(Config(feature_types={0: "categorical_nominal"})).fit(data)
    result = calculate_matrix(model, data, Y=np.array([[1]]))
    np.testing.assert_array_equal(result, [[0], [1]])
    assert model(data[0], [1]) == 0


@pytest.mark.parametrize("zero", [pd.Timedelta(0), pd.Timestamp(0)])
def test_the_start_of_time_is_not_the_number_zero(zero: Any) -> None:
    """NumPy makes a zero of both in an array in nanoseconds."""
    config = Config(feature_types={0: "binary_symmetric"})
    gower = Gower(config).fit(np.array([[0], [1]]))

    with pytest.raises(ValueError, match="at most 2 values"):
        gower.transform(pd.DataFrame({0: [zero]}, dtype=object))


@pytest.mark.parametrize("unread", [b"a", [1]])
def test_a_cell_does_not_depend_on_its_neighbours(unread: Any) -> None:
    """Bytes stay another label than text, and a list in one cell spares the rest."""
    config = Config(
        feature_types={0: "binary_symmetric"},
        binary_symmetric_value_order={0: ["a", DAYS[0]]},
        handle_unseen_binary_symmetric="missing",
    )
    labels = [["a"], [DAYS[0]]]
    X = pd.DataFrame({0: pd.Series([unread, DAYS[0].date(), "a"], dtype=object)})

    gower = Gower(config).fit(np.array(labels, dtype=object))
    codes = gower.transform(X)
    np.testing.assert_array_equal(codes, [[np.nan], [1], [0]])
    day = np.array([[DAYS[0]]], dtype="datetime64[ns]")
    np.testing.assert_array_equal(gower.transform(day), [[1]])


@pytest.mark.parametrize("kind", ["categorical_nominal", "binary_symmetric"])
def test_a_date_beyond_the_calendar_is_found_in_another_unit(kind: str) -> None:
    """Python has no year 12020, but NumPy and pandas do."""
    days = np.array(["12020-01-01", "2020-01-01"], dtype="datetime64[s]")
    X = pd.DataFrame({0: days})
    gower = Gower(Config(feature_types={0: kind})).fit(X)

    matrix = calculate_matrix(gower, X.astype("datetime64[ms]"), Y=X)
    np.testing.assert_array_equal(matrix, [[0, 1], [1, 0]])


def test_unseen_labels_of_many_kinds_are_named_in_one_warning() -> None:
    """Python cannot sort them, and pandas cannot hold them all as dates."""
    config = Config(
        feature_types={0: "categorical_nominal"},
        handle_unseen_categorical_nominal="warning",
    )
    gower = Gower(config).fit(pd.DataFrame({0: DAYS}))
    labels = [DAYS[0], pd.Timestamp("3000-01-01"), 10**30, True, "a"]

    with pytest.warns(UserWarning, match=r"Unseen values .*3000.*True, 'a'"):
        codes = gower.transform(pd.DataFrame({0: pd.Series(labels, dtype=object)}))
    np.testing.assert_array_equal(codes, [[0], *[[np.nan]] * 4])


def test_decimal_labels_leave_integer_labels_their_own_codes() -> None:
    labels = [Decimal(2) / 7, Decimal(4), Decimal(6), Decimal(9)]
    data = np.array([labels], object).T
    model = Gower(Config(feature_types={0: "categorical_nominal"})).fit(data)
    codes = np.asarray(model.transform(data))
    np.testing.assert_array_equal(codes[1:, 0], [4, 6, 9])
    expected = 1 - np.eye(len(data))
    np.testing.assert_array_equal(calculate_matrix(model, data, Y=codes), expected)
    assert model(codes[0].astype(float), data[0]) == 0
    for row in ([1], [2], [3]):
        with pytest.raises(ValueError, match=r"unknown categories|Unseen"):
            model(data[0], row)
    assert model(data[1], [4]) == 0


def test_text_beside_an_exact_fraction_is_a_label() -> None:
    labels = [Fraction(1, 3), "no"]
    config = Config(
        feature_types={0: "binary_symmetric"},
        binary_symmetric_value_order={0: labels},
    )
    model = Gower(config).fit(np.array([labels], object).T)
    assert model([labels[0]], ["no"]) == 1


def test_a_fraction_too_large_for_float_keeps_a_finite_code() -> None:
    data = np.array([[Fraction(10**400, 3)], [2]], dtype=object)
    model = Gower(Config(feature_types={0: "binary_symmetric"})).fit(data)
    codes = np.asarray(model.transform(data))
    assert np.isfinite(codes).all()
    assert codes[1, 0] == 2
    assert model(data[0], data[1]) == 1


def test_a_large_decimal_and_infinity_keep_separate_finite_codes() -> None:
    data = np.array([[Decimal("1e400")], [Decimal("Infinity")], [Decimal(1)]])
    model = Gower(Config(feature_types={0: "categorical_nominal"})).fit(data)
    codes = np.asarray(model.transform(data))
    assert np.isfinite(codes).all()
    assert len(set(codes[:, 0])) == 3


def test_distinct_decimal_codes_survive_a_narrower_table() -> None:
    data = np.array([[Decimal("0.1")], [Decimal("0.10000000000000000001")]])
    config = Config(feature_types={0: "categorical_nominal"}, data_type=np.float64)
    model = Gower(config).fit(data)
    codes = np.asarray(model.transform(data), np.float32)
    np.testing.assert_array_equal(calculate_matrix(model, codes), [[0, 1], [1, 0]])


def test_decimal_and_integer_ids_that_round_to_the_same_float() -> None:
    config = Config(feature_types={0: "categorical_nominal"})
    first = 1234567890123456789
    wide = Gower(Config(feature_types={0: "categorical_nominal"}, data_type=np.float64))
    keys = np.array([[Decimal(first)], [np.int64(first + 1)], [Decimal(1)]], object)
    assert np.asarray(wide.fit_transform(keys))[1, 0] != float(first)
    data = np.array([[Decimal(first + 1)], [first], [Decimal(3)]], object)
    model = Gower(config).fit(data)
    with pytest.raises(ValueError, match="unknown categories"):
        model.transform(np.array([[float(first)]], object))
    with pytest.raises(ValueError, match="unknown categories"):
        model.transform(np.array([[1.0]], object))
    data = np.array([[Decimal(2**53)], [2**53 + 1], [Decimal(1)]], object)
    codes = np.asarray(model.fit_transform(data))
    assert len(set(codes[:, 0])) == 3
    assert codes[2, 0] == 1


def test_a_recoded_float_is_not_a_valid_code_for_a_nearby_integer() -> None:
    data = np.array([[Decimal(1) / 3], [2.0**60 + 256], [3]], object)
    model = Gower(Config(feature_types={0: "categorical_nominal"})).fit(data)
    with pytest.raises(ValueError, match="unknown categories"):
        model.transform(np.array([[2**60 + 257]], object))


@pytest.mark.parametrize(
    "labels",
    [
        [np.timedelta64(1, "M"), np.timedelta64(2, "D")],
        [np.timedelta64(1, "us"), np.timedelta64(2, "ps")],
    ],
)
def test_binary_labels_in_different_time_units(labels: list[object]) -> None:
    data = pd.DataFrame({0: pd.Series(labels, dtype=object)})
    config = Config(
        feature_types={0: "binary_symmetric"},
        binary_symmetric_value_order={0: labels},
    )
    model = Gower(config).fit(data)
    codes = model.transform(data)
    np.testing.assert_array_equal(calculate_matrix(model, codes), [[0, 1], [1, 0]])


def test_nanoseconds_beside_an_integer_label() -> None:
    data = pd.DataFrame({"c": [1, pd.Timestamp(5), 1], "x": [0.0, 1.0, 2.0]})
    config = Config(
        feature_types={"c": "binary_symmetric", "x": "numeric"},
        binary_symmetric_value_order={"c": [1, pd.Timestamp(5)]},
    )
    model = Gower(config).fit(data)
    row = pd.DataFrame({"c": [5], "x": [1.0]})
    np.testing.assert_array_equal(model.transform(row), [[0, 1]])


def test_decimal_labels_skip_codes_reserved_for_numbers() -> None:
    data = np.array([[Decimal(2) / 7], [Decimal(0)], [Decimal(1)]], dtype=object)
    config = Config(feature_types={0: "categorical_nominal"}, data_type=np.float64)
    model = Gower(config)
    codes = np.asarray(model.fit_transform(data))
    np.testing.assert_array_equal(codes[1:, 0], [0, 1])
    assert codes[0, 0] not in (0, 1)
    assert model(codes[0], data[0]) == 0
    data = np.array([[Decimal(1) / 3], [Decimal(2)], [Decimal(10) / 3]], object)
    codes = np.asarray(model.fit_transform(data))
    assert len(set(codes[:, 0])) == 3
    assert codes[1, 0] == 2


@pytest.mark.parametrize(
    "kind",
    ["binary_symmetric", "binary_asymmetric", "categorical_nominal"],
)
@pytest.mark.parametrize("value", [Decimal(80331), Decimal(-80331)])
def test_a_finite_label_cannot_have_an_infinite_code(kind: str, value: Decimal) -> None:
    settings: dict[str, Any] = {}
    if kind == "binary_asymmetric":
        settings["binary_asymmetric_value_order"] = {0: [2, value]}
    config = Config(feature_types={0: kind}, data_type=np.float16, **settings)
    with np.errstate(over="raise"), pytest.raises(ValueError, match="wider data_type"):
        Gower(config).fit(np.array([[2], [value]], dtype=object))


@pytest.mark.parametrize("kind", ["binary_symmetric", "categorical_nominal"])
def test_an_integer_too_large_for_float_beside_a_decimal(kind: str) -> None:
    config = Config(feature_types={0: kind})
    data = np.array([[Decimal(2) / 7], [10**400]], object)
    for table in (data, data[::-1]):
        with pytest.raises(ValueError, match="float64") as exc:
            Gower(config).fit(table)
        assert "Use a wider" not in str(exc.value)


@pytest.mark.skipif(not HAS_FLOAT16, reason="the build lacks float16")
def test_overflow_is_checked_after_rounding_the_code() -> None:
    config = Config(feature_types={0: "categorical_nominal"}, data_type=np.float16)
    data = np.array([[Decimal(65519)], [np.inf], [-np.inf]], dtype=object)
    expected = [[65504], [np.inf], [-np.inf]]
    np.testing.assert_array_equal(Gower(config).fit_transform(data), expected)


def test_a_large_negative_decimal_overflows_float32() -> None:
    config = Config(feature_types={0: "categorical_nominal"}, data_type=np.float32)
    with pytest.raises(ValueError, match="wider data_type"):
        Gower(config).fit(np.array([[Decimal("-1e39")], [2]], dtype=object))


@pytest.mark.parametrize("other", ["123456790", "123456789.0000000000000001"])
def test_decimal_ids_that_floats_merge_still_fit(other: str) -> None:
    ids = np.array([[Decimal(123456789)], [Decimal(other)]])
    gower = Gower(Config(feature_types={0: "categorical_nominal"})).fit(ids)

    np.testing.assert_array_equal(calculate_matrix(gower, ids), [[0, 1], [1, 0]])
    assert gower(ids[0], [np.int64(123456789)]) == 0


@pytest.mark.parametrize("unseen", ["error", "missing"])
@pytest.mark.parametrize("levels", [["lo", "hi"], [b"lo", b"hi"]])
def test_an_ordinal_column_may_hold_bytes(levels: list[Any], unseen: Any) -> None:
    """Also beside a number too long to be printed, if that counts as missing."""
    config = Config(
        feature_types={0: "categorical_ordinal", 1: "numeric"},
        categorical_ordinal_values_order={0: levels},
        handle_unseen_categorical_ordinal=unseen,
    )
    X = np.array([[b"lo", 0], ["hi", 1], [10**5000, 2]], dtype=object)

    codes = np.asarray(Gower(config).fit_transform(X if unseen == "missing" else X[:2]))
    np.testing.assert_array_equal(codes[:, 0], [0, 1, np.nan][: len(codes)])


def test_an_unseen_label_in_another_byte_order_is_named() -> None:
    X = pd.DataFrame({0: np.array([1, 2, 3], dtype=">i8")})
    gower = Gower(Config(feature_types={0: "categorical_nominal"})).fit(X[:2])

    with pytest.raises(ValueError, match=r"unknown categories .*3"):
        gower.transform(X)


def test_binary_order_refuses_a_list_as_a_label() -> None:
    with pytest.raises(ValueError, match="hashable"):
        Config(
            feature_types={0: "binary_symmetric"},
            binary_symmetric_value_order={0: [[1], [2]]},
        )


@pytest.mark.parametrize(
    "kind",
    [
        "binary_symmetric",
        "binary_asymmetric",
        "categorical_nominal",
        "categorical_ordinal",
    ],
)
@pytest.mark.parametrize("value", [np.array("a"), 10**5000], ids=["array", "integer"])
def test_unseen_values_need_no_hash_or_decimal_representation(
    kind: str,
    value: Any,
) -> None:
    X = np.array([["a"], ["b"]], dtype=object)
    other = np.array([["a"], [value], ["b"]], dtype=object)
    options: dict[str, Any] = {}
    if kind == "binary_asymmetric":
        options["binary_asymmetric_value_order"] = {0: ["a", "b"]}
    if kind == "categorical_ordinal":
        options["categorical_ordinal_values_order"] = {0: ["a", "b"]}
    config = Config(feature_types={0: kind}, **options)
    with pytest.raises(ValueError, match="column 0"):
        Gower(config).fit(X).transform(other)
    setattr(config, f"handle_unseen_{kind}", "warning")
    with pytest.warns(UserWarning, match="Treating as missing"):
        codes = Gower(config).fit(X).transform(other)
    np.testing.assert_array_equal(codes, [[0], [np.nan], [1]])
    setattr(config, f"handle_unseen_{kind}", "missing")
    np.testing.assert_array_equal(Gower(config).fit(X).transform(other), codes)
