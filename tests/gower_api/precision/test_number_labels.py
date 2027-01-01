# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Labels that are numbers, and numbers that are codes, in every kind of table."""

import io
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import HDBSCAN
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import NUMPY_NUMERIC_TYPES

LONG_LABELS = [
    *itertools.product([2**53 + 1, -(2**60) - 1], [np.float32, np.float64]),
    (20240103, np.float32),
    *((2049, t) for t in NUMPY_NUMERIC_TYPES if t is np.float16),
]
KINDS = ["categorical_nominal", "binary_symmetric", "binary_asymmetric"]
REFUSED = "unique values|unknown categories|Unseen|violates|not found"


def _fit(df: pd.DataFrame, kind: str, **options: Any) -> Gower:
    """Fit a model whose first column has the given type."""
    first, *rest = df
    types = {c: "categorical_nominal" if c == "town" else "numeric" for c in rest}
    if kind == "binary_asymmetric":
        options[f"{kind}_value_order"] = {first: list(dict.fromkeys(df[first]))}
    return Gower(Config(feature_types={first: kind, **types}, **options)).fit(df)


def _ways(gower: Any, X: pd.DataFrame, Y: pd.DataFrame) -> list[Callable[[], Any]]:
    """Give the X/Y matrix in every way a user can ask for it."""

    def by_pairs(rows: Callable[[pd.DataFrame], list[Any]]) -> Callable[[], Any]:
        return lambda: [[gower(a, b) for b in rows(Y)] for a in rows(X)]

    return [
        lambda: calculate_matrix(gower, X, Y=Y),
        lambda: calculate_matrix(gower, X.astype(object).to_numpy(), Y=Y),
        lambda: calculate_matrix(gower, pd.concat([X, Y]))[: len(X), len(X) :],
        lambda: calculate_matrix(gower, X.astype(object).to_numpy().tolist(), Y=Y),
        by_pairs(lambda df: [row for _, row in df.astype(object).iterrows()]),
        by_pairs(lambda df: [df.iloc[[i]] for i in range(len(df))]),
        by_pairs(lambda df: df.astype(object).to_numpy().tolist()),
    ]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("label", "data_type"), LONG_LABELS)
def test_a_long_integer_is_found_exactly(kind: str, label: int, data_type: Any) -> None:
    """A row or a table that also holds floats gives it back rounded."""
    df = pd.DataFrame({"id": [label, 3 * label, label], "x": [0.5, 1.5, 2.5]})
    gower = _fit(df, kind, data_type=data_type)
    expected = calculate_matrix(gower, df)
    alike = 1 if kind == "binary_asymmetric" else 0.5  # neither has the feature
    assert (expected[0, 1], expected[0, 2]) == (0.75, alike)

    rows = [row for _, row in df.iterrows()]
    ways = _ways(gower, df, df)
    ways += [lambda: calculate_matrix(gower, df.to_numpy())]
    ways += [lambda: [[gower(a, b) for b in rows] for a in rows]]
    for way in ways:
        np.testing.assert_array_equal(way(), expected)
    codes = np.asarray(gower.transform(df))
    row = calculate_matrix(gower, codes, Y=codes[0])
    np.testing.assert_array_equal(row, expected[:, :1])
    rounded = np.float32(label) if data_type is np.float64 else data_type(label)
    unseen = df[:1].assign(id=[int(rounded)])
    assert unseen.loc[0, "id"] != label
    ways = _ways(gower, unseen, df)
    if abs(label) < 2**53:  # a float64 holds both
        ways += [lambda: gower(unseen.to_numpy()[0], df.to_numpy()[0])]
    for way in ways:
        with pytest.raises(ValueError, match=REFUSED):
            way()


@pytest.mark.parametrize("kind", KINDS[:2])
def test_a_gap_does_not_round_the_integers_of_a_column(kind: str) -> None:
    label = 2**60 + 1
    for read in ("Int64", pd.CategoricalDtype([label, label + 1, 3])):
        for rest in ({}, {"x": [1, 5, 2]}):
            fitted, unseen = (
                pd.DataFrame({"id": pd.Series([v, None, 3], dtype=read), **rest})
                for v in (label, label + 1)
            )
            gower = _fit(fitted, kind)
            assert calculate_matrix(gower, fitted, Y=fitted.copy())[0, 0] == 0
            with pytest.raises(ValueError, match=REFUSED):
                gower.transform(unseen)
            with pytest.raises(ValueError, match=REFUSED):
                calculate_matrix(gower, unseen, Y=unseen)


@pytest.mark.parametrize("kind", KINDS)
def test_an_integer_is_found_after_a_fit_on_a_column_with_a_gap(kind: str) -> None:
    """The gap made the fitted column a float64 one, which holds 2**60 for 2**60 + 1."""
    df = pd.DataFrame({"id": [2**60 + 1, 3, None], "x": [1, 5, 2]})
    order = {"id": [3, 2.0**60]} if kind == "binary_asymmetric" else {}
    types = {"id": kind, "x": "numeric"}
    config = Config(feature_types=types, binary_asymmetric_value_order=order)
    gower = Gower(config).fit(df)
    expected = calculate_matrix(gower, df)[:2, :2]
    whole: Any = pd.DataFrame({"id": [2**60 + 1, 3], "x": [1, 5]})
    ways = _ways(gower, whole, whole)
    ways += [lambda: calculate_matrix(gower, whole)]
    for way in ways:
        np.testing.assert_array_equal(way(), expected)


@pytest.mark.parametrize("unseen", ["error", "missing"])
@pytest.mark.parametrize("beside", [{"town": list("aba")}, {"y": [1, 2, 3]}])
@pytest.mark.parametrize("kind", KINDS)
def test_a_fraction_is_found_in_a_float32_column(
    kind: str,
    beside: dict[str, list[Any]],
    unseen: str,
) -> None:
    """The model holds the label 0.1 as a float32 too."""
    df = pd.DataFrame({"dose": [0.1, 0.2, 0.1], **beside})
    gower = _fit(df, kind, **{f"handle_unseen_{kind}": unseen})
    expected = calculate_matrix(gower, df)
    narrow = df.astype({"dose": np.float32})

    for way in [*_ways(gower, narrow, df), *_ways(gower, narrow, narrow)]:
        np.testing.assert_array_equal(way(), expected)
    wide = _fit(df, kind, data_type=np.float64)
    np.testing.assert_array_equal(
        calculate_matrix(wide, narrow),
        calculate_matrix(wide, df),
    )
    alike = _fit(df.assign(dose=[0.1, 0.1 + 1e-12, 0.1]), kind, data_type=np.float64)
    with pytest.raises(ValueError, match=REFUSED):  # a float32 holds both as one
        calculate_matrix(alike, narrow[::2])


@pytest.mark.parametrize("kind", KINDS)
def test_a_whole_number_in_a_float32_column_is_not_guessed(kind: str) -> None:
    """A float32 holds 20240103 as 20240104, which is another day."""
    df = pd.DataFrame({"day": [20240105, 20240104], "town": ["a", "a"], "x": [1, 5]})
    gower = _fit(df, kind, data_type=np.float64)
    narrow = df.astype({"day": np.float32})
    assert np.asarray(gower.transform(narrow))[1, 0] == 20240104
    for way in _ways(gower, narrow[1:], df):
        assert np.asarray(way())[0, 1] == 0
    with pytest.raises(ValueError, match=REFUSED):
        _fit(df.assign(day=[20240103, 3]), kind).transform(narrow)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("dtype", "label"),
    [(np.float32, 0.1), (np.float16, float(np.float32(0.1)))],
)
def test_a_fraction_keeps_its_precision_in_arrays_and_rows(
    kind: str,
    dtype: Any,
    label: float,
) -> None:
    df = pd.DataFrame({"c": [label, 2 * label, label], "x": [0, 1, 2]})
    model = _fit(df, kind, data_type=np.float64)
    narrow = np.asarray(model.transform(df), dtype=dtype)
    raw = df.astype(object).iloc[1]
    frame = pd.DataFrame(narrow, columns=df.columns)
    expected = calculate_matrix(model, df)
    assert expected[0, 1] == 0.75
    rows: Any
    mixed = [[c, np.float32(x)] for c, x in narrow]
    views = [row.data for row in narrow]
    for rows in (narrow, list(narrow), views, mixed, frame, frame.astype({"x": float})):
        np.testing.assert_array_equal(calculate_matrix(model, rows, Y=df), expected)
        np.testing.assert_array_equal(model.transform(rows), model.transform(df))
    assert model([dtype(label), 0.0], df.iloc[1]) == 0.75
    assert model(views[0], df.iloc[1]) == 0.75
    first: Any
    for first in (narrow[0], frame.iloc[0], frame.iloc[[0]]):
        assert model(first, raw) == expected[0, 1]
        assert model(raw, first) == expected[1, 0]
        with pytest.raises(ValueError, match=REFUSED):
            model(narrow[0].astype(float), raw)


@pytest.mark.parametrize("kind", KINDS)
def test_a_narrow_fraction_beside_a_text_code(kind: str) -> None:
    df = pd.DataFrame({"c": [0.1, 0.2, 0.1], "town": list("aba"), "x": [0, 1, 2]})
    model = _fit(df, kind, data_type=np.float64)
    codes = pd.DataFrame(model.transform(df))
    expected = calculate_matrix(model, df)
    for table in (codes.astype("float32"), codes.astype({"c": "float32"})):
        saved = table.copy()
        np.testing.assert_array_equal(calculate_matrix(model, df, Y=table), expected)
        pd.testing.assert_frame_equal(table, saved)
    narrow = codes.to_numpy(dtype=np.float32)
    narrow.flags.writeable = False
    assert model(narrow[0], df.iloc[1]) == expected[0, 1]
    np.testing.assert_array_equal(calculate_matrix(model, narrow), expected)
    missing = df.copy()
    missing.iloc[1, 0] = np.nan
    with_gap = np.asarray(model.transform(missing), dtype=np.float32)
    sparse = pd.DataFrame(with_gap).astype({0: pd.SparseDtype("float32")})
    np.testing.assert_array_equal(
        calculate_matrix(model, sparse),
        calculate_matrix(model, missing),
    )
    np.testing.assert_array_equal(
        calculate_matrix(model, with_gap),
        calculate_matrix(model, missing),
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("label", "held"),
    [(5000000.4, 5000000.5), (3000000.3, 3000000.25), (1234567.1, 1234567.125)],
)
def test_a_fraction_that_float32_holds_is_not_guessed(
    label: float,
    held: float,
    kind: str,
) -> None:
    """A float32 holds the label as a short number, which is another one."""
    df = pd.DataFrame({"dose": [label, 12.5], "town": ["a", "a"], "x": [1, 5]})
    gower = _fit(df, kind)
    unseen = df.assign(dose=held)
    for way in _ways(gower, unseen, df):
        with pytest.raises(ValueError, match=REFUSED):
            way()


@pytest.mark.parametrize("unseen", ["error", "missing"])
@pytest.mark.parametrize("data_type", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
def test_encoded_data_are_not_encoded_again(data_type: Any, unseen: Any) -> None:
    """A number in a column of text can only be a code, in any dtype of numbers."""
    df = pd.DataFrame(
        {
            "size": [1.6, 2, 1.6, 2.5],
            "town": ["a", "b", None, "c"],
            "level": ["low", "high", "low", None],
            "x": [0.0, 1, 2, 4],
        },
    )
    config = Config(
        feature_types={
            "size": "categorical_nominal",
            "town": "categorical_nominal",
            "level": "categorical_ordinal",
            "x": "numeric",
        },
        categorical_ordinal_values_order={"level": ["low", "high"]},
        data_type=data_type,
        handle_unseen_categorical_nominal=unseen,
    )
    gower: Any = Gower(config).fit(df)
    expected = calculate_matrix(gower, df)
    codes = pd.DataFrame(gower.transform(df))
    text = codes.to_csv(index=False)

    for table in (
        codes,
        codes.astype("Float64"),
        codes.convert_dtypes(),
        codes.astype({"x": "Float64"}),
        pd.read_csv(io.StringIO(text)),
        pd.read_csv(io.StringIO(text), dtype_backend="numpy_nullable"),
    ):
        for X, Y in ((table, table), (table, df), (df, table)):
            np.testing.assert_array_equal(calculate_matrix(gower, X, Y=Y), expected)
            series = [[gower(X.iloc[i], Y.iloc[j]) for j in range(4)] for i in range(4)]
            np.testing.assert_array_equal(series, expected)
            assert gower(X.iloc[[0]], Y.iloc[[1]]) == expected[0, 1]
        np.testing.assert_array_equal(calculate_matrix(gower, table), expected)


@pytest.mark.parametrize("data_type", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
def test_the_code_of_a_long_label_is_known_after_a_file(data_type: Any) -> None:
    """A CSV file holds the float32 of 2**60 as 1.1529215e+18, which is less."""
    label = 12345 if data_type is np.float16 else 2**60
    df = pd.DataFrame({"id": [label, 3, label], "town": list("aba"), "x": [0, 1, 4]})
    gower = _fit(df, "categorical_nominal", data_type=data_type)
    text = pd.DataFrame(gower.transform(df)).to_csv(index=False)
    codes = pd.read_csv(io.StringIO(text))
    expected = calculate_matrix(gower, df)
    np.testing.assert_array_equal(calculate_matrix(gower, codes), expected)
    np.testing.assert_array_equal(calculate_matrix(gower, codes, Y=df), expected)


@pytest.mark.parametrize("data_type", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
def test_encoded_data_pass_through_scikit_learn(data_type: Any) -> None:
    """It hands them over as float64 rows, where 20240104 stands for 20240103."""
    first = 2049 if data_type is np.float16 else 20240103
    df = pd.DataFrame({"day": [first, first + 4] * 3, "x": [0.0, 7, 1, 8, 2, 6]})
    gower: Any = _fit(df, "categorical_nominal", data_type=data_type)
    expected = calculate_matrix(gower, df)
    y = df["day"].to_numpy()
    classifier: Any = KNeighborsClassifier
    knn = classifier(1, metric=gower, algorithm="brute")
    clusterer: Any = HDBSCAN
    clusters = clusterer(metric=gower, min_cluster_size=2, copy=True)
    codes = np.asarray(gower.transform(df))
    for X in (codes, codes.astype(np.float64), codes.astype(np.float64).tolist()):
        np.testing.assert_array_equal(calculate_matrix(gower, X), expected)
        np.testing.assert_array_equal(pairwise_distances(X, metric=gower), expected)
        np.testing.assert_array_equal(knn.fit(X, y).predict(X), y)
        found = clusters.fit(X).labels_
        assert len({*zip(found, y, strict=True)}) == len({*found}) == 2


def test_encoded_rows_pass_through_scikit_learn_beside_raw_ones() -> None:
    """A model of numbers takes a row of floats beside a row of integers for codes."""
    df = pd.DataFrame({"day": [20240103, 20240108, 20240112], "x": [0, 1, 4]})
    gower: Any = _fit(df, "categorical_nominal")
    raw = df[1:]
    expected = calculate_matrix(gower, raw, Y=df)
    codes = np.asarray(gower.transform(df)).astype(np.float64)
    pairs = pairwise_distances(raw, codes, metric=gower)
    np.testing.assert_array_equal(pairs, expected)
    pairs = pairwise_distances(codes, raw, metric=gower)
    np.testing.assert_array_equal(pairs.T, expected)
    unseen = raw.assign(day=20240104)
    for left, right in ((unseen, codes), (unseen.assign(x=0.5), df)):
        with pytest.raises(ValueError, match=REFUSED):
            pairwise_distances(left, right, metric=gower)


@pytest.mark.parametrize("texts", [["1", "2", "1"], ["1.0", "2.0", "1.0"]])
def test_a_number_beside_labels_spelling_numbers_is_no_proof(texts: list[str]) -> None:
    """The table holds the answer 1, not the code of the second label."""
    df = pd.DataFrame({"size": [1.6, 2.5, 1.6], "town": texts, "x": [0.0, 1, 4]})
    gower = _fit(df, "categorical_nominal")
    with pytest.raises(ValueError, match=REFUSED):
        calculate_matrix(gower, df.assign(town=1).to_numpy())


@pytest.mark.parametrize(
    ("labels", "unseen"),
    [([2**60, 3], 2**60 + 1), ([2.0**60, 3.0], 5)],
)
def test_an_integer_finds_only_the_float_label_it_is_rounded_to(
    labels: list[Any],
    unseen: int,
) -> None:
    gower = Gower(
        Config(feature_types={0: "categorical_nominal"}, data_type=np.float64),
    )
    gower.fit(np.array([labels], dtype=object).T)
    with pytest.raises(ValueError, match=REFUSED):
        gower.transform(np.array([[unseen]], dtype=object))


def test_a_raw_table_of_nullable_floats_is_encoded() -> None:
    """The answer 1.0 is not the code of "no"."""
    df = pd.DataFrame({"c": [1.0, "no", 1.0], "x": [0.5, 1.5, 4.5]})
    kinds = {"c": "binary_symmetric", "x": "numeric"}
    order = {"c": (1.0, "no")}
    gower = Gower(Config(feature_types=kinds, binary_symmetric_value_order=order)).fit(
        df,
    )
    raw = df[df.c == 1].astype("Float64")
    expected = calculate_matrix(gower, df)[[0, 2]]
    np.testing.assert_array_equal(calculate_matrix(gower, raw, Y=df), expected)


@pytest.mark.parametrize("kind", ["category", pd.SparseDtype("float32", 0)], ids=str)
def test_codes_may_stand_in_category_or_sparse_columns(kind: Any) -> None:
    df = pd.DataFrame({"c": ["1", "2", "3"], "x": [0.5, 1.5, 4.5]})
    gower: Any = _fit(df, "categorical_nominal")
    codes = gower.transform(df).astype(kind)
    expected = calculate_matrix(gower, df)
    np.testing.assert_array_equal(calculate_matrix(gower, codes), expected)
    np.testing.assert_array_equal(calculate_matrix(gower, codes, Y=df), expected)


@pytest.mark.parametrize("kind", ["float32", pd.SparseDtype("float32", 0)])
@pytest.mark.parametrize("labels", [[20240103, 20240108, 20240112], ["1", "2", "3"]])
def test_codes_may_stand_beside_columns_of_integers(labels: Any, kind: Any) -> None:
    """The column "c" still has the type that transform gives it."""
    df = pd.DataFrame({"c": labels, "town": [0, 1, 1], "x": [0, 1, 4]})
    gower: Any = _fit(df, "categorical_nominal")
    whole = "Int64" if gower.only_numbers else int
    codes = gower.transform(df).astype({"c": kind, "town": int, "x": whole})
    expected = calculate_matrix(gower, df)
    np.testing.assert_array_equal(calculate_matrix(gower, codes), expected)
    np.testing.assert_array_equal(calculate_matrix(gower, codes, Y=df), expected)


@pytest.mark.parametrize("town", [["a", "b"], ["1", "2"]])
def test_an_integer_id_keeps_all_digits_beside_a_town_code(town: list[str]) -> None:
    df = pd.DataFrame({"id": [2**53, 3], "town": town, "x": [0, 1]})
    model = _fit(df, "categorical_nominal", data_type=np.float64)
    row = pd.DataFrame({"id": [2**53 + 1], "town": [0], "x": [0]})
    mixed = row.astype({"x": float})
    for data in (row, mixed, mixed.astype({"id": "Int64"}), row.astype("uint64")):
        with pytest.raises(ValueError, match="column 0"):
            calculate_matrix(model, df, Y=data)
    with pytest.raises(ValueError, match="column 0"):
        calculate_matrix(model, df, Y=row.to_numpy())
    with pytest.raises(ValueError, match="column 0"):
        model(row.iloc[0], df.iloc[0])
    with pytest.raises(ValueError, match="column 0"):
        model([2**53 + 1, 0, 0.0], df.iloc[0])


def test_fitting_a_list_of_float_rows_keeps_their_label_type() -> None:
    data = np.array([[2**60, 0], [3, 1]], dtype=np.float32)
    config = Config(feature_types={0: "categorical_nominal", 1: "numeric"})
    probe = np.array([[2**60 + 1, 0]], dtype=object)
    model = Gower(config)
    expected = model.fit(data).transform(probe)
    np.testing.assert_array_equal(expected, [[float(2**60), 0]])
    view: Any = data.data
    np.testing.assert_array_equal(calculate_matrix(model, view), [[0, 1], [1, 0]])
    rows: Any
    for rows in (list(data), list(np.ma.asarray(data)), [pd.Series(r) for r in data]):
        np.testing.assert_array_equal(model.fit(rows).transform(probe), expected)


@pytest.mark.parametrize("mode", ["podani", "kaufman"])
@pytest.mark.parametrize("unknown", [1.000000001, 1e-50, 0.1, 0.125])
def test_rounding_cannot_make_an_unknown_ordinal_code_valid(
    mode: str,
    unknown: float,
) -> None:
    levels = ["low", "high"]
    df = pd.DataFrame({"c": levels, "x": [0, 1]})
    model = _fit(
        df,
        "categorical_ordinal",
        categorical_ordinal_values_order={"c": levels},
        categorical_ordinal_calculation_type=mode,
        data_type=np.float32,
    )
    rows = np.array([[unknown, 1.0], [0.0, 0.0]])
    message = r"integer code from 0 to 1\b"
    with pytest.raises(ValueError, match=message):
        calculate_matrix(model, df, Y=rows)
    with pytest.raises(ValueError, match=message):
        model(rows[0], rows[1])


@pytest.mark.parametrize("policy", ["missing", "warning"])
def test_one_bad_ordinal_code_leaves_valid_codes_alone(policy: Any) -> None:
    config = Config(
        feature_types={0: "categorical_ordinal", 1: "numeric"},
        categorical_ordinal_values_order={0: ["low", "high"]},
        handle_unseen_categorical_ordinal=policy,
        data_type=np.float32,
    )
    model = Gower(config).fit(np.array([["low", 0], ["high", 1], ["low", 2]], object))
    rows = np.array([[1e-50, 0.0], [1.0, 1.0], [0.0, 2.0]])
    rows.flags.writeable = False
    if policy == "warning":
        with pytest.warns(UserWarning, match=r"ordinal.*integer code from 0 to 1\b"):
            result = calculate_matrix(model, rows)
    else:
        result = calculate_matrix(model, rows)
    np.testing.assert_array_equal(result[1], [0.5, 0.0, 0.75])


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_fit_does_not_cast_ordinal_text_to_the_input_dtype(dtype: Any) -> None:
    config = Config(
        feature_types={0: "categorical_ordinal", 1: "numeric"},
        categorical_ordinal_values_order={0: ["1", "2"]},
    )
    with pytest.raises(ValueError, match="unknown categories"):
        Gower(config).fit(np.array([[1, 0], [2, 1]], dtype=dtype))


def test_a_sparse_fill_value_keeps_its_own_precision() -> None:
    df = pd.DataFrame({"id": [20240103, 3, 20240103], "x": [0.0, 1.0, 2.0]})
    model = _fit(df, "categorical_nominal", data_type=np.float64)
    sparse = df.astype({"id": pd.SparseDtype("float32", fill_value=20240103)})
    np.testing.assert_array_equal(model.transform(sparse), model.transform(df))


def test_an_unknown_number_is_no_code_in_a_raw_table() -> None:
    """The code of 20240103 is 20240104, so the table and its town 1 are raw."""
    df = pd.DataFrame({"day": [20240103, 20240112], "town": ["a", "b"], "x": [0, 1]})
    gower = _fit(df, "categorical_nominal")
    raw = df.assign(town=[1, 0])
    ways = _ways(gower, raw, raw)
    ways += [lambda: calculate_matrix(gower, raw)]
    ways += [lambda: gower(raw.iloc[0], raw.iloc[1])]
    ways += [lambda: gower(raw.iloc[0], df.iloc[1])]
    for way in ways:
        with pytest.raises(ValueError, match=REFUSED):
            way()


@pytest.mark.parametrize("kind", KINDS)
def test_codes_may_be_integers_if_no_label_spells_one(kind: str) -> None:
    """A JSON file gives them back so, and no label is "0" or "1"."""
    df = pd.DataFrame({"year": ["2020", "2021", "2020"], "x": [0, 1, 4]})
    gower: Any = _fit(df, kind)
    expected = calculate_matrix(gower, df)
    codes = pd.DataFrame(gower.transform(df)).astype(int)
    for table in (codes, codes.to_numpy(), codes.astype("Int64")):
        np.testing.assert_array_equal(calculate_matrix(gower, table), expected)
    pairs = pairwise_distances(codes, metric=gower)
    np.testing.assert_array_equal(pairs, expected)


@pytest.mark.parametrize("kind", [*KINDS, "categorical_ordinal"])
@pytest.mark.parametrize("unseen", ["error", "missing"])
def test_float64_codes_beside_a_raw_row_of_numeric_text(
    kind: str,
    unseen: str,
) -> None:
    df = pd.DataFrame({"c": ["1", "2", "1"], "x": [0, 1, 2]})
    options: dict[str, Any] = {f"handle_unseen_{kind}": unseen}
    if kind == "categorical_ordinal":
        options["categorical_ordinal_values_order"] = {"c": ["1", "2"]}
    gower = _fit(df, kind, data_type=np.float64, **options)
    codes = np.asarray(gower.transform(df))
    expected = gower(df.iloc[0], df.iloc[1])
    assert calculate_matrix(gower, df, Y=codes)[0, 1] == expected
    assert gower(df.iloc[0], codes[1]) == gower(codes[1], df.iloc[0]) == expected
    assert gower([np.nan, 0], codes[1]) == gower(codes[1], [np.nan, 0]) == 0.5


def test_a_row_of_text_codes_widened_to_float64() -> None:
    df = pd.DataFrame({"c": ["1", "2", "1"], "x": [0, 1, 2]})
    gower = _fit(df, "categorical_nominal", data_type=np.float32)
    codes: Any = gower.transform(df)
    row: Any = codes.astype(np.float64).iloc[1]
    assert gower(df.iloc[0], row) == calculate_matrix(gower, df, Y=row)[0, 0] == 0.75


def test_a_gap_does_not_make_an_integer_a_code() -> None:
    df = pd.DataFrame({"c": ["1", "2", "1"], "x": [0, 1, 2]})
    gower = _fit(df, "categorical_nominal", data_type=np.float64)
    for dtype in ("Int64", "category"):
        row: Any = pd.Series([1, None], dtype=object).astype(dtype)
        with pytest.raises(ValueError, match=REFUSED):
            gower(row, df.iloc[0])
        with pytest.raises(ValueError, match=REFUSED):
            calculate_matrix(gower, df, Y=row)
        codes = np.asarray(gower.transform(df))
        with pytest.raises(ValueError, match=REFUSED):
            gower(codes[0], row)
        with pytest.raises(ValueError, match=REFUSED):
            calculate_matrix(gower, codes, Y=row)


@pytest.mark.parametrize(
    ("known", "town", "dtype"),
    [(20240103, None, np.float32), (2**53, 0, np.float64)],
)
def test_a_gap_does_not_round_an_integer_id_beside_codes(
    known: int,
    town: int | None,
    dtype: Any,
) -> None:
    df = pd.DataFrame({"day": [known, 7], "town": ["1", "2"], "x": [0, 1]})
    gower = _fit(df, "categorical_nominal", data_type=dtype)
    codes = np.asarray(gower.transform(df))
    row: Any = pd.Series([known + 1, town, None], dtype=object).astype("Int64")
    with pytest.raises(ValueError, match=REFUSED):
        gower(codes[0], row)
    with pytest.raises(ValueError, match=REFUSED):
        calculate_matrix(gower, codes, Y=row)


def test_a_code_beside_a_missing_text_label() -> None:
    rows: Any = [["1", 1, 0], ["2", "no", 1], [np.nan, 1, 2]]
    cfg = Config(
        feature_types={0: "categorical_nominal", 1: "binary_symmetric", 2: "numeric"},
        binary_symmetric_value_order={1: [1, "no"]},
        data_type=np.float64,
    )
    gower = Gower(cfg).fit(rows)
    codes = np.asarray(gower.transform(rows))
    assert gower(rows[1], codes[2]) == gower(rows[1], np.array(rows[2])) == 0.75


@pytest.mark.parametrize("kind", ["categorical_nominal", "categorical_ordinal"])
def test_integers_are_not_the_codes_of_labels_that_spell_them(kind: str) -> None:
    """The label "1" has the code 0, so the answer 1 would count as "2"."""
    df = pd.DataFrame({"level": ["1", "2", "3", "1"], "x": [0.0, 1, 2, 3]})
    order = {"level": ["1", "2", "3"]}
    options = {f"{kind}_values_order": order} if kind.endswith("ordinal") else {}
    gower: Any = _fit(df, kind, **options)
    raw = pd.DataFrame({"level": [1, 2, 1], "x": [0.0, 1, 2]})
    rows = [row for _, row in raw.iterrows()]
    ways = _ways(gower, raw, raw)
    ways += [lambda: calculate_matrix(gower, raw.astype(int).to_numpy())]
    ways += [lambda: [[gower(a, b) for b in rows] for a in rows]]
    for way in ways:
        with pytest.raises(ValueError, match=REFUSED):
            way()
    own = np.asarray(gower.transform(df))
    codes = own.astype(np.float64)
    expected = calculate_matrix(gower, df)
    np.testing.assert_array_equal(calculate_matrix(gower, codes), expected)
    np.testing.assert_array_equal(pairwise_distances(codes, metric=gower), expected)
    assert gower(own[0], df.iloc[1]) == gower(df.iloc[1], own[0]) == expected[0, 1]


@pytest.mark.parametrize("label", [1, -1])
def test_an_integer_label_beside_a_text_is_found_in_a_table_of_integers(
    label: int,
) -> None:
    """Keep the numeric label separate from the code assigned to "no"."""
    df = pd.DataFrame({"c": [label, "no", label], "x": [0.0, 1, 4]})
    gower = _fit(df, "binary_asymmetric")
    expected = calculate_matrix(gower, df)[::2, ::2]
    raw = df[::2].astype({"c": int})
    rows: Any = [row for _, row in raw.iterrows()]
    ways = _ways(gower, raw, raw)
    ways += [lambda: calculate_matrix(gower, rows)]
    ways += [lambda: np.hstack([calculate_matrix(gower, raw, Y=row) for row in rows])]
    for way in ways:
        np.testing.assert_array_equal(way(), expected)
    own = np.asarray(gower.transform(df[::2]))
    codes: Any = pd.DataFrame(own).astype(float)
    row = calculate_matrix(gower, codes, Y=codes.iloc[0])
    np.testing.assert_array_equal(row, expected[:, :1])
    assert gower(codes.iloc[1], own[0]) == expected[1, 0]
    assert gower(own[0], codes.iloc[1]) == expected[1, 0]


@pytest.mark.parametrize("data_type", [np.float32, np.float64])
def test_a_number_that_may_be_a_label_is_one_beside_a_raw_row(data_type: Any) -> None:
    """The label 1 means absence even when the row holds only floats."""
    df = pd.DataFrame({"c": [1, "no", 1], "x": [0.0, 1, 4]})
    gower = _fit(df, "binary_asymmetric", data_type=data_type)
    row = np.array([1, 1.0])
    assert gower(row, df.iloc[0]) == gower(df.iloc[0], row) == 0.25
    codes = np.asarray(gower.transform(df))
    np.testing.assert_array_equal(codes[:, 0], [1, 0, 1])
    expected = [0.0, 0.625, 1.0]
    result = calculate_matrix(gower, df, Y=codes[:1])
    np.testing.assert_array_equal(result[:, 0], expected)
    for i, code in enumerate(codes):
        assert gower(df.iloc[i], code) == gower(code, df.iloc[i]) == 0


@pytest.mark.parametrize("dtype", ["Int64", "category"])
def test_an_integer_cannot_take_a_text_code_in_a_mixed_column(dtype: str) -> None:
    df = pd.DataFrame({"c": ["no", 1, "no"], "x": [0.0, 1, 2]})
    model = _fit(df, "binary_asymmetric")
    raw = pd.DataFrame({"c": [0], "x": [0.0]}).astype({"c": dtype})
    with pytest.raises(ValueError, match=REFUSED):
        calculate_matrix(model, df, Y=raw)
    with pytest.raises(ValueError, match=REFUSED):
        model([np.False_, 0.0], df.iloc[1])


def test_a_town_code_does_not_turn_an_integer_id_into_a_float_code() -> None:
    df = pd.DataFrame({"c": [20240103, 20240112], "town": ["a", "b"], "x": [0, 1]})
    model = _fit(df, "categorical_nominal", data_type=np.float32)
    codes = np.asarray(model.transform(df))
    for dtype in ("int64", "Int64", "category"):
        raw = pd.DataFrame(codes.astype(int), columns=df.columns).astype({"c": dtype})
        with pytest.raises(ValueError, match="column 0"):
            calculate_matrix(model, codes, Y=raw)
    with pytest.raises(ValueError, match="column 0"):
        model(codes[0], [20240104, 0, 0.0])


@pytest.mark.parametrize("dtype", ["bool", "boolean", "category"])
@pytest.mark.parametrize("labels", [["a", "b"], ["0", "1"]])
def test_a_boolean_is_not_a_text_code(dtype: str, labels: list[str]) -> None:
    df = pd.DataFrame({"c": labels, "x": [0.0, 1]})
    model = _fit(df, "binary_symmetric")
    raw = df.assign(c=pd.Series([True, False], dtype=dtype))
    with pytest.raises(ValueError, match=REFUSED):
        calculate_matrix(model, df, Y=raw)


def test_codes_beside_a_boolean_or_nullable_column() -> None:
    df = pd.DataFrame(
        {"c": [1, "no", 1], "x": [0.0, 1, 4], "town": [True, False, True]},
    )
    model: Any = _fit(df, "binary_asymmetric")
    encoded = pd.DataFrame(model.transform(df)).assign(town=df.town)
    expected = calculate_matrix(model, df)
    np.testing.assert_array_equal(calculate_matrix(model, df, Y=encoded), expected)
    assert model(encoded.iloc[[1]], df.iloc[1]) == 0

    df = df.assign(c=[20240103, 20240112, 20240103]).drop(columns="town")
    model = _fit(df, "categorical_nominal")
    encoded = pd.DataFrame(model.transform(df)).astype({"x": "Int64"})
    assert model(encoded.iloc[[0]], df.iloc[[0]]) == 0


def test_widened_codes_of_mixed_labels_in_two_series() -> None:
    df = pd.DataFrame({"c": ["no", 1, "no"], "x": [0.0, 1, 4]})
    model = _fit(df, "binary_asymmetric")
    encoded = pd.DataFrame(model.transform(df)).astype("Float64")
    assert model(encoded.iloc[0], encoded.iloc[1]) == 0.625


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_narrow_fraction_in_a_binary_column_with_text(dtype: Any) -> None:
    df = pd.DataFrame({"c": ["yes", 0.1, "yes"], "x": [0.0, 1, 2]})
    model = _fit(df, "binary_asymmetric", data_type=dtype)
    value = np.array([[0.1, 1.0]], dtype=np.float32)
    assert model(value[0], df.iloc[1]) == 0
    assert calculate_matrix(model, df, Y=value)[1, 0] == 0
    assert np.asarray(model.transform(value))[0, 0] == dtype(0.1)


def test_two_rows_of_a_raw_table_are_not_taken_for_codes() -> None:
    """Pandas turns them into floats, and 20240104 is also the code of 20240103."""
    df = pd.DataFrame({"day": [20240103, 20240112], "x": [0.5, 1.5]})
    gower = _fit(df, "categorical_nominal")
    raw = df.assign(day=[20240104, 20240112])
    for a, b in ((raw.iloc[0], raw.iloc[1]), (raw.iloc[1], raw.iloc[0])):
        with pytest.raises(ValueError, match=REFUSED):
            gower(a, b)
    with pytest.raises(ValueError, match=REFUSED):
        calculate_matrix(gower, raw.to_numpy(dtype=object).tolist())
    gower = _fit(df.assign(town=["a", "b"]), "categorical_nominal")
    gap = raw.assign(town=np.nan)[["day", "x", "town"]]
    with pytest.raises(ValueError, match=REFUSED):
        gower(gap.iloc[0], gap.iloc[1])


def test_a_row_of_floats_beside_sure_codes_holds_codes() -> None:
    """The code of the town "a" is sure, the row without a town holds only numbers."""
    levels, towns = ["1", "2", "3"], ["a", None, "b"]
    df = pd.DataFrame({"level": levels, "town": towns, "x": [0.0, 1, 4]})
    gower = _fit(df, "categorical_nominal", handle_unseen_categorical_nominal="missing")
    codes = pd.DataFrame(gower.transform(df)).astype(float)
    a, b = codes.iloc[0], codes.iloc[1]
    assert gower(a, b) == gower(b, a) == calculate_matrix(gower, df)[0, 1]


def test_a_raw_row_of_fractions_beside_codes_is_encoded() -> None:
    """The dose 0.1 is no proof that the row was encoded."""
    df = pd.DataFrame({"c": [1, "no", 1], "dose": [0.1, 0.2, 0.3], "x": [0.0, 1, 4]})
    kinds = {"c": "binary_symmetric", "dose": "categorical_nominal", "x": "numeric"}
    order = {"c": (1, "no")}
    gower = Gower(Config(feature_types=kinds, binary_symmetric_value_order=order))
    gower.fit(df)
    raw, codes = df[df.c == 1].astype({"c": int}), np.asarray(gower.transform(df))
    expected = calculate_matrix(gower, raw, Y=df)
    pairs = [[gower(raw.iloc[i], row) for row in codes] for i in range(2)]
    np.testing.assert_array_equal(pairs, expected)


def test_codes_as_float64_are_found_beside_a_raw_row_of_floats() -> None:
    df = pd.DataFrame({"day": [20240101, 20240108, 20240115], "x": [1.0, 5.0, 2.5]})
    gower: Any = _fit(df, "categorical_nominal")
    codes = np.asarray(gower.transform(df)).astype(np.float64)
    expected = calculate_matrix(gower, df)[1, 2]
    for row in (codes[2], codes[2].tolist()):
        assert gower(df.iloc[1], row) == gower(row, df.iloc[1]) == expected


def test_an_integer_does_not_find_the_cached_row_of_a_float() -> None:
    """The float stands for the label, the equal integer is another one."""
    df = pd.DataFrame({"id": [2**60 + 1, 3], "town": ["a", "a"], "x": [1, 5]})
    gower = _fit(df, "categorical_nominal")
    known, unseen = [2.0**60, "a", 1], [2**60, "a", 1]
    assert gower(known, known) == gower(known, df.iloc[0]) == 0
    for pair in ((unseen, known), (known, unseen)):
        with pytest.raises(ValueError, match=REFUSED):
            gower(*pair)
