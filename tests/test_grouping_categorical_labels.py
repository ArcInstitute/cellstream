"""#344: a Categorical's group labels are its categories' names -- the same on pandas 2 and 3.

pandas 3's ``.astype(str)`` converts a Categorical through ``np.asarray``, which turns integer
categories into float64 once a value is missing: groups were named '0.0' / '1.0' where pandas 2
names them '0' / '1', and integers that collide as float64 merged into one group. The names below
are pandas 2's, written out, so this file checks the same thing under both versions.
"""

import numpy as np
import pandas as pd
import pytest

from cellstream.grouping import MISSING_GROUP_LABEL, plan_group_shards, stringify_group_labels

_PANDAS_2 = pd.__version__.startswith("2.")


def _cat(values, categories, dtype, ordered=False):
    return pd.Series(
        pd.Categorical(values, categories=pd.Index(categories, dtype=dtype), ordered=ordered)
    )


_BIG = [2**53, 2**53 + 1]  # one float64 apart: 9007199254740992.0 for both
_HUGE = [2**63 + 1, 2**63 + 3]  # above int64's range


@pytest.mark.parametrize("missing", [False, True], ids=["complete", "with-missing"])
@pytest.mark.parametrize(
    "values,categories,dtype,ordered,want",
    [
        pytest.param([0, 1], [0, 1], "int64", False, ["0", "1"], id="int64"),
        pytest.param([0, 1], [0, 1], "int8", False, ["0", "1"], id="int8"),
        pytest.param([-5, 7], [-5, 7], "int64", False, ["-5", "7"], id="negative"),
        pytest.param(_BIG, _BIG, "int64", False, [str(v) for v in _BIG], id="above-2**53"),
        pytest.param(
            _HUGE, _HUGE, "uint64", False, [str(v) for v in _HUGE], id="uint64-above-2**63"
        ),
        pytest.param([3, 3], [1, 2, 3], "int64", False, ["3", "3"], id="unused-categories"),
        pytest.param([0, 1], [1, 0], "int64", True, ["0", "1"], id="ordered"),
        pytest.param([0.5, 1.0], [0.5, 1.0], "float64", False, ["0.5", "1.0"], id="float64"),
        pytest.param([False, True], [False, True], "bool", False, ["False", "True"], id="bool"),
        pytest.param(["a", "b"], ["a", "b"], object, False, ["a", "b"], id="str"),
    ],
)
def test_a_categorical_is_named_by_its_categories(
    values, categories, dtype, ordered, want, missing
):
    col = _cat(values + [None] * missing, categories, dtype, ordered)
    want = want + [MISSING_GROUP_LABEL] * missing

    assert list(stringify_group_labels(col)) == want
    if _PANDAS_2:
        # pandas 2's own .astype(str) -- the names every pandas 2 archive carries -- agrees.
        expected = col.astype(str).to_numpy(dtype=object)
        expected[col.isna().to_numpy()] = MISSING_GROUP_LABEL
        assert list(expected) == want


@pytest.mark.parametrize(
    "categories", [pytest.param([7], id="unused-category"), pytest.param([], id="no-categories")]
)
def test_an_all_missing_categorical_is_one_missing_label(categories):
    assert list(stringify_group_labels(_cat([None, None], categories, "int64"))) == ["nan", "nan"]


@pytest.mark.parametrize("categories", [_BIG, _HUGE], ids=["above-2**53", "uint64-above-2**63"])
def test_integer_categories_that_collide_as_float64_stay_two_groups(categories):
    """The merge #344 reported: on pandas 3 the planner made ONE record of both populations."""
    dtype = "uint64" if categories[0] >= 2**63 else "int64"
    labels = _cat([categories[0]] * 4 + [categories[1]] * 4 + [None] * 4, categories, dtype)
    plan = plan_group_shards(
        group_labels=labels,
        per_row_nnz=np.ones(12, np.int64),
        reference_mask=None,
        target_shard_bytes=1 << 20,
        bytes_per_nnz=4,
    )
    records = [(g["label"], g["row_start"], g["row_stop"]) for g in plan.groups]
    assert records == [(str(categories[0]), 0, 4), (str(categories[1]), 4, 8), ("nan", 8, 12)]


def test_a_categorical_is_named_positionally():
    """A non-default index must not realign the codes -- row order here is archive row order."""
    col = _cat([1, None, 0, 1], [0, 1], "int64")
    col.index = [7, 3, 99, 1]
    assert list(stringify_group_labels(col)) == ["1", "nan", "0", "1"]
