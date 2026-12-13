"""#345: obs.parquet keeps every categorical anndata can write, not only string ones.

pyarrow keeps a pandas Categorical through parquet when its categories are strings or bytes. For
integer, float or boolean categories it stores the values and drops the categories, so
``pd.read_parquet`` returned int64, float64 (an integer column with a missing value -- which
merges 2**53 and 2**53 + 1) or object. ``write_obs_parquet`` now records those columns'
categories in the footer and ``read_obs_parquet`` rebuilds them from it.
"""

import io
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cellstream.errors import IncompatibleSchemaError
from cellstream.header import OBS_CATEGORICALS_KEY, read_obs_parquet, write_obs_parquet

_BIG = [2**53, 2**53 + 1]  # one float64 apart
_HUGE = [2**63 + 3, 2**63 + 1]  # above int64's range, declared out of order


def _cat(values, categories, dtype, ordered=False):
    return pd.Categorical(values, categories=pd.Index(categories, dtype=dtype), ordered=ordered)


def _obs(**columns):
    obs = pd.DataFrame(columns, index=pd.Index([f"c{i}" for i in range(4)]))
    # What every column below is written beside: a string categorical parquet already kept, and
    # a plain integer column. Neither may change.
    obs["target_gene"] = pd.Categorical(["t1", "t0", None, "t1"], categories=["t1", "t0", "t9"])
    obs["n_umi"] = np.array([5, 6, 7, 8], dtype=np.int64)
    return obs


_LOST = {
    "int64": _cat([0, 1, None, 1], [0, 1], "int64"),
    "int64-complete": _cat([0, 1, 0, 1], [0, 1], "int64"),
    "above-2**53": _cat([_BIG[0], _BIG[1], None, _BIG[0]], _BIG, "int64"),
    "uint64-above-2**63": _cat([_HUGE[1], None, _HUGE[0], _HUGE[1]], _HUGE, "uint64"),
    "int8-unused": _cat([3, 3, None, 3], [1, 2, 3], "int8"),
    "ordered": _cat([0, 1, None, 1], [1, 0], "int64", ordered=True),
    "float64": _cat([0.5, 0.1, None, 1e300], [0.1, 0.5, 1e300], "float64"),
    "float32": _cat([0.5, 0.25, None, 0.25], [0.25, 0.5], "float32"),  # exact in float32
    "bool": _cat([False, True, None, True], [False, True], "bool"),
    "all-missing": _cat([None] * 4, [7], "int64"),
}


@pytest.mark.parametrize("name", list(_LOST))
def test_a_non_string_categorical_round_trips_exactly(tmp_path, name):
    obs = _obs(g=_LOST[name])
    p = tmp_path / "obs.parquet"

    write_obs_parquet(obs, p)

    pd.testing.assert_frame_equal(read_obs_parquet(p), obs, check_exact=True)
    # The record is what keeps it: parquet alone hands back plain values.
    assert not isinstance(pd.read_parquet(p)["g"].dtype, pd.CategoricalDtype)


@pytest.mark.parametrize(
    "categories,stored",
    [
        pytest.param(pd.Index([1, 2], dtype="Int64"), "int64", id="Int64"),
        pytest.param(pd.Index([False, True], dtype="boolean"), "bool", id="boolean"),
        pytest.param(pd.Index([0.5, 1.5], dtype="Float64"), "float64", id="Float64"),
    ],
)
def test_extension_typed_categories_come_back_as_the_type_they_are_stored_as(
    tmp_path, categories, stored
):
    """The categories take the stored values' type -- which is also what header.h5ad, written by
    anndata, gives them."""
    col = pd.Categorical([categories[1], None, categories[0], categories[1]], categories=categories)
    p = tmp_path / "obs.parquet"

    write_obs_parquet(_obs(g=col), p)

    got = read_obs_parquet(p)["g"]
    assert got.cat.categories.dtype == np.dtype(stored)
    assert list(got.cat.categories) == list(categories)
    assert list(got.cat.codes) == list(col.codes)


def test_only_the_non_string_categoricals_are_recorded(tmp_path):
    p = tmp_path / "obs.parquet"
    write_obs_parquet(_obs(a=_LOST["int64"], b=_LOST["bool"]), p)

    record = json.loads(pq.read_schema(p).metadata[OBS_CATEGORICALS_KEY])

    assert record == {
        "a": {"categories": [0, 1], "ordered": False},
        "b": {"categories": [False, True], "ordered": False},
    }


def test_an_obs_without_one_is_written_byte_for_byte_as_before(tmp_path):
    obs = _obs()
    write_obs_parquet(obs, tmp_path / "new.parquet")
    obs.to_parquet(tmp_path / "old.parquet", compression="zstd", index=True)

    assert (tmp_path / "new.parquet").read_bytes() == (tmp_path / "old.parquet").read_bytes()
    assert OBS_CATEGORICALS_KEY not in pq.read_schema(tmp_path / "new.parquet").metadata


def test_the_record_is_all_that_differs_from_what_pandas_writes(tmp_path):
    obs = _obs(**{name.replace("-", "_"): col for name, col in _LOST.items()})
    obs.attrs = {"source": "test"}
    write_obs_parquet(obs, tmp_path / "new.parquet")
    obs.to_parquet(tmp_path / "pandas.parquet", compression="zstd", index=True)

    new = pq.read_table(tmp_path / "new.parquet")
    old = pq.read_table(tmp_path / "pandas.parquet")
    meta = dict(new.schema.metadata)
    del meta[OBS_CATEGORICALS_KEY]
    assert meta == dict(old.schema.metadata)  # pandas metadata and df.attrs included
    assert new.replace_schema_metadata(None).equals(old.replace_schema_metadata(None))
    assert read_obs_parquet(tmp_path / "new.parquet").attrs == {"source": "test"}


def test_a_file_object_and_a_column_subset_read_like_a_path(tmp_path):
    obs = _obs(g=_LOST["above-2**53"], h=_LOST["bool"])
    p = tmp_path / "obs.parquet"
    write_obs_parquet(obs, p)

    pd.testing.assert_frame_equal(read_obs_parquet(io.BytesIO(p.read_bytes())), obs)
    pd.testing.assert_frame_equal(read_obs_parquet(p, columns=["n_umi", "g"]), obs[["n_umi", "g"]])
    assert read_obs_parquet(p, columns=[]).index.equals(obs.index)


def test_an_obs_parquet_written_before_the_record_reads_as_it_always_has(tmp_path):
    """Archives already written are left as they are: no record, so pd.read_parquet's values."""
    obs = _obs(g=_LOST["above-2**53"])
    p = tmp_path / "obs.parquet"
    obs.to_parquet(p, compression="zstd", index=True)  # what write_obs_parquet did before #345

    got = read_obs_parquet(p)

    pd.testing.assert_frame_equal(got, pd.read_parquet(p))
    assert got["g"].dtype == np.float64


def test_a_recorded_column_read_back_as_a_dictionary_is_rebuilt_from_the_record():
    """No pyarrow to date reads an integer column back as a dictionary; one that did must still
    get the record's categories -- unused ones and their order -- rather than a refusal."""
    from cellstream.header import _rebuilt_categorical, _recorded_categoricals

    entry = {"categories": [2, 0, 1], "ordered": False}
    values = pa.chunked_array([pa.array([0, 1, None, 1], type=pa.int64()).dictionary_encode()])
    schema = pa.schema([pa.field("g", values.type)]).with_metadata(
        {OBS_CATEGORICALS_KEY: json.dumps({"g": entry})}
    )

    assert _recorded_categoricals(schema) == {"g": entry}
    got = _rebuilt_categorical(values, entry, "g")
    pd.testing.assert_extension_array_equal(got, _cat([0, 1, None, 1], [2, 0, 1], "int64"))


def _with_record(record, obs=None):
    """An obs.parquet carrying ``record`` (a str, or an object to JSON-encode) as its footer key."""
    obs = _obs(g=_LOST["int64"]) if obs is None else obs
    table = pa.Table.from_pandas(obs, preserve_index=True)
    raw = record if isinstance(record, str) else json.dumps(record)
    table = table.replace_schema_metadata({**table.schema.metadata, OBS_CATEGORICALS_KEY: raw})
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf


@pytest.mark.parametrize(
    "record,match",
    [
        pytest.param("{", "is not JSON", id="not-json"),
        pytest.param([], "is not a JSON object", id="not-an-object"),
        pytest.param({"g": {"categories": 3, "ordered": False}}, "'categories' list", id="no-list"),
        pytest.param(
            {"g": {"categories": [0, 1], "ordered": 0}}, "boolean 'ordered'", id="ordered"
        ),
        pytest.param({"nope": {"categories": [0], "ordered": False}}, "lacks: 'nope'", id="column"),
        pytest.param(
            {"target_gene": {"categories": ["t0"], "ordered": False}},
            "not as integer, float or boolean values",
            id="stored-as-strings",
        ),
        pytest.param(
            {"g": {"categories": ["a", "b"], "ordered": False}}, "not int64 values", id="type"
        ),
        pytest.param(
            {"g": {"categories": [0, 1, 2**70], "ordered": False}}, "not int64 values", id="range"
        ),
        pytest.param(
            {"g": {"categories": [0], "ordered": False}},
            "a value that is not one of its recorded categories",
            id="value-outside",
        ),
        pytest.param(
            {"g": {"categories": [0, 1, 1], "ordered": False}}, "must be unique", id="duplicate"
        ),
    ],
)
def test_a_bad_record_is_refused(record, match):
    """Fail closed: a value outside the categories would otherwise read back as missing."""
    with pytest.raises(IncompatibleSchemaError, match=match):
        read_obs_parquet(_with_record(record))


@pytest.mark.parametrize(
    "column,categories",
    [
        # Arrow alone would convert the first one to an int64 [0, 1] without a word. (codex.)
        pytest.param("int64", [0.5, 1.5], id="fraction-for-integer"),
        pytest.param("int64", [False, True], id="boolean-for-integer"),
        pytest.param("int64", ["Infinity", 1], id="infinity-for-integer"),
        pytest.param("bool", [0, 1], id="integer-for-boolean"),
        pytest.param("float64", [False, True], id="boolean-for-float"),
        pytest.param("float64", ["NaN", 0.1], id="string-for-float"),
        pytest.param("float32", [0.1, 0.5], id="inexact-in-float32"),
    ],
)
def test_a_category_the_stored_type_cannot_hold_is_refused(column, categories):
    record = {"g": {"categories": categories, "ordered": False}}
    with pytest.raises(IncompatibleSchemaError, match="recorded categories are not"):
        read_obs_parquet(_with_record(record, _obs(g=_LOST[column])))


def test_infinite_float_categories_round_trip_as_strict_json(tmp_path):
    """JSON numbers cannot be infinite, and json.dumps would write the bare token Infinity."""
    obs = _obs(g=_cat([np.inf, 0.5, None, -np.inf], [-np.inf, 0.5, np.inf], "float64"))
    p = tmp_path / "obs.parquet"

    write_obs_parquet(obs, p)

    pd.testing.assert_frame_equal(read_obs_parquet(p), obs, check_exact=True)

    def refuse(token):
        raise AssertionError(f"not JSON: {token}")

    record = json.loads(pq.read_schema(p).metadata[OBS_CATEGORICALS_KEY], parse_constant=refuse)
    assert record["g"]["categories"] == ["-Infinity", 0.5, "Infinity"]


def test_a_column_past_the_size_cap_is_left_out_with_a_warning(tmp_path, monkeypatch):
    """The record lives in the parquet footer, which pyarrow -- pd.read_parquet too -- refuses to
    read past 100 MB, so a record of millions of categories left obs.parquet unreadable by
    anything. (codex.) A column past the cap reads back as plain values, as before the record."""
    import cellstream.header

    monkeypatch.setattr(cellstream.header, "_MAX_RECORD_BYTES", 100)
    many = list(range(100, 200))
    obs = _obs(small=_LOST["int64"], big=_cat([100, None, 101, 100], many, "int64"))
    p = tmp_path / "obs.parquet"

    with pytest.warns(UserWarning, match=r"obs column 'big' has 100 categories, too many"):
        write_obs_parquet(obs, p)

    got = read_obs_parquet(p)
    pd.testing.assert_series_equal(got["small"], obs["small"], check_exact=True)
    pd.testing.assert_series_equal(got["big"], pd.read_parquet(p)["big"])
    assert got["big"].dtype == np.float64
