"""Reverse-compat guard for layout="cell". Every cellstream release from 0.13.0 on reads
schema_version 5 and 6 (docs/format.md section 11), so it MUST read these committed archives.

tests/cell/golden/ holds two archives per writing release: pfordelta integer counts, grouped
with a reference group (schema_version 5), and zstd float32 values, ungrouped (schema_version 6).
They were written by 0.9.1 and 0.12.0 from PyPI, by the 0.13.0 release branch with its
header="no_obs" default, and by the 0.13.1 branch, whose header.h5ad is gzip-compressed. Older
manifests lack keys newer writers add: 0.9.1 has no edit_token, and neither 0.9.1 nor 0.12.0
records a header mode. The test reads the COMMITTED bytes and never regenerates them;
expected.json holds what every archive must decode to.

A failure here means a change stopped reading archives an earlier release wrote: fix the reader,
not the fixtures. To cover another release, add its pair with golden/generate_cell_golden.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import cellstream

GOLDEN = Path(__file__).parent / "golden"
EXPECTED = json.loads((GOLDEN / "expected.json").read_text())

# file, schema_version, codec, grouped, header mode (an absent manifest key means "full")
FIXTURES = [
    ("0.9.1-pfordelta-grouped.csad", 5, "pfordelta", True, "full"),
    ("0.9.1-zstd-plain.csad", 6, "zstd", False, "full"),
    ("0.12.0-pfordelta-grouped.csad", 5, "pfordelta", True, "full"),
    ("0.12.0-zstd-plain.csad", 6, "zstd", False, "full"),
    ("0.13.0-pfordelta-grouped.csad", 5, "pfordelta", True, "no_obs"),
    ("0.13.0-zstd-plain.csad", 6, "zstd", False, "no_obs"),
    ("0.13.1-pfordelta-grouped.csad", 5, "pfordelta", True, "no_obs"),
    ("0.13.1-zstd-plain.csad", 6, "zstd", False, "no_obs"),
]

# The sets whose header.h5ad deflates every non-scalar dataset (docs/format.md section 7).
GZIP_HEADERS = {"0.13.1-pfordelta-grouped.csad", "0.13.1-zstd-plain.csad"}


def test_every_committed_archive_is_listed():
    """A pair added to golden/ without a FIXTURES entry would never be read."""
    assert sorted(p.name for p in GOLDEN.glob("*.csad")) == sorted(f[0] for f in FIXTURES)


@pytest.mark.parametrize("name", [f[0] for f in FIXTURES])
def test_the_headers_are_in_the_form_named(name):
    """So that the reads below cover both: the 0.13.1 sets gzip every header dataset, and the
    earlier ones leave var uncompressed."""
    import io

    import h5py

    from cellstream.packed.reader import PackedArchive

    found = {}
    with h5py.File(io.BytesIO(PackedArchive(GOLDEN / name).member_bytes("header.h5ad")), "r") as f:
        f.visititems(
            lambda key, obj: (
                found.__setitem__(key, obj.compression)
                if isinstance(obj, h5py.Dataset) and obj.shape not in (None, ())
                else None
            )
        )
    assert "var/symbol" in found
    if name in GZIP_HEADERS:
        assert set(found.values()) == {"gzip"}, found
    else:
        assert found["var/symbol"] is None and found["var/_index"] is None, found


def test_the_content_reaches_the_block_decoder():
    """pfordelta encodes a row's values in FastPFor blocks of 256 and only the remainder with
    VariableByte, so without rows this wide the block decoder would go untested. One row fills a
    block exactly, one adds a remainder, one fills two blocks."""
    assert {256, 300, 600} <= set(np.diff(EXPECTED["X"]["indptr"]).tolist())


@pytest.fixture(params=FIXTURES, ids=[f[0] for f in FIXTURES])
def golden(request):
    name, schema, codec, grouped, header = request.param
    with cellstream.open(GOLDEN / name) as store:
        yield store, schema, codec, grouped, header


def _expected_X(codec: str) -> np.ndarray:
    x = EXPECTED["X"]
    shape = (EXPECTED["n_obs"], EXPECTED["n_vars"])
    counts = sp.csr_matrix(
        (np.array(x["data"], dtype=np.int64), x["indices"], x["indptr"]), shape=shape
    ).toarray()
    # The zstd archives hold counts / 4: multiples of 0.25, exact in float32.
    return counts if codec == "pfordelta" else (counts / 4).astype(np.float32)


def _input_rows(names) -> np.ndarray:
    """Input-order position of each cell name: a grouped archive stores its cells by group."""
    pos = {n: i for i, n in enumerate(EXPECTED["obs_names"])}
    return np.array([pos[str(n)] for n in names], dtype=np.int64)


def test_manifest(golden):
    store, schema, codec, grouped, header = golden
    assert store.manifest["schema_version"] == schema
    assert store.manifest["codec"] == codec
    assert store.manifest.get("header", "full") == header
    assert store.shape == (EXPECTED["n_obs"], EXPECTED["n_vars"])
    assert store.is_grouped is grouped


def test_matrix(golden):
    store, _, codec, _, _ = golden
    rows = _input_rows(store.obs_names)
    exp = _expected_X(codec)[rows]
    every_row = np.arange(EXPECTED["n_obs"], dtype=np.int64)
    np.testing.assert_array_equal(store.gather_rows(every_row).toarray(), exp)
    # The backed AnnData view, on rows out of order and repeated.
    picks = np.array([3, 0, 23, 5, 3], dtype=np.int64)
    view = store.to_anndata(backed=True)
    np.testing.assert_array_equal(view.X[picks].toarray(), exp[picks])


def test_obs_and_var(golden):
    store, *_ = golden
    rows = _input_rows(store.obs_names)
    assert sorted(store.obs_names) == EXPECTED["obs_names"]
    obs = store.obs
    for col, values in EXPECTED["obs"].items():
        got = obs[col].astype(str) if col in ("target_gene", "batch") else obs[col]
        assert list(got) == [values[i] for i in rows], col
    assert [str(x) for x in store.var_names] == EXPECTED["var_names"]
    assert [str(x) for x in store.var["symbol"]] == EXPECTED["var_symbol"]


def test_read_h5ad(golden):
    """The whole AnnData, the header's uns and obsm included."""
    store, _, codec, _, _ = golden
    a = cellstream.read_h5ad(store.path)
    rows = _input_rows(a.obs_names)
    np.testing.assert_array_equal(a.X.toarray(), _expected_X(codec)[rows])
    assert [str(x) for x in a.var_names] == EXPECTED["var_names"]
    assert a.uns["golden"] == EXPECTED["uns_golden"]
    np.testing.assert_array_equal(
        np.asarray(a.obsm["X_pca"], dtype=np.float64),
        np.array(EXPECTED["obsm_X_pca"])[rows],
    )


def test_groups(golden):
    store, _, codec, grouped, _ = golden
    if not grouped:
        assert store.group_spans() == []
        assert store.read_reference() is None
        return
    sizes = EXPECTED["group_sizes"]
    assert sorted(store.group_labels()) == sorted(sizes)
    labels = list(store.obs["target_gene"].astype(str))
    exp = _expected_X(codec)[_input_rows(store.obs_names)]
    for label, n in sizes.items():
        mask = np.array([x == label for x in labels])
        got = store.read_group(label)
        assert got.shape[0] == n
        np.testing.assert_array_equal(got.toarray(), exp[mask])
    n_ref = sum(sizes[label] for label in EXPECTED["reference"])
    assert store.reference_row_count() == n_ref
    # Reference rows lead the storage order.
    np.testing.assert_array_equal(store.read_reference().toarray(), exp[:n_ref])
