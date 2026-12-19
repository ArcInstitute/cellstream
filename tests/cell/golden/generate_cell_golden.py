"""Generate the committed golden layout="cell" archives and expected.json.

tests/cell/test_golden_reverse_compat.py reads the COMMITTED archives and never regenerates
them, so editing this generator does not change the frozen fixtures. Run it only to add the
archives of another release, or to refresh a set on purpose.

Each run writes two archives, named after the release that wrote them, next to this file:

    <release>-pfordelta-grouped.csad   integer counts, codec="pfordelta" (schema_version 5),
                                       group_by="target_gene", reference=["non-targeting"]
    <release>-zstd-plain.csad          float32 values, codec="zstd" (schema_version 6), ungrouped

and rewrites expected.json, which depends only on the content defined below, not on the writer:
24 cells by 600 genes. Most cells use the first 10 genes and one has no values; three hold 256,
300 and 600 values, so that pfordelta's 256-value blocks are decoded too, not only its
VariableByte remainder. It uses nothing newer than cellstream 0.9.1's `write_sharded`, so any
release can run it:

    <python with cellstream==X.Y.Z installed> -I generate_cell_golden.py X.Y.Z

`-I` keeps a checkout's `src/` from shadowing the installed release. Every set was written on
Python 3.11 with pandas 2.3.3 and anndata 0.12.19, the oldest stack in CI, so every CI job can
read the header.h5ad and obs.parquet that stack wrote.

The committed sets:

- 0.9.1 and 0.12.0: the wheels from PyPI.
- 0.13.0: the 0.13.0 release branch before its tag, run from the checkout with
  PYTHONPATH=src and setuptools-scm's version for that commit in src/cellstream/_version.py, so
  their manifests record a private development version. They are the first sets written with
  header="no_obs", the default from 0.13.0.
- 0.13.1: the header-gzip branch before the 0.13.1 tag, run the same way. They are the first
  sets whose header.h5ad is gzip-compressed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).parent

N_OBS, N_VARS = 24, 600
# Interleaved, so a grouped archive stores the cells in a different order than the input.
LABELS = ["GENE_A", "GENE_B", "non-targeting", "GENE_C", "non-targeting", "GENE_A"]
REFERENCE = ["non-targeting"]
EMPTY_ROW = 5  # a cell with no values: its frame holds nnz == 0
# Rows wide enough for FastPFor's blocks. pfordelta encodes a row's values in blocks of 256 and
# only the remainder with VariableByte, so narrow rows alone never reach the block decoder.
# Row -> its nonzero columns.
WIDE_ROWS = {
    6: np.arange(N_VARS),  # 600 values: two blocks and a remainder
    8: np.arange(0, 512, 2),  # 256 values: one block, no remainder (a reference cell)
    15: np.arange(1, N_VARS, 2),  # 300 values: one block and a remainder
}


def counts() -> np.ndarray:
    """The integer matrix, in input order. Arithmetic, not a random generator, so no library
    version can change it. Narrow rows hold 6..12 in the first 10 genes; wide rows hold 1..13 with
    a few values above 40000, which a block stores as exceptions."""
    i = np.arange(N_OBS)[:, None]
    j = np.arange(N_VARS)[None, :]
    v = (3 * i + 5 * j + i * j) % 13
    v[v < 6] = 0
    v[:, 10:] = 0
    v[EMPTY_ROW, :] = 0
    for row, cols in WIDE_ROWS.items():
        vals = 1 + cols % 13
        big = cols % 97 == 0
        vals[big] = 40000 + cols[big]
        v[row, :] = 0
        v[row, cols] = vals
    return v.astype(np.int32)


def golden_adata(kind: str) -> ad.AnnData:
    """kind="counts": int32 counts for pfordelta. kind="float": the counts / 4 as float32
    (multiples of 0.25, exact in float32) for zstd."""
    c = counts()
    X = c if kind == "counts" else (c / 4).astype(np.float32)
    obs = pd.DataFrame(
        {
            "target_gene": pd.Categorical([LABELS[i % len(LABELS)] for i in range(N_OBS)]),
            "batch": [f"b{i % 2}" for i in range(N_OBS)],
            "n_counts": c.sum(axis=1).astype(np.int64),
            "score": np.arange(N_OBS, dtype=np.float64) / 8,
        },
        index=[f"cell{i:02d}" for i in range(N_OBS)],
    )
    var = pd.DataFrame(
        {"symbol": [f"SYM{j}" for j in range(N_VARS)]},
        index=[f"g{j}" for j in range(N_VARS)],
    )
    a = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=var)
    a.uns["golden"] = "cellstream reverse-compat fixture"
    a.obsm["X_pca"] = np.stack([np.arange(N_OBS) / 2, -np.arange(N_OBS) / 4], axis=1).astype(
        np.float32
    )
    return a


def expected() -> dict:
    a = golden_adata("counts")
    obs = a.obs
    X = sp.csr_matrix(counts())
    return {
        "n_obs": N_OBS,
        "n_vars": N_VARS,
        "obs_names": [str(x) for x in obs.index],
        "var_names": [str(x) for x in a.var_names],
        # The counts in input order, as CSR; the zstd archives hold them / 4.
        "X": {
            "indptr": X.indptr.tolist(),
            "indices": X.indices.tolist(),
            "data": X.data.tolist(),
        },
        "obs": {
            "target_gene": [str(x) for x in obs["target_gene"]],
            "batch": [str(x) for x in obs["batch"]],
            "n_counts": [int(x) for x in obs["n_counts"]],
            "score": [float(x) for x in obs["score"]],
        },
        "var_symbol": [str(x) for x in a.var["symbol"]],
        "uns_golden": a.uns["golden"],
        "obsm_X_pca": a.obsm["X_pca"].astype(np.float64).tolist(),
        "group_sizes": {
            str(k): int(v) for k, v in obs["target_gene"].astype(str).value_counts().items()
        },
        "reference": REFERENCE,
    }


def dumps(d: dict) -> str:
    """expected.json with one matrix row per line, so a diff shows which row changed."""
    out = []
    for key, val in d.items():
        if isinstance(val, list) and val and isinstance(val[0], list):
            rows = ",\n  ".join(json.dumps(r) for r in val)
            out.append(f" {json.dumps(key)}: [\n  {rows}\n ]")
        else:
            out.append(f" {json.dumps(key)}: {json.dumps(val)}")
    return "{\n" + ",\n".join(out) + "\n}\n"


def main(release: str) -> None:
    from cellstream import write_sharded  # the installed (or PYTHONPATH) cellstream

    # unsafe_no_lock: nothing else writes these files, and releases before 0.12.0 leave their
    # <archive>.lock file behind.
    write_sharded(
        golden_adata("counts"),
        str(HERE / f"{release}-pfordelta-grouped.csad"),
        layout="cell",
        codec="pfordelta",
        group_by="target_gene",
        reference=REFERENCE,
        overwrite=True,
        unsafe_no_lock=True,
    )
    write_sharded(
        golden_adata("float"),
        str(HERE / f"{release}-zstd-plain.csad"),
        layout="cell",
        codec="zstd",
        data_dtype="float32",
        overwrite=True,
        unsafe_no_lock=True,
    )
    (HERE / "expected.json").write_text(dumps(expected()))
    print(f"wrote {release}-pfordelta-grouped.csad, {release}-zstd-plain.csad, expected.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: generate_cell_golden.py <release, e.g. 0.12.0>")
    main(sys.argv[1])
