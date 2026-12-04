"""Join NEA catalogs built by j-pod-catalog into one.

    python -m jpod.catalog.merge catalog_a.parquet catalog_b.parquet [...] --out catalog.parquet

All inputs must have the same columns and the same conversion settings (mu,
frame). An object present in more than one input is kept once if its orbit is
identical in all of them (same file contents: epoch, elements, H, G,
covariance). If the orbits differ, for example two downloads at different
epochs, the merge stops and lists them.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Columns that define an orbit; equal values mean the same NEOCC solution.
_ORBIT_COLUMNS = ["epoch_mjd_tt", "H", "G", "nongrav_model", "A2_au_d2", "n_fitted"]
_ARRAY_COLUMNS = ["kep", "covariance"]


def _same_orbit(rows):
    first = rows.iloc[0]
    for _, row in rows.iloc[1:].iterrows():
        if any(row[c] != first[c] for c in _ORBIT_COLUMNS):
            return False
        if any(not np.array_equal(np.asarray(row[c]), np.asarray(first[c])) for c in _ARRAY_COLUMNS):
            return False
    return True


def merge_catalogs(paths):
    catalogs = [pd.read_parquet(p) for p in paths]
    reference = catalogs[0]
    for path, catalog in zip(paths[1:], catalogs[1:]):
        if list(catalog.columns) != list(reference.columns):
            raise ValueError(f"{path}: columns differ from {paths[0]}")
        for key in ("mu_au3_d2", "frame"):
            if catalog.attrs.get(key) != reference.attrs.get(key):
                raise ValueError(f"{path}: {key} = {catalog.attrs.get(key)!r} differs from "
                                 f"{paths[0]} ({reference.attrs.get(key)!r})")

    merged = pd.concat(catalogs, ignore_index=True)
    duplicated = merged["designation"].duplicated(keep=False)
    conflicts = [
        designation
        for designation, rows in merged[duplicated].groupby("designation")
        if not _same_orbit(rows)
    ]
    if conflicts:
        raise ValueError(
            f"{len(conflicts)} objects have different orbits in different catalogs "
            f"(keep one download of each): {', '.join(sorted(conflicts)[:50])}"
        )
    n_identical = int(duplicated.sum() - merged.loc[duplicated, "designation"].nunique())
    merged = merged.drop_duplicates("designation", keep="first").reset_index(drop=True)

    merged.attrs = {
        "mu_au3_d2": reference.attrs.get("mu_au3_d2"),
        "frame": reference.attrs.get("frame"),
        "merged_from": [str(Path(p).resolve()) for p in paths],
        "source_dir": [c.attrs.get("source_dir") for c in catalogs],
        "files_sha256": [c.attrs.get("files_sha256") for c in catalogs],
        "n_files": int(sum(c.attrs.get("n_files", 0) for c in catalogs)),
    }
    return merged, n_identical


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("catalogs", nargs="+", type=Path, help="Catalog parquet files (2 or more)")
    parser.add_argument("--out", type=Path, required=True, help="Merged catalog parquet")
    args = parser.parse_args(argv)
    if len(args.catalogs) < 2:
        parser.error("give at least two catalogs")
    if args.out.resolve() in {p.resolve() for p in args.catalogs}:
        parser.error("--out must not overwrite an input catalog")

    merged, n_identical = merge_catalogs(args.catalogs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.out)
    sizes = " + ".join(str(len(pd.read_parquet(p))) for p in args.catalogs)
    print(f"Wrote {len(merged)} orbits to {args.out} ({sizes} in; "
          f"{n_identical} identical duplicates kept once)")


if __name__ == "__main__":
    main()
