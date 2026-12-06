"""Header-only index of the FITS images: exposure interval, observatory, footprint.

The index uses `image_geometry.load_image` (with read_data=False) so the epochs
and observatory codes are exactly those the per-image pipeline resolves later.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATE_OBS, OBSCODES_JSON, OBSERVATORY_FALLBACK, TIME_REFERENCE
from ..image_geometry import load_image

FITS_PATTERNS = ("*.fits", "*.fz")


def find_fits_files(folder):
    return sorted(p for pattern in FITS_PATTERNS for p in Path(folder).glob(pattern))


def _index_settings():
    """Time settings that change the indexed epochs; saved with the index and
    checked on reuse. The observatory fallback is not among them: its effect is
    the per-image observatory_code column, which j-pod compares with the code it
    resolves for each image."""
    return {
        "index_date_obs": str(DATE_OBS),
        "index_time_reference": str(TIME_REFERENCE),
    }


def _index_attrs(observatory_fallback):
    return {**_index_settings(), "index_observatory_fallback": str(observatory_fallback)}


def index_images(fits_files, observatory_fallback):
    rows = []
    for path in fits_files:
        stat = os.stat(path)
        info = load_image(
            str(path), observatory_fallback, TIME_REFERENCE, DATE_OBS, OBSCODES_JSON,
            read_data=False,
        )
        radius_deg = float(np.max(info.center.separation(info.corners).deg))
        rows.append(
            {
                "image": Path(path).name,
                "path": str(Path(path).resolve()),
                "start_utc": info.start_obs.utc.isot,
                "end_utc": info.end_obs.utc.isot,
                "start_jd_utc": float(info.start_obs.utc.jd),
                "end_jd_utc": float(info.end_obs.utc.jd),
                "observatory_code": info.observatory_code,
                "center_ra_deg": float(info.center.ra.deg),
                "center_dec_deg": float(info.center.dec.deg),
                "radius_deg": radius_deg,
                "filter": info.filter_name,
                # File stamps: a reused index is valid only for unchanged files.
                "file_size": stat.st_size,
                "file_mtime_ns": stat.st_mtime_ns,
            }
        )
    index = pd.DataFrame(rows)
    index.attrs = _index_attrs(observatory_fallback)
    _check_index(index)
    return index


def _check_index(index):
    duplicated = index["image"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            "image file names must be unique (they key the ephemeris dataset): "
            + ", ".join(sorted(index.loc[duplicated, "image"]))
        )
    if not (index["end_jd_utc"] > index["start_jd_utc"]).all():
        bad = index.loc[index["end_jd_utc"] <= index["start_jd_utc"], "image"]
        raise ValueError(f"exposure end is not after start for: {', '.join(bad)}")


def _read_saved_index(index_path):
    """A saved index, checked for file stamps and for the settings it was made with."""
    index = pd.read_parquet(index_path)
    missing_columns = {"path", "file_size", "file_mtime_ns"} - set(index.columns)
    if missing_columns:
        raise ValueError(
            f"{index_path} has no file stamps ({', '.join(sorted(missing_columns))}): "
            "it was written by an older version. Re-index once with --images."
        )
    expected = _index_settings()
    saved = {key: index.attrs.get(key) for key in expected}
    if saved != expected:
        raise ValueError(
            f"{index_path} was made with different settings: saved {saved}, current {expected}. "
            "Re-index from scratch (without --from)."
        )
    return index


def update_image_index(index_path, folder, observatory_fallback):
    """Bring a saved index up to date with the FITS files now in `folder`.

    Rows of files that are unchanged (same resolved path, size and modification
    time) are reused as they are; only new and modified files have their headers
    read. Indexed files that are no longer in `folder` are dropped. Returns the
    new index and a dict listing what was added, re-read and dropped.
    """
    old = _read_saved_index(index_path)
    files = [path.resolve() for path in find_fits_files(folder)]
    if not files:
        raise FileNotFoundError(f"No FITS files in {folder}")
    by_path = {row.path: row for row in old.itertuples(index=False)}

    reused, new_files, changed_files = [], [], []
    for path in files:
        row = by_path.get(str(path))
        if row is None:
            new_files.append(path)
            continue
        stat = os.stat(path)
        if stat.st_size == row.file_size and stat.st_mtime_ns == row.file_mtime_ns:
            reused.append(str(path))
        else:
            changed_files.append(path)
    present = {str(path) for path in files}
    dropped = sorted(p for p in by_path if p not in present)

    kept = old[old["path"].isin(reused)]
    to_read = new_files + changed_files
    if to_read:
        fresh = index_images(to_read, observatory_fallback)
        index = pd.concat([kept, fresh[kept.columns]], ignore_index=True)
    else:
        index = kept.reset_index(drop=True)
    index = index.sort_values("path", ignore_index=True)
    index.attrs = _index_attrs(observatory_fallback)
    _check_index(index)
    report = {
        "reused": len(reused),
        "added": [str(p) for p in new_files],
        "reread": [str(p) for p in changed_files],
        "dropped": dropped,
    }
    return index, report


def load_image_index(index_path):
    """Reuse a saved index (e.g. <dataset>_images.parquet) without reading headers.

    It is accepted only if it was made with the same DATE_OBS and TIME_REFERENCE,
    every indexed file still exists with the same size and modification time,
    and no FITS file was added to the indexed folders. Otherwise this raises,
    listing what changed.
    """
    index = _read_saved_index(index_path)

    problems = []
    for row in index.itertuples():
        try:
            stat = os.stat(row.path)
        except FileNotFoundError:
            problems.append(f"missing: {row.path}")
            continue
        if stat.st_size != row.file_size or stat.st_mtime_ns != row.file_mtime_ns:
            problems.append(f"changed: {row.path}")
    indexed = set(index["path"])
    for folder in sorted({str(Path(p).parent) for p in indexed}):
        for path in find_fits_files(folder):
            if str(path.resolve()) not in indexed:
                problems.append(f"not indexed: {path}")
    if problems:
        listing = "\n  ".join(problems[:50])
        more = f"\n  ... and {len(problems) - 50} more" if len(problems) > 50 else ""
        raise ValueError(
            f"{index_path} no longer matches the images ({len(problems)} files):\n  "
            f"{listing}{more}\nUpdate it with: j-pod-index --images <folder> "
            f"--from {index_path} --out <new index>.parquet"
        )
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Index the FITS image headers, or update a saved index after images "
                    "were added, removed or modified (only those headers are read).")
    parser.add_argument("--images", type=Path, required=True, help="Folder of FITS images (*.fits, *.fz)")
    parser.add_argument("--from", dest="from_index", type=Path, default=None,
                        help="Saved index to update (e.g. an earlier <out>_images.parquet); "
                             "omit to index every header")
    parser.add_argument("--out", type=Path, required=True,
                        help="New index (.parquet), for j-pod-propagate --image-index")
    parser.add_argument("-obs", "--observatory", type=str, default=OBSERVATORY_FALLBACK,
                        help="Observatory code for headers with neither a code nor a known site "
                             f"(default {OBSERVATORY_FALLBACK})")
    args = parser.parse_args(argv)

    if args.from_index is not None and args.out.resolve() == args.from_index.resolve():
        raise ValueError("--out must differ from --from: the saved index is kept unchanged")
    if args.from_index is None:
        files = find_fits_files(args.images)
        if not files:
            raise FileNotFoundError(f"No FITS files in {args.images}")
        print(f"Indexing {len(files)} image headers...", flush=True)
        index = index_images(files, args.observatory)
    else:
        index, report = update_image_index(args.from_index, args.images, args.observatory)
        print(f"Reused {report['reused']} unchanged images from {args.from_index}.")
        for label in ("added", "reread", "dropped"):
            paths = report[label]
            print(f"{label.capitalize()}: {len(paths)}")
            for path in paths:
                print(f"  {path}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    index.to_parquet(args.out)
    print(f"Saved {len(index)} images to {args.out}")


if __name__ == "__main__":
    main()
