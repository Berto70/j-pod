"""Header-only index of the FITS images: exposure interval, observatory, footprint.

The index uses `image_geometry.load_image` (with read_data=False) so the epochs
and observatory codes are exactly those the per-image pipeline resolves later.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATE_OBS, OBSCODES_JSON, TIME_REFERENCE
from ..image_geometry import load_image

FITS_PATTERNS = ("*.fits", "*.fz")


def find_fits_files(folder):
    return sorted(p for pattern in FITS_PATTERNS for p in Path(folder).glob(pattern))


def _index_settings(observatory_fallback):
    """Settings that change what the index contains; saved with it, checked on reuse."""
    return {
        "index_date_obs": str(DATE_OBS),
        "index_time_reference": str(TIME_REFERENCE),
        "index_observatory_fallback": str(observatory_fallback),
    }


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
    index.attrs = _index_settings(observatory_fallback)
    duplicated = index["image"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            "image file names must be unique (they key the ephemeris dataset): "
            + ", ".join(sorted(index.loc[duplicated, "image"]))
        )
    if not (index["end_jd_utc"] > index["start_jd_utc"]).all():
        bad = index.loc[index["end_jd_utc"] <= index["start_jd_utc"], "image"]
        raise ValueError(f"exposure end is not after start for: {', '.join(bad)}")
    return index


def load_image_index(index_path, observatory_fallback):
    """Reuse a saved index (e.g. <dataset>_images.parquet) without reading headers.

    It is accepted only if it was made with the same DATE_OBS, TIME_REFERENCE and
    observatory fallback, every indexed file still exists with the same size and
    modification time, and no FITS file was added to the indexed folders.
    Otherwise this raises, listing what changed: re-index with --images.
    """
    index = pd.read_parquet(index_path)
    missing_columns = {"path", "file_size", "file_mtime_ns"} - set(index.columns)
    if missing_columns:
        raise ValueError(
            f"{index_path} has no file stamps ({', '.join(sorted(missing_columns))}): "
            "it was written by an older version. Re-index once with --images."
        )
    expected = _index_settings(observatory_fallback)
    saved = {key: index.attrs.get(key) for key in expected}
    if saved != expected:
        raise ValueError(
            f"{index_path} was made with different settings: saved {saved}, current {expected}. "
            "Re-index with --images."
        )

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
            f"{listing}{more}\nRe-index with --images."
        )
    return index
