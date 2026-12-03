"""Header-only index of the FITS images: exposure interval, observatory, footprint.

The index uses `image_geometry.load_image` (with read_data=False) so the epochs
and observatory codes are exactly those the per-image pipeline resolves later.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATE_OBS, OBSCODES_JSON, TIME_REFERENCE
from ..image_geometry import load_image


def index_images(fits_files, observatory_fallback):
    rows = []
    for path in fits_files:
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
            }
        )
    index = pd.DataFrame(rows)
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
