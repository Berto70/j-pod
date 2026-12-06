"""Read the precomputed ephemeris dataset for one image.

The dataset (from `j-pod-propagate`) holds the object-image pairs that passed
the coarse cut, with positions, rates, 3-sigma ellipses and V. It is paired
with `<dataset>_images.parquet`, which lists every propagated image with its
exposure interval. An image in that list with no rows has no NEA candidates;
an image missing from it was not propagated, which is an error.
"""

from functools import lru_cache
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.table import QTable
from astropy.time import Time

from .propagator.assist_propagation import LOCAL_ORBIT_SOURCE, images_path_for
from .schema import DEC_RATE_COLUMN, RA_RATE_COLUMN, RATE_UNIT

# Exposure start/end must agree with the dataset's to this tolerance.
_TIME_TOLERANCE_S = 1e-3


class EphemerisDataset:
    def __init__(self, path, allow_incomplete=False):
        path = Path(path)
        self.path = path
        self.rows = pd.read_parquet(path)
        self.images = pd.read_parquet(images_path_for(path)).set_index("image", verify_integrity=True)
        n_failed = int(self.rows.attrs.get("n_failed", 0))
        if n_failed and not allow_incomplete:
            raise RuntimeError(
                f"{path} is incomplete: {n_failed} objects failed to propagate "
                f"(see {path.with_suffix('.failed.csv')}). Rerun the propagation, "
                "or pass --allow-incomplete-ephemerides."
            )
        self._groups = self.rows.groupby("image").indices

    def table_for_image(self, image_name, start_obs, end_obs, observatory_code):
        """QTable in the pipeline's column convention for one image.

        The image's exposure start/end and observatory code must be those the
        dataset was propagated for."""
        if image_name not in self.images.index:
            raise KeyError(
                f"{image_name} is not in the ephemeris dataset {self.path}; "
                "rerun j-pod-propagate including this image."
            )
        entry = self.images.loc[image_name]
        for label, header_time, stored_jd in (
            ("start", start_obs, entry["start_jd_utc"]),
            ("end", end_obs, entry["end_jd_utc"]),
        ):
            offset_s = abs((Time(header_time).utc - Time(stored_jd, format="jd", scale="utc")).to_value(u.s))
            if offset_s > _TIME_TOLERANCE_S:
                raise ValueError(
                    f"{image_name}: exposure {label} differs by {offset_s:.3f} s from the "
                    "ephemeris dataset; the header or the time settings changed since "
                    "propagation. Rerun j-pod-propagate."
                )
        if str(entry["observatory_code"]) != str(observatory_code):
            raise ValueError(
                f"{image_name}: observatory code {observatory_code} differs from the "
                f"ephemeris dataset's {entry['observatory_code']}; the header or the "
                "-obs fallback changed since propagation. Rerun j-pod-propagate, or "
                "pass the same -obs."
            )
        rows = self.rows.iloc[self._groups.get(image_name, np.array([], dtype=int))]
        return _to_table(rows, self.rows.attrs.get("created_utc", ""))


def _to_table(rows, created):
    table = QTable()
    designation = rows["designation"].astype(str).to_numpy()
    table["Name"] = designation
    table["Number"] = np.where(np.char.isdigit(designation.astype(str)), designation, "")
    for column, unit in (("RA", u.deg), ("DEC", u.deg), ("RA_end", u.deg), ("DEC_end", u.deg)):
        table[column] = rows[column].to_numpy(dtype=float) * unit
    table[RA_RATE_COLUMN] = rows["RA_cosdec_rate"].to_numpy(dtype=float) * RATE_UNIT
    table[DEC_RATE_COLUMN] = rows["DEC_rate"].to_numpy(dtype=float) * RATE_UNIT
    table["sky_speed"] = rows["sky_speed"].to_numpy(dtype=float) * RATE_UNIT
    # Every catalog orbit has a covariance; posunc is the circular fallback
    # of filter_in_image/add_detection_probability and stays unused (NaN).
    table["posunc"] = np.full(len(rows), np.nan) * u.arcsec
    table["V"] = rows["V"].to_numpy(dtype=float) * u.mag
    table["H"] = rows["H"].to_numpy(dtype=float) * u.mag
    table["G"] = rows["G"].to_numpy(dtype=float)
    table["r_helio"] = rows["r_helio"].to_numpy(dtype=float) * u.au
    table["delta"] = rows["delta"].to_numpy(dtype=float) * u.au
    table["phase_angle"] = rows["phase_angle"].to_numpy(dtype=float) * u.deg
    table["SMAA_3sigma"] = rows["SMAA_3sigma"].to_numpy(dtype=float) * u.arcsec
    table["SMIA_3sigma"] = rows["SMIA_3sigma"].to_numpy(dtype=float) * u.arcsec
    table["THETA_3sigma"] = rows["THETA_3sigma"].to_numpy(dtype=float) * u.deg
    table["LOV_PA"] = rows["LOV_PA"].to_numpy(dtype=float) * u.deg
    table["class"] = np.full(len(rows), "NEA", dtype="U3")
    table["sub-class"] = rows["orbit_type"].astype(str).to_numpy()
    table["PHA"] = rows["pha"].astype(str).to_numpy()
    table["source"] = np.full(len(rows), LOCAL_ORBIT_SOURCE, dtype=f"U{len(LOCAL_ORBIT_SOURCE)}")
    table.meta["ephemeris_created_utc"] = created
    return table


@lru_cache(maxsize=2)
def load_ephemeris_dataset(path, allow_incomplete=False):
    return EphemerisDataset(path, allow_incomplete)
