"""Cross-check the ASSIST propagation against the previous plain-REBOUND
propagator of the dev_gb_nea branch (independent N-body and frame code).

The legacy code integrates Sun + planets + Moon (Newtonian, initialized from
DE440) with REBOUND/IAS15; ASSIST is run with the matching forces (SUN,
PLANETS; no GR, no harmonics, no asteroids). The remaining force-model
difference is Pluto and the legacy N-body planets drifting from DE440.

    python validation/compare_with_legacy_rebound.py LEGACY_PARENT DE440_BSP CATALOG
"""
import sys
import numpy as np
import pandas as pd
from astropy.time import Time
from astropy.coordinates import solar_system_ephemeris

legacy_parent, de440, catalog_path = sys.argv[1:4]
sys.path.insert(0, legacy_parent)

# The legacy code asks astropy for "de440s" (downloaded from JPL): use the local DE440 instead.
_set = solar_system_ephemeris.set
solar_system_ephemeris.set = lambda name: _set(de440 if name == "de440s" else name)
import jpod_legacy.propagator.propagation as legacy
legacy.get_asteroid_perturber_states_ecliptic = lambda *a, **k: {}  # no asteroid perturbers

from jpod.propagator.assist_propagation import (
    default_settings, make_ephem, build_epoch_grid, propagate_states, observe_object,
)

OBS = "Z32"
EPOCHS = ["2016-03-10T21:00:00", "2017-05-27T22:04:14.733", "2019-11-02T03:30:00", "2024-08-15T23:45:00"]
EXPOSURE_S = 40.0

catalog = pd.read_parquet(catalog_path)
settings = default_settings(de440, None, ("SUN", "PLANETS"))
ephem = make_ephem(settings)

rows = []
for _, record in catalog.iterrows():
    record = record.to_dict()
    nd = 6 + int(record["n_fitted"])
    cov = np.asarray(record["covariance"]).reshape(nd, nd)[:6, :6]
    # Legacy catalog convention: au and au/yr, upper-triangle covariance columns.
    scale = np.r_[np.ones(3), np.full(3, 365.25)]
    cov_yr = cov * np.outer(scale, scale)
    legacy_row = {"epoch_mjd_tdt": record["epoch_mjd_tt"], "H": record["H"]}
    for k, c in enumerate(["x", "y", "z", "vx", "vy", "vz"]):
        legacy_row[c] = record[c] * scale[k]
    for i in range(6):
        for j in range(i, 6):
            legacy_row[f"cov_cart_{i+1}{j+1}"] = cov_yr[i, j]
    legacy_df = pd.DataFrame([legacy_row], index=[record["designation"]])

    for epoch in EPOCHS:
        start = Time(epoch, scale="utc")
        end = start + EXPOSURE_S / 86400.0
        old = legacy.propagate(legacy_df, (start, start, end), OBS)[record["designation"]]

        index = pd.DataFrame([{
            "image": "probe", "start_jd_utc": start.jd, "end_jd_utc": end.jd,
            "observatory_code": OBS, "center_ra_deg": old["RA"], "center_dec_deg": old["DEC"],
            "radius_deg": 1.0,
        }])
        grid = build_epoch_grid(ephem, index)
        states, phi, cov_icrs = propagate_states(ephem, settings, record, grid.t_rel)
        new = observe_object(grid, settings, record, states, phi, cov_icrs, [0])[0]
        dra = (new["RA"] - old["RA"]) * np.cos(np.radians(old["DEC"])) * 3600
        ddec = (new["DEC"] - old["DEC"]) * 3600
        rows.append({
            "object": record["designation"], "epoch": epoch,
            "dRA*cosDec [arcsec]": dra, "dDec [arcsec]": ddec,
            "SMAA new/old": new["SMAA_3sigma"] / old["SMAA_3sigma"],
            "SMIA new/old": new["SMIA_3sigma"] / old["SMIA_3sigma"],
            "dPA [deg]": (new["LOV_PA"] - old["LOV_PA"] + 90) % 180 - 90,
            "rate ratio": new["sky_speed"] / old["sky_speed"],
            "SMAA_3sigma [arcsec]": new["SMAA_3sigma"],
        })
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
