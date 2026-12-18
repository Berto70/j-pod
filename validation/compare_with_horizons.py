"""Compare J-POD/ASSIST ephemerides with JPL Horizons (requires network and
`pip install -e .[validation]`).

    python validation/compare_with_horizons.py CATALOG [--n 25] [--obs Z32]
        [--epochs 2016-03-10T21:00 2019-11-02T03:30] [--seed 1] [--out cmp.csv]

For a random sample of catalog objects and the given UTC epochs, it prints and
saves:
* the offset (ours - Horizons) in arcsec, and the same offset in units of our
  3-sigma ellipse (metric <= 1: inside the ellipse);
* Horizons' 3-sigma ellipse (quantity 37) beside ours;
* the offset split along and across our ellipse's major axis (the line of
  variations), each in units of the matching 3-sigma semi-axis;
* the orientation difference: Horizons' Theta is measured from east toward
  north, our LOV_PA from north toward east, so Theta = 90 deg - PA;
* V (ours) - APmag (Horizons, quantity 9), and the same after removing the
  difference in H between the NEOCC and JPL catalogues (tests the phase model);
* r, Delta and the phase angle.

Horizons uses JPL's orbit solution and NEOCC's differs, so offsets inside the
ellipse along the LOV are expected. For needle-like ellipses (axis ratio
1e4-1e5) the across-axis component can exceed SMIA by a few times: the two
nominal orbits do not lie on one straight line of variations (the true one is
curved). That is a limit of the linear ellipse, not an error. Look for
|along/SMAA| > 1, or orientation differences above a degree on elongated
ellipses.
"""

import argparse
import re
import dataclasses

import numpy as np
import pandas as pd
from astropy.time import Time
from astroquery.jplhorizons import Horizons

from jpod.propagator.assist_propagation import (
    build_epoch_grid, default_settings, make_ephem, observe_object, propagate_states,
)


def horizons_id(designation):
    # "2004MN4" -> "2004 MN4"; numbered objects as "99942;" (asteroid, not a planet/moon id)
    if designation.isdigit():
        return f"{designation};"
    return re.sub(r"^(\d{4})([A-Z])", r"\1 \2", designation)


def along_across(d_east, d_north, pa_deg):
    """Offset components along and across the major axis at position angle pa (N->E)."""
    pa = np.radians(pa_deg)
    along = d_north * np.cos(pa) + d_east * np.sin(pa)
    across = -d_north * np.sin(pa) + d_east * np.cos(pa)
    return along, across


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--obs", default="Z32")
    parser.add_argument("--epochs", nargs="+",
                        default=["2016-03-10T21:00:00", "2019-11-02T03:30:00", "2024-08-15T23:45:00"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--designation", nargs="*", default=None,
                        help = "Use only these catalog objects instead of a random seed")
    parser.add_argument("--epsilon", type=float, default=None,
                        help = "IAS15 epsilon (default: the value in config.py)")
    parser.add_argument("--adaptive-mode", type=int, default=None,
                        help = "IAS15 adaptive mode (default: the value in config.py)")
    parser.add_argument("--out", default="horizons_comparison.csv")
    args = parser.parse_args()

    catalog = pd.read_parquet(args.catalog)
    if args.designation:
        sample = catalog[catalog["designation"].isin(args.designation)]
        missing = set(args.designation)-set(sample["designation"])
        if missing:
            raise SystemExit(f"Not in the catalog: {sorted(missing)}")
    else:
        sample = catalog.sample(min(args.n, len(catalog)), random_state=args.seed)

    
    settings = default_settings()
    overrides = {}
    if args.epsilon is not None:
        overrides["ias15_epsilon"]=args.epsilon
    if args.adaptive_mode is not None:
        overrides["ias15_adaptive_mode"]=args.adaptive_mode
    if overrides:
        settings = dataclasses.replace(settings, **overrides)
    print(f"IAS15 settings: mode {settings.ias15_adaptive_mode}, epsilon {settings.ias15_epsilon}")

    ephem = make_ephem(settings)

    starts = Time(args.epochs, scale="utc")
    index = pd.DataFrame({
        "image": [f"e{k}" for k in range(len(starts))],
        "start_jd_utc": starts.jd, "end_jd_utc": starts.jd + 1.0 / 86400.0,
        "observatory_code": args.obs, "center_ra_deg": 0.0, "center_dec_deg": 0.0, "radius_deg": 180.0,
    })
    grid = build_epoch_grid(ephem, index)

    rows = []
    for _, record in sample.iterrows():
        record = record.to_dict()
        states, phi, cov = propagate_states(ephem, settings, record, grid.t_rel)
        ours = observe_object(grid, settings, record, states, phi, cov, range(len(starts)))
        jpl = Horizons(id=horizons_id(record["designation"]), id_type="smallbody",
                       location=args.obs, epochs=list(starts.jd)).ephemerides(
                           quantities="1,9,19,20,24,37", extra_precision=True)
        h_jpl = float(jpl["H"][0]) if "H" in jpl.colnames else np.nan
        for k, mine in enumerate(ours):
            d_east = (((mine["RA"] - jpl["RA"][k]+180)%360)-180) * np.cos(np.radians(jpl["DEC"][k])) * 3600.0
            d_north = (mine["DEC"] - jpl["DEC"][k]) * 3600.0
            along, across = along_across(d_east, d_north, mine["LOV_PA"])
            rows.append({
                "object": record["designation"], "epoch": starts[k].isot,
                "d_east_arcsec": d_east, "d_north_arcsec": d_north,
                "along/SMAA": along / mine["SMAA_3sigma"],
                "across/SMIA": across / max(mine["SMIA_3sigma"], 1e-6),
                "axis_ratio": mine["SMAA_3sigma"] / max(mine["SMIA_3sigma"], 1e-6),
                "dPA_deg": (mine["LOV_PA"] - (90.0 - float(jpl["Theta_3sigma"][k])) + 90.0) % 180.0 - 90.0,
                "SMAA_ours": mine["SMAA_3sigma"], "SMAA_jpl": float(jpl["SMAA_3sigma"][k]),
                "SMIA_ours": mine["SMIA_3sigma"], "SMIA_jpl": float(jpl["SMIA_3sigma"][k]),
                "PA_ours": mine["LOV_PA"], "Theta_jpl": float(jpl["Theta_3sigma"][k]),
                "dV_ours_minus_jpl": mine["V"] - float(jpl["V"][k]),
                "H_ours": mine["H"], "H_jpl": h_jpl,
                "dV_same_H": mine["V"] - float(jpl["V"][k]) - (mine["H"] - h_jpl),
                "r_ours": mine["r_helio"], "r_jpl": float(jpl["r"][k]),
                "delta_ours": mine["delta"], "delta_jpl": float(jpl["delta"][k]),
                "phase_ours": mine["phase_angle"], "phase_jpl": float(jpl["alpha"][k]),
            })
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    offset = np.hypot(table["d_east_arcsec"], table["d_north_arcsec"])
    elongated = table["axis_ratio"] > 3
    print(f"\nmedian |offset| = {np.median(offset):.3g} arcsec; "
          f"|along/SMAA| <= 1 for {(table['along/SMAA'].abs() <= 1).mean():.2f} of rows "
          f"(max {table['along/SMAA'].abs().max():.2f}); "
          f"median |dPA| (axis ratio > 3) = {table.loc[elongated, 'dPA_deg'].abs().median():.2f} deg")
    print(f"median dV = {np.median(table['dV_ours_minus_jpl']):.3f} mag; "
          f"after removing the H difference: median {np.nanmedian(table['dV_same_H']):.3f}, "
          f"max |.| {np.nanmax(np.abs(table['dV_same_H'])):.3f} mag")
    if np.isnan(table["H_jpl"]).all():
        print("WARNING: Horizons returned no H column; dV_same_H is not available.")


if __name__ == "__main__":
    main()
