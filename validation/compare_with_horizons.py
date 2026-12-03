"""Compare J-POD/ASSIST ephemerides with JPL Horizons (requires network and
`pip install -e .[validation]`).

    python validation/compare_with_horizons.py CATALOG [--n 25] [--obs Z32]
        [--epochs 2016-03-10T21:00 2019-11-02T03:30] [--seed 1] [--out cmp.csv]

For a random sample of catalog objects and the given UTC epochs, it prints and
saves:
* the offset (ours - Horizons) in arcsec, and the same offset in units of our
  3-sigma ellipse (metric <= 1: inside the ellipse);
* Horizons' 3-sigma ellipse (quantity 37) beside ours;
* V (ours) - APmag (Horizons, quantity 9), and r, Delta and the phase angle.

Horizons uses JPL's orbit solution and NEOCC's differs, so offsets that are
small compared with the ellipses are expected; they are not errors. Large
offsets (metric >> 1) with matching ellipses point at a problem.
"""

import argparse
import re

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


def ellipse_metric(d_east, d_north, smaa, smia, pa_deg):
    """((along/SMAA)^2 + (across/SMIA)^2); <= 1 means inside the 3-sigma ellipse."""
    pa = np.radians(pa_deg)
    along = d_north * np.cos(pa) + d_east * np.sin(pa)
    across = -d_north * np.sin(pa) + d_east * np.cos(pa)
    return (along / smaa) ** 2 + (across / smia) ** 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--obs", default="Z32")
    parser.add_argument("--epochs", nargs="+",
                        default=["2016-03-10T21:00:00", "2019-11-02T03:30:00", "2024-08-15T23:45:00"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="horizons_comparison.csv")
    args = parser.parse_args()

    catalog = pd.read_parquet(args.catalog)
    sample = catalog.sample(min(args.n, len(catalog)), random_state=args.seed)
    settings = default_settings()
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
        for k, mine in enumerate(ours):
            d_east = (mine["RA"] - jpl["RA"][k]) * np.cos(np.radians(jpl["DEC"][k])) * 3600.0
            d_north = (mine["DEC"] - jpl["DEC"][k]) * 3600.0
            rows.append({
                "object": record["designation"], "epoch": starts[k].isot,
                "d_east_arcsec": d_east, "d_north_arcsec": d_north,
                "metric_ours": ellipse_metric(d_east, d_north, mine["SMAA_3sigma"],
                                              max(mine["SMIA_3sigma"], 1e-6), mine["LOV_PA"]),
                "SMAA_ours": mine["SMAA_3sigma"], "SMAA_jpl": float(jpl["SMAA_3sigma"][k]),
                "SMIA_ours": mine["SMIA_3sigma"], "SMIA_jpl": float(jpl["SMIA_3sigma"][k]),
                "PA_ours": mine["LOV_PA"], "Theta_jpl": float(jpl["Theta_3sigma"][k]),
                "dV_ours_minus_jpl": mine["V"] - float(jpl["V"][k]),
                "r_ours": mine["r_helio"], "r_jpl": float(jpl["r"][k]),
                "delta_ours": mine["delta"], "delta_jpl": float(jpl["delta"][k]),
                "phase_ours": mine["phase_angle"], "phase_jpl": float(jpl["alpha"][k]),
            })
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    offset = np.hypot(table["d_east_arcsec"], table["d_north_arcsec"])
    print(f"\nmedian |offset| = {np.median(offset):.3g} arcsec; "
          f"fraction inside our 3-sigma ellipse = {(table['metric_ours'] <= 1).mean():.2f}; "
          f"median dV = {np.median(table['dV_ours_minus_jpl']):.3f} mag")


if __name__ == "__main__":
    main()
