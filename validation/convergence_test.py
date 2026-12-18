"""Convergence of J-POD ephemerides against a tight reference integration.

    python validation/convergence_test.py --catalog catalog/nea_catalog.parquet \
        --image-index ephemerides/nea_ephemerides_images.parquet \
        --n 3 --designation 1999RB32 \
        --candidates 2:1e-9 2:1e-10 2:1e-12 1:1e-9 --reference 1:1e-12

A configuration is "mode:epsilon" (IAS15 adaptive_mode and epsilon). Candidate
and reference are compared on the same object-image pairs (those selected with
the reference). Results are saved after every object.
"""

import argparse
import dataclasses
import time

import numpy as np
import pandas as pd

from jpod.propagator import assist_propagation as ap
from jpod.propagator.image_index import load_image_index


def run(ephem, grid, record, settings, idx=None):
    started = time.perf_counter()
    states, phi, cov = ap.propagate_states(ephem, settings, record, grid.t_rel)
    if idx is None:
        idx, _ = ap.coarse_cut(grid, states, phi, cov, settings)
    rows = pd.DataFrame(ap.observe_object(grid, settings, record, states, phi, cov, idx))
    return rows, idx, time.perf_counter() - started


def parse(spec, base):
    mode, eps = spec.split(":")
    return dataclasses.replace(base, ias15_adaptive_mode=int(mode), ias15_epsilon=float(eps))


def summarize(df):
    return df.groupby("config").agg(
        n_objects=("designation", "nunique"),
        median=("max_sep_arcsec", "median"),
        p99=("max_sep_arcsec", lambda x: x.quantile(0.99)),
        worst=("max_sep_arcsec", "max"),
        n_over_0p1=("max_sep_arcsec", lambda x: (x > 0.1).sum()),
        worst_dSMAA_rel=("max_rel_dSMAA", "max"),
        worst_dPA_deg=("max_dPA_deg", "max"),
        time_s=("seconds", "sum"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--image-index", required=True)
    parser.add_argument("--n", type=int, default=10, help="random objects")
    parser.add_argument("--designation", nargs="*", default=[], help="objects always included")
    parser.add_argument("--candidates", nargs="+", default=["2:1e-9", "2:1e-10", "2:1e-12", "1:1e-9"])
    parser.add_argument("--reference", default="1:1e-12")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="convergence.csv")
    args = parser.parse_args()

    base = ap.default_settings()
    ephem = ap.make_ephem(base)
    grid = ap.build_epoch_grid(ephem, load_image_index(args.image_index))
    catalog = pd.read_parquet(args.catalog)
    sample = pd.concat([
        catalog[catalog["designation"].isin(args.designation)],
        catalog.sample(min(args.n, len(catalog)), random_state=args.seed),
    ]).drop_duplicates("designation")
    missing = set(args.designation) - set(catalog["designation"])
    if missing:
        raise SystemExit(f"Not in the catalog: {sorted(missing)}")

    ref_settings = parse(args.reference, base)
    results = []
    records = sample.to_dict("records")
    try:
        for k, record in enumerate(records, start=1):
            name = record["designation"]
            try:
                ref, idx, t_ref = run(ephem, grid, record, ref_settings)
                if len(idx) == 0:
                    print(f"[{k}/{len(records)}] {name}: no image overlaps, skipped", flush=True)
                    continue
                for spec in args.candidates:
                    cand, _, seconds = run(ephem, grid, record, parse(spec, base), idx)
                    dra = ((cand.RA - ref.RA + 180) % 360 - 180) * np.cos(np.radians(ref.DEC)) * 3600
                    sep = np.hypot(dra, (cand.DEC - ref.DEC) * 3600)
                    dpa = np.abs((cand.LOV_PA - ref.LOV_PA + 90) % 180 - 90)
                    results.append({
                        "designation": name, "config": spec, "n_pairs": len(idx),
                        "max_sep_arcsec": sep.max(),
                        "max_sep_over_SMAA": (sep / ref.SMAA_3sigma).max(),
                        "max_rel_dSMAA": (np.abs(cand.SMAA_3sigma - ref.SMAA_3sigma) / ref.SMAA_3sigma).max(),
                        "max_dPA_deg": dpa.max(),
                        "seconds": seconds, "seconds_ref": t_ref,
                    })
                pd.DataFrame(results).to_csv(args.out, index=False)
                last = [r for r in results if r["designation"] == name]
                print(f"[{k}/{len(records)}] {name}: ref {t_ref:.0f} s, "
                      + ", ".join(f"{r['config']} {r['max_sep_arcsec']:.3g}\"" for r in last), flush=True)
            except Exception as exc:  # one failing object must not stop the test
                print(f"[{k}/{len(records)}] {name}: FAILED {type(exc).__name__}: {exc}", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted: summarizing what was completed.")

    if not results:
        return
    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print("\n", summarize(df).to_string(float_format=lambda v: f"{v:.4g}"))
    print("\nWorst cases:")
    print(df.sort_values("max_sep_arcsec", ascending=False).head(15).to_string(
        index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()