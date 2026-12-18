"""Find out why one object propagates slowly (or times out) in j-pod-propagate.

    python validation/diagnose_object.py --catalog catalog/nea_catalog.parquet \\
        --image-index ephemerides/nea_ephemerides_images.parquet --designation 2023BU \\
        [--variants default no-variations adaptive1 no-earth-harmonics no-gr] \\
        [--max-seconds 300] [--chunk-days 1]

For each variant the object is integrated from its catalog epoch to the
earliest and latest image epochs in chunks of --chunk-days, exactly as in
j-pod-propagate except for the variant's change. Every chunk records the
integrator steps, the last step size, the distance from the Earth and the
Sun, and the size of the state-transition matrix. The script prints the
chunks where the steps pile up, and the total time and steps per variant.
A variant stops after --max-seconds and reports how far it got.

Variants:
  default             as j-pod-propagate (config: forces, IAS15 mode, 6-7 variational particles)
  no-variations       without variational particles (no covariance)
  adaptive1           IAS15 adaptive_mode = 1 (ASSIST's own default; slow in Earth encounters)
  no-earth-harmonics  without Earth J2-J4
  no-gr               without general relativity
"""

import argparse
import time
import dataclasses

import assist
import numpy as np
import pandas as pd
import rebound
from astropy.time import Time

from jpod.config import ASSIST_FORCES, ASTEROID_EPHEMERIS, PLANET_EPHEMERIS
from jpod.propagator import assist_propagation as ap

AU_KM = 1.495978707e8


def build(variant, ephem, settings, record):
    t0, state_bary, _, nd = ap._initial_conditions(record, ephem)
    if variant == "no-variations":
        # same as ap._new_simulation, without the variational particles
        sim = rebound.Simulation()
        sim.t = t0
        sim.add(x=state_bary[0], y=state_bary[1], z=state_bary[2],
                vx=state_bary[3], vy=state_bary[4], vz=state_bary[5])
        extras = assist.Extras(sim, ephem)
        sim.ri_ias15.adaptive_mode = settings.ias15_adaptive_mode
        sim.ri_ias15.epsilon = settings.ias15_epsilon
        extras.forces = list(settings.forces)
        extras.gr_eih_sources = settings.gr_eih_sources
        for name, value in settings.nongrav_g:
            setattr(extras, name, value)
        if float(record["A2_au_d2"]) != 0.0:
            extras.particle_params = np.array([0.0, float(record["A2_au_d2"]), 0.0])
    else:
        sim, extras = ap._new_simulation(ephem, settings, t0, state_bary, record, nd)
    if variant == "adaptive1":
        sim.ri_ias15.adaptive_mode = 1
    return sim, extras, t0


def run_variant(variant, ephem, base_settings, record, t_targets, chunk_days, max_seconds):
    forces = tuple(base_settings.forces)
    if variant == "no-earth-harmonics":
        forces = tuple(f for f in forces if f != "EARTH_HARMONICS")
    if variant == "no-gr":
        forces = tuple(f for f in forces if not f.startswith("GR"))
    base = base_settings
    if variant.startswith("eps"):
        base = dataclasses.replace(base_settings, ias15_epsilon = float(variant[3:]))
    forces = tuple(base.forces)
    settings = ap.PropagationSettings(**{**base_settings.__dict__, "forces": forces})
    chunks, started, stopped = [], time.perf_counter(), None
    total_steps = 0
    for target in t_targets:  # earliest image epoch (backward), latest (forward)
        sim, extras, t0 = build(variant, ephem, settings, record)
        if target == t0:
            continue
        direction = np.sign(target - t0)
        edges = np.arange(t0, target, direction * chunk_days)[1:].tolist() + [target]
        steps_before = sim.steps_done
        for t in edges:
            chunk_start = time.perf_counter()
            sim.integrate(t, exact_finish_time=1)
            steps = sim.steps_done - steps_before
            steps_before = sim.steps_done
            total_steps += steps
            p = sim.particles[0]
            earth = ephem.get_particle("earth", sim.t)
            sun = ephem.get_particle("sun", sim.t)
            phi_max = max((abs(v) for k in range(1, sim.N) for v in (*sim.particles[k].xyz, *sim.particles[k].vxyz)), default=0.0)
            chunks.append({
                "date_tdb": Time(sim.t + ephem.jd_ref, format="jd", scale="tdb").iso[:16],
                "steps": steps, "chunk_s": time.perf_counter() - chunk_start,
                "last_dt_s": abs(sim.dt_last_done) * 86400.0,
                "earth_km": np.linalg.norm(np.array(p.xyz) - np.array(earth.xyz)) * AU_KM,
                "sun_au": np.linalg.norm(np.array(p.xyz) - np.array(sun.xyz)),
                "max_phi": phi_max,
            })
            if time.perf_counter() - started > max_seconds:
                stopped = chunks[-1]["date_tdb"]
                break
        if stopped:
            break
    table = pd.DataFrame(chunks)
    seconds = time.perf_counter() - started
    print(f"\n=== {variant}: {seconds:.1f} s, {total_steps} steps"
          + (f"  -- STOPPED after {max_seconds} s at {stopped}" if stopped else "  -- completed"))
    if len(table):
        print(f"    closest approach to the Earth among chunk ends: {table.earth_km.min():,.0f} km "
              f"({table.loc[table.earth_km.idxmin(), 'date_tdb']}); min distance to the Sun "
              f"{table.sun_au.min():.3f} au; max |Phi| {table.max_phi.max():.2e}")
        print("    chunks with the most steps:")
        print(table.sort_values("steps", ascending=False).head(10).to_string(
            index=False, float_format=lambda v: f"{v:.4g}"))
    return seconds, total_steps, stopped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--image-index", required=True, help="<dataset>_images.parquet (for the epoch range)")
    parser.add_argument("--designation", required=True)
    parser.add_argument("--variants", nargs="+", default=["default", "no-variations", "adaptive1",
                                                         "no-earth-harmonics", "no-gr"])
    parser.add_argument("--max-seconds", type=float, default=300.0, help="per variant")
    parser.add_argument("--chunk-days", type=float, default=1.0)
    parser.add_argument("--planets", default=str(PLANET_EPHEMERIS))
    parser.add_argument("--asteroids", default=str(ASTEROID_EPHEMERIS))
    parser.add_argument("--no-asteroid-perturbers", action="store_true", help="testing only")
    args = parser.parse_args()

    catalog = pd.read_parquet(args.catalog)
    match = catalog[catalog["designation"] == args.designation]
    if len(match) != 1:
        raise SystemExit(f"{args.designation}: {len(match)} matches in the catalog")
    record = match.iloc[0].to_dict()
    if args.no_asteroid_perturbers:
        settings = ap.default_settings(args.planets, None, tuple(f for f in ASSIST_FORCES if f != "ASTEROIDS"))
    else:
        settings = ap.default_settings(args.planets, args.asteroids)
    ephem = ap.make_ephem(settings)

    index = pd.read_parquet(args.image_index)
    t_first = Time(index["start_jd_utc"].min(), format="jd", scale="utc").tdb.jd - ephem.jd_ref
    t_last = Time(index["end_jd_utc"].max(), format="jd", scale="utc").tdb.jd - ephem.jd_ref
    t0 = Time(record["epoch_mjd_tt"], format="mjd", scale="tt").tdb.jd - ephem.jd_ref
    print(f"{args.designation}: epoch MJD {record['epoch_mjd_tt']} TT, orbit type {record['orbit_type']}, "
          f"H {record['H']}, A2 {record['A2_au_d2']:.3g} au/d^2, covariance {6 + int(record['n_fitted'])}x{6 + int(record['n_fitted'])}")
    print(f"images from {Time(t_first + ephem.jd_ref, format='jd', scale='tdb').iso[:10]} "
          f"to {Time(t_last + ephem.jd_ref, format='jd', scale='tdb').iso[:10]}")

    summary = []
    for variant in args.variants:
        seconds, steps, stopped = run_variant(variant, ephem, settings, record,
                                              [min(t_first, t0), max(t_last, t0)],
                                              args.chunk_days, args.max_seconds)
        summary.append((variant, seconds, steps, stopped or "completed"))
    print("\n=== summary")
    for variant, seconds, steps, status in summary:
        print(f"  {variant:20s} {seconds:8.1f} s  {steps:10d} steps  {status}")


if __name__ == "__main__":
    main()
