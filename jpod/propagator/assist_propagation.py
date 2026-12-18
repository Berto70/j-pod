"""Propagate every catalog NEA once to every image epoch with ASSIST.

For each object a single ASSIST (REBOUND + JPL ephemerides) simulation is
started at the catalog epoch, with first-order variational particles (one per
state component, plus one for a fitted Yarkovsky A2). Each simulation
integrates toward earlier epochs and, in a second simulation, toward later
ones. IAS15 dense output (`integrate_or_interpolate`) gives the state and the
state-transition matrix Phi at every image start and end.

Per image the steps are:
1. a vectorized coarse cut: is the start or end direction within image radius +
   MARGIN + 3-sigma semi-major axis of the image center?
2. for the objects that pass: astrometric positions, rates, the 3-sigma sky
   ellipse at the exposure start (linear covariance P = Phi P0 Phi^T), all
   from `ephemeris.compute_sky_observables`; and the predicted V from
   H, G and the light-time-corrected geometry at the exposure start.

Frames: catalog states are heliocentric ecliptic J2000 [au, au/d] at TT epochs.
ASSIST works in barycentric equatorial ICRF [au, au/d] with time in TDB days
from ephem.jd_ref.
"""

import argparse
import json
import os
import platform
import sys
import time
import math
from concurrent.futures import TimeoutError as FutureTimeoutError, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import assist
import astropy
import astropy.units as u
import numpy as np
import pandas as pd
import rebound
from astropy.time import Time
from pebble import ProcessExpired, ProcessPool

from .. import __version__
from ..catalog.build import STATE_COLUMNS
from ..config import (
    ASSIST_FORCES,
    ASSIST_GR_EIH_SOURCES,
    ASTEROID_EPHEMERIS,
    ELLIPSE_NSIGMA,
    IAS15_ADAPTIVE_MODE,
    IAS15_EPSILON,
    MARGIN,
    MAX_SMAA_3SIGMA_DEG,
    OBJECT_TIMEOUT_S,
    SLOW_OBJECT_S,
    NONGRAV_G_PARAMS,
    OBSERVATORY_FALLBACK,
    PLANET_EPHEMERIS,
)
from .ephemeris import (
    C_AU_PER_YR,
    DAYS_PER_YEAR,
    R_ECL2ICRS,
    R_ICRS2ECL,
    compute_sky_observables,
    observer_states_barycentric_icrs,
    sun_states_barycentric_icrs,
)
from .image_index import find_fits_files, index_images, load_image_index
from .magnitude import hg_apparent_magnitude, photometric_geometry

C_AU_PER_DAY = C_AU_PER_YR / DAYS_PER_YEAR
LOCAL_ORBIT_SOURCE = "NEOCC orbit + ASSIST"
_ROT6_ECL2ICRS = np.kron(np.eye(2), R_ECL2ICRS)  # block-diag(R, R) for (r, v)


@dataclass(frozen=True)
class PropagationSettings:
    planets_path: str
    asteroids_path: str | None   # None only for tests: asteroid perturbers off
    forces: tuple[str, ...]
    gr_eih_sources: int
    nongrav_g: tuple[tuple[str, float], ...]
    margin_deg: float
    ellipse_nsigma: float
    max_smaa_deg: float | None   # None: keep pairs whatever the ellipse size
    ias15_adaptive_mode: int     # set after assist.Extras(), which resets it to 1
    ias15_epsilon: float 

@dataclass(frozen=True)
class EpochGrid:
    """All epochs at which states are needed, and the images that use them."""
    t_rel: np.ndarray           # (n_t,) unique TDB days from ephem.jd_ref, sorted
    sun_pos: np.ndarray         # (n_t, 3) barycentric ICRS [au]
    sun_vel: np.ndarray         # (n_t, 3) [au/d]
    images: np.ndarray          # (n_img,) image names
    start_index: np.ndarray     # (n_img,) index into t_rel of the exposure start
    end_index: np.ndarray       # (n_img,) index of the exposure end
    obs_pos_start: np.ndarray   # (n_img, 3) barycentric ICRS observer [au]
    obs_vel_start: np.ndarray   # (n_img, 3) [au/d]
    obs_pos_end: np.ndarray
    obs_vel_end: np.ndarray
    center_unit: np.ndarray     # (n_img, 3) ICRS unit vector of the image center
    radius_deg: np.ndarray      # (n_img,) center-to-corner radius


# ---------------------------------------------------------------------------
# Setup shared by all objects
# ---------------------------------------------------------------------------

def make_ephem(settings: PropagationSettings):
    planets = Path(settings.planets_path)
    if not planets.is_file():
        raise FileNotFoundError(
            f"Planetary ephemeris not found: {planets}. Download "
            "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440.bsp "
            "to jpod/propagator/de440.bsp, or pass --planets PATH."
        )
    if settings.asteroids_path is None:
        if "ASTEROIDS" in settings.forces:
            raise ValueError("ASTEROIDS force requested but no asteroid ephemeris given")
        return assist.Ephem(str(planets))
    asteroids = Path(settings.asteroids_path)
    if not asteroids.is_file():
        raise FileNotFoundError(
            f"Asteroid ephemeris not found: {asteroids}. Download "
            "https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp"
        )
    return assist.Ephem(str(planets), str(asteroids))


def build_epoch_grid(ephem, image_index: pd.DataFrame) -> EpochGrid:
    start = Time(image_index["start_jd_utc"].to_numpy(), format="jd", scale="utc")
    end = Time(image_index["end_jd_utc"].to_numpy(), format="jd", scale="utc")
    start_rel = start.tdb.jd - ephem.jd_ref
    end_rel = end.tdb.jd - ephem.jd_ref
    # Unique times; rounding to 1e-9 d (86 us) only merges identical header times.
    all_rel = np.concatenate([start_rel, end_rel])
    t_rel, inverse = np.unique(np.round(all_rel, 9), return_inverse=True)
    n_img = len(image_index)
    start_index, end_index = inverse[:n_img], inverse[n_img:]
    times_tdb = Time(t_rel + ephem.jd_ref, format="jd", scale="tdb")
    sun_pos, sun_vel = sun_states_barycentric_icrs(ephem, times_tdb)

    obs_pos_start = np.empty((n_img, 3)); obs_vel_start = np.empty((n_img, 3))
    obs_pos_end = np.empty((n_img, 3)); obs_vel_end = np.empty((n_img, 3))
    for code, rows in image_index.groupby("observatory_code").indices.items():
        obs_pos_start[rows], obs_vel_start[rows] = observer_states_barycentric_icrs(ephem, start[rows], code)
        obs_pos_end[rows], obs_vel_end[rows] = observer_states_barycentric_icrs(ephem, end[rows], code)

    ra = np.radians(image_index["center_ra_deg"].to_numpy())
    dec = np.radians(image_index["center_dec_deg"].to_numpy())
    center_unit = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)
    return EpochGrid(
        t_rel=t_rel, sun_pos=sun_pos, sun_vel=sun_vel,
        images=image_index["image"].to_numpy(),
        start_index=start_index, end_index=end_index,
        obs_pos_start=obs_pos_start, obs_vel_start=obs_vel_start,
        obs_pos_end=obs_pos_end, obs_vel_end=obs_vel_end,
        center_unit=center_unit, radius_deg=image_index["radius_deg"].to_numpy(),
    )


# ---------------------------------------------------------------------------
# One object
# ---------------------------------------------------------------------------

def _initial_conditions(record, ephem):
    """Barycentric ICRS initial state, its covariance, and t0 (TDB days)."""
    t0 = Time(record["epoch_mjd_tt"], format="mjd", scale="tt").tdb.jd - ephem.jd_ref
    state_ecl = np.array([record[c] for c in STATE_COLUMNS], dtype=float)
    state_icrs = _ROT6_ECL2ICRS @ state_ecl
    sun = ephem.get_particle("sun", float(t0))
    state_bary = state_icrs + np.array([*sun.xyz, *sun.vxyz])

    nd = 6 + int(record["n_fitted"])
    covariance = np.asarray(record["covariance"], dtype=float).reshape(nd, nd)
    rotation = np.eye(nd)
    rotation[:6, :6] = _ROT6_ECL2ICRS  # the Sun offset is exact: it adds no covariance
    covariance_icrs = rotation @ covariance @ rotation.T
    return float(t0), state_bary, covariance_icrs, nd


def _new_simulation(ephem, settings, t0, state_bary, record, nd):
    sim = rebound.Simulation()
    sim.t = t0
    sim.add(x=state_bary[0], y=state_bary[1], z=state_bary[2],
            vx=state_bary[3], vy=state_bary[4], vz=state_bary[5])
    for component in STATE_COLUMNS:
        variation = sim.add_variation(testparticle=0)
        setattr(variation.particles[0], component, 1.0)
    n_param_variations = nd - 6
    for _ in range(n_param_variations):
        sim.add_variation(testparticle=0)  # zero initial state; driven by dA2 = 1

    extras = assist.Extras(sim, ephem)
    sim.ri_ias15.adaptive_mode = settings.ias15_adaptive_mode  # after Extras(): it resets the mode
    sim.ri_ias15.epsilon = settings.ias15_epsilon
    if not math.isclose(sim.ri_ias15.epsilon, settings.ias15_epsilon, rel_tol=1e-12):
        raise RuntimeError("IAS15 epsilon was not applied")
    _MODE_NAMES = {1: "global", 2: "prs23"}
    if str(sim.ri_ias15.adaptive_mode).lower().split(".")[-1] != _MODE_NAMES[settings.ias15_adaptive_mode]:
        raise RuntimeError(f"IAS15 mode not applied: read back {sim.ri_ias15.adaptive_mode}")
    extras.forces = list(settings.forces)
    extras.gr_eih_sources = settings.gr_eih_sources
    for name, value in settings.nongrav_g:
        setattr(extras, name, value)

    a2 = float(record["A2_au_d2"])
    if a2 != 0.0 or n_param_variations:
        if "NON_GRAVITATIONAL" not in settings.forces:
            raise ValueError(f"{record['designation']}: has A2 but NON_GRAVITATIONAL force is off")
        # 3 parameters (A1, A2, A3) per particle: the real one, then each variation.
        params = np.zeros(3 * (1 + 6 + n_param_variations))
        params[1] = a2
        for k in range(n_param_variations):
            params[3 * (1 + 6 + k) + 1] = 1.0  # d(state)/d(A2) in au/d^2
        extras.particle_params = params
    return sim, extras


def _interpolate_to(sim, extras, t):
    extras.integrate_or_interpolate(t)
    # ASSIST prints, but does not raise, on these failures: check them here.
    if sim._status > 0:  # REB_STATUS_* > 0 are errors (rebound.h)
        raise RuntimeError(f"ASSIST/REBOUND stopped with status {sim._status} at t={t}")
    if sim.t != t:
        h = 1.0 - (sim.t - t) / sim.dt_last_done
        if not (0.0 <= h < 1.0):
            raise RuntimeError(f"ASSIST could not interpolate to t={t} (h={h})")


def propagate_states(ephem, settings, record, t_rel):
    """Barycentric ICRS states (n_t, 6) and Phi (n_t, 6, nd) at the sorted times t_rel."""
    t0, state_bary, covariance_icrs, nd = _initial_conditions(record, ephem)
    n_t = len(t_rel)
    states = np.empty((n_t, 6))
    phi = np.empty((n_t, 6, nd))
    buffer = np.empty((1 + nd, 6))
    param_scale = float(record["A2_param_scale"])

    backward = np.flatnonzero(t_rel < t0)[::-1]   # integrate from t0 toward the past
    forward = np.flatnonzero(t_rel >= t0)
    for indices in (backward, forward):
        if indices.size == 0:
            continue
        sim, extras = _new_simulation(ephem, settings, t0, state_bary, record, nd)
        for k in indices:
            _interpolate_to(sim, extras, float(t_rel[k]))
            # serialize_particle_data skips variational particles: read them one by one.
            particles = sim.particles
            for row in range(1 + nd):
                particle = particles[row]
                buffer[row, :3] = particle.xyz
                buffer[row, 3:] = particle.vxyz
            states[k] = buffer[0]
            phi[k] = buffer[1:].T  # column j = d(state)/d(initial parameter j)
        phi[indices, :, 6:] *= param_scale  # per unit of the covariance's A2 (file units)
        del extras, sim
    return states, phi, covariance_icrs


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _light_time_direction(r_ast, v_ast, r_obs):
    """Light-time-corrected topocentric vector (vectorized; same iteration as
    compute_sky_observables, linear in the velocity)."""
    tau = np.zeros(r_ast.shape[0])
    for _ in range(3):
        rho = r_ast - v_ast * tau[:, None] - r_obs
        tau = np.linalg.norm(rho, axis=1) / C_AU_PER_DAY
    return r_ast - v_ast * tau[:, None] - r_obs


def coarse_cut(grid, states, phi, covariance_icrs, settings):
    """Images the object may overlap: (kept indices, 3-sigma SMAA [deg] of the
    candidate pairs dropped because their ellipse exceeds settings.max_smaa_deg)."""
    s, e = grid.start_index, grid.end_index
    rho_start = _light_time_direction(states[s, :3], states[s, 3:], grid.obs_pos_start)
    rho_end = _light_time_direction(states[e, :3], states[e, 3:], grid.obs_pos_end)
    delta = np.linalg.norm(rho_start, axis=1)
    d_start, d_end = rho_start / delta[:, None], _unit(rho_end)

    # Largest eigenvalue of the position covariance projected on the sky at the start.
    phi_r = phi[s, :3, :]
    p_rr = phi_r @ covariance_icrs @ np.transpose(phi_r, (0, 2, 1))
    projector = np.eye(3)[None] - d_start[:, :, None] * d_start[:, None, :]
    p_sky = projector @ p_rr @ projector / delta[:, None, None] ** 2
    lambda_max = np.linalg.eigvalsh(0.5 * (p_sky + np.transpose(p_sky, (0, 2, 1))))[:, -1]
    smaa_deg = settings.ellipse_nsigma * np.degrees(np.sqrt(np.maximum(lambda_max, 0.0)))

    limit = np.radians(grid.radius_deg + settings.margin_deg + smaa_deg)
    cos_start = np.sum(d_start * grid.center_unit, axis=1)
    cos_end = np.sum(d_end * grid.center_unit, axis=1)
    candidate = (cos_start >= np.cos(np.minimum(limit, np.pi))) | (cos_end >= np.cos(np.minimum(limit, np.pi)))
    if settings.max_smaa_deg is None:
        return np.flatnonzero(candidate), np.empty(0)
    unconstrained = candidate & (smaa_deg > settings.max_smaa_deg)
    return np.flatnonzero(candidate & ~unconstrained), smaa_deg[unconstrained]


def _helio_ecliptic(pos_bary, vel_bary_au_d, sun_pos, sun_vel):
    """Heliocentric ecliptic position [au] and velocity [au/yr] (inputs of
    compute_sky_observables)."""
    return (R_ICRS2ECL @ (pos_bary - sun_pos),
            R_ICRS2ECL @ (vel_bary_au_d - sun_vel) * DAYS_PER_YEAR)


# Relative size of negative eigenvalues of the initial covariance accepted as
# round-off (the catalog builder applies the same bound) and clipped to zero.
_COV_ROUNDOFF = 1e-10


def covariance_sqrt(covariance):
    """S with S S^T = covariance, from its eigen-decomposition.

    Recently discovered NEAs have covariances whose eigenvalues span ~14 orders
    of magnitude, so round-off in the file values and the Kepler->Cartesian
    Jacobian can leave the smallest one slightly negative. Those are clipped to
    zero (within _COV_ROUNDOFF of the largest); anything more negative raises.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
    scale = np.max(np.abs(eigenvalues))
    if eigenvalues[0] < -_COV_ROUNDOFF * scale:
        raise ValueError(
            f"initial covariance is not positive semidefinite (min eigenvalue "
            f"{eigenvalues[0]:.3e}, max {scale:.3e})")
    return eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))


def observe_object(grid, settings, record, states, phi, covariance_icrs, image_indices):
    rows = []
    sqrt_cov0 = covariance_sqrt(covariance_icrs)
    for j in image_indices:
        s, e = grid.start_index[j], grid.end_index[j]
        # Linear covariance at the exposure start, as a square-root factor:
        # P_rr(t) = (Phi_r S0)(Phi_r S0)^T, positive semidefinite by construction.
        sqrt_rr_ecl = R_ICRS2ECL @ (phi[s][:3] @ sqrt_cov0)
        r_ast, v_ast = _helio_ecliptic(states[s, :3], states[s, 3:], grid.sun_pos[s], grid.sun_vel[s])
        r_obs, v_obs = _helio_ecliptic(grid.obs_pos_start[j], grid.obs_vel_start[j], grid.sun_pos[s], grid.sun_vel[s])
        start = compute_sky_observables(r_ast, v_ast, r_obs, v_obs, position_cov_sqrt_ecl=sqrt_rr_ecl)
        r_ast_e, v_ast_e = _helio_ecliptic(states[e, :3], states[e, 3:], grid.sun_pos[e], grid.sun_vel[e])
        r_obs_e, v_obs_e = _helio_ecliptic(grid.obs_pos_end[j], grid.obs_vel_end[j], grid.sun_pos[e], grid.sun_vel[e])
        end = compute_sky_observables(r_ast_e, v_ast_e, r_obs_e, v_obs_e)

        # Photometric geometry with the asteroid at light-emission time (start).
        r_emit = r_ast - v_ast * start["light_time_yr"]
        r_helio, delta, phase = photometric_geometry(r_emit, r_obs)
        v_mag = hg_apparent_magnitude(record["H"], record["G"], r_helio, delta, phase)
        rows.append(
            {
                "image": grid.images[j],
                "designation": record["designation"],
                "orbit_type": record["orbit_type"],
                "pha": record["pha"],
                "RA": start["ra"], "DEC": start["dec"],
                "RA_end": end["ra"], "DEC_end": end["dec"],
                "RA_cosdec_rate": start["ra_cosdec_rate"],
                "DEC_rate": start["dec_rate"],
                "sky_speed": start["sky_speed"],
                "SMAA_3sigma": start["smaa_3sigma"],
                "SMIA_3sigma": start["smia_3sigma"],
                "LOV_PA": start["lov_pa"],
                "H": record["H"], "G": record["G"],
                "V": float(v_mag),
                "r_helio": float(r_helio), "delta": float(delta), "phase_angle": float(phase),
                "A2_au_d2": record["A2_au_d2"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Many objects, in parallel
# ---------------------------------------------------------------------------

_WORKER = {}


def _init_worker(settings, grid):
    _WORKER["settings"] = settings
    _WORKER["grid"] = grid
    _WORKER["ephem"] = make_ephem(settings)


OUTPUT_COLUMNS = ["image", "designation", "orbit_type", "pha", "RA", "DEC", "RA_end", "DEC_end",
                  "RA_cosdec_rate", "DEC_rate", "sky_speed", "SMAA_3sigma", "SMIA_3sigma",
                  "LOV_PA", "H", "G", "V", "r_helio", "delta", "phase_angle", "A2_au_d2"]


def _process_object(record):
    """Rows of one object as columns (compact to send back), and a summary."""
    settings, grid, ephem = _WORKER["settings"], _WORKER["grid"], _WORKER["ephem"]
    started = time.perf_counter()
    states, phi, covariance_icrs = propagate_states(ephem, settings, record, grid.t_rel)
    images, dropped_smaa_deg = coarse_cut(grid, states, phi, covariance_icrs, settings)
    rows = observe_object(grid, settings, record, states, phi, covariance_icrs, images)
    columns = {name: np.array([row[name] for row in rows]) for name in OUTPUT_COLUMNS}
    summary = {
        "designation": record["designation"],
        "seconds": time.perf_counter() - started,
        "n_unconstrained_pairs": int(dropped_smaa_deg.size),
        "unconstrained_smaa_min_deg": float(dropped_smaa_deg.min()) if dropped_smaa_deg.size else np.nan,
        "unconstrained_smaa_max_deg": float(dropped_smaa_deg.max()) if dropped_smaa_deg.size else np.nan,
    }
    return columns, summary


def run_propagation(catalog, image_index, settings, n_workers, object_timeout_s):
    """Propagate every object; returns (dataset, failures, unconstrained, seconds).

    Each object runs under a wall-clock limit: a worker still busy after
    object_timeout_s (e.g. an integration through an Earth impact) is stopped
    and replaced, and the object is reported as failed, by name.
    """
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    ephem = make_ephem(settings)
    grid = build_epoch_grid(ephem, image_index)
    del ephem
    records = catalog.to_dict("records")
    parts, failures, unconstrained = [], [], []
    n_pairs = 0
    started = time.perf_counter()
    context = get_context("spawn")  # ASSIST ephemerides hold C pointers: one per process
    with ProcessPool(max_workers=n_workers, context=context, initializer=_init_worker,
                     initargs=(settings, grid)) as pool:
        futures = {pool.schedule(_process_object, args=(record,), timeout=object_timeout_s):
                   record["designation"] for record in records}
        for k, future in enumerate(as_completed(futures), start=1):
            designation = futures[future]
            try:
                columns, summary = future.result()
            except FutureTimeoutError:
                failures.append((designation, f"timeout: still running after {object_timeout_s} s"))
                print(f"FAILED {designation}: timeout after {object_timeout_s} s", flush=True)
            except ProcessExpired as exc:
                failures.append((designation, f"worker died (exit code {exc.exitcode})"))
                print(f"FAILED {designation}: worker died (exit code {exc.exitcode})", flush=True)
            except Exception as exc:  # recorded per object; the run is marked incomplete
                failures.append((designation, f"{type(exc).__name__}: {exc}"))
                print(f"FAILED {designation}: {type(exc).__name__}: {exc}", flush=True)
            else:
                if len(columns["image"]):
                    parts.append(columns)
                    n_pairs += len(columns["image"])
                if summary["n_unconstrained_pairs"]:
                    unconstrained.append(summary)
                if summary["seconds"] > SLOW_OBJECT_S:
                    print(f"  slow object {designation}: {summary['seconds']:.0f} s", flush=True)
            if k % 500 == 0 or k == len(records):
                elapsed = time.perf_counter() - started
                print(f"  {k}/{len(records)} objects done, {n_pairs} object-image pairs, "
                      f"{len(unconstrained)} objects with unconstrained pairs, "
                      f"{len(failures)} failed, {elapsed / 60:.1f} min", flush=True)
    if parts:
        dataset = pd.DataFrame({name: np.concatenate([part[name] for part in parts])
                                for name in OUTPUT_COLUMNS})
        # Workers finish in any order: sort so that a rerun gives the same file.
        dataset = dataset.sort_values(["image", "designation"], kind="stable", ignore_index=True)
    else:
        dataset = pd.DataFrame(columns=OUTPUT_COLUMNS)
    unconstrained_table = pd.DataFrame(
        unconstrained, columns=["designation", "seconds", "n_unconstrained_pairs",
                                "unconstrained_smaa_min_deg", "unconstrained_smaa_max_deg"])
    return dataset, failures, unconstrained_table, time.perf_counter() - started


def default_settings(planets_path=PLANET_EPHEMERIS, asteroids_path=ASTEROID_EPHEMERIS,
                     forces=ASSIST_FORCES):
    return PropagationSettings(
        planets_path=str(planets_path),
        asteroids_path=None if asteroids_path is None else str(asteroids_path),
        forces=tuple(forces),
        gr_eih_sources=ASSIST_GR_EIH_SOURCES,
        nongrav_g=tuple(NONGRAV_G_PARAMS.items()),
        margin_deg=MARGIN.to_value(u.deg),
        ellipse_nsigma=ELLIPSE_NSIGMA,
        max_smaa_deg=MAX_SMAA_3SIGMA_DEG,
        ias15_adaptive_mode=IAS15_ADAPTIVE_MODE,
        ias15_epsilon=IAS15_EPSILON,
    )


def images_path_for(dataset_path):
    dataset_path = Path(dataset_path)
    return dataset_path.with_name(dataset_path.stem + "_images.parquet")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Propagate the NEA catalog once to every image epoch (ASSIST).")
    parser.add_argument("--catalog", type=Path, required=True, help="Catalog parquet from j-pod-catalog")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="Folder of FITS images (*.fits, *.fz): index their headers")
    source.add_argument("--image-index", type=Path,
                        help="Reuse a saved image index (e.g. an earlier <out>_images.parquet) instead of "
                             "reading the headers; refused if any image or time setting changed")
    parser.add_argument("--out", type=Path, required=True, help="Output ephemeris dataset (.parquet)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("-obs", "--observatory", type=str, default=OBSERVATORY_FALLBACK,
                        help="Observatory code for headers with neither a code nor a known site "
                             f"(default {OBSERVATORY_FALLBACK}); used when indexing with --images")
    parser.add_argument("--planets", type=Path, default=PLANET_EPHEMERIS, help="DE440 .bsp")
    parser.add_argument("--asteroids", type=Path, default=ASTEROID_EPHEMERIS, help="sb441-n16.bsp")
    parser.add_argument("--no-asteroid-perturbers", action="store_true",
                        help="Testing only: run without SB441-N16 (recorded in the dataset metadata)")
    parser.add_argument("--object-timeout", type=float, default=OBJECT_TIMEOUT_S,
                        help=f"Wall-clock limit per object in seconds (default {OBJECT_TIMEOUT_S}); "
                             "objects over it are stopped and listed in <out>.failed.csv")
    parser.add_argument("--limit", type=int, default=None,
                        help="Propagate only the first N catalog objects (for tests)")
    args = parser.parse_args(argv)

    catalog = pd.read_parquet(args.catalog)
    if args.limit is not None:
        catalog = catalog.iloc[: args.limit]
    if args.image_index is not None:
        image_index = load_image_index(args.image_index)
        print(f"Reusing the image index {args.image_index} ({len(image_index)} images, "
              "files unchanged).", flush=True)
    else:
        fits_files = find_fits_files(args.images)
        if not fits_files:
            raise FileNotFoundError(f"No FITS files in {args.images}")
        print(f"Indexing {len(fits_files)} image headers...", flush=True)
        image_index = index_images(fits_files, args.observatory)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        index_path = images_path_for(args.out)
        image_index.to_parquet(index_path)  # reusable with --image-index if this run stops
        print(f"Saved the image index to {index_path}", flush=True)
    index_settings = dict(image_index.attrs)

    if args.no_asteroid_perturbers:
        settings = default_settings(
            args.planets, None, tuple(f for f in ASSIST_FORCES if f != "ASTEROIDS"))
        print("WARNING: asteroid perturbers are OFF (testing only).")
    else:
        settings = default_settings(args.planets, args.asteroids)
    print(f"Propagating {len(catalog)} objects to {len(image_index)} images "
          f"with {args.workers} workers...", flush=True)
    dataset, failures, unconstrained, seconds = run_propagation(
        catalog, image_index, settings, args.workers, args.object_timeout)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "jpod_version": __version__,
        "assist_version": assist.__version__,
        "rebound_version": rebound.__version__,
        "astropy_version": astropy.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "command": " ".join(sys.argv),
        "catalog": str(args.catalog.resolve()),
        "catalog_attrs": json.dumps(catalog.attrs, default=str),
        "n_objects": len(catalog),
        "n_images": len(image_index),
        "image_index_source": str(args.image_index.resolve()) if args.image_index else "indexed in this run",
        "n_failed": len(failures),
        "object_timeout_s": args.object_timeout,
        "n_objects_with_unconstrained_pairs": len(unconstrained),
        "n_unconstrained_pairs": int(unconstrained["n_unconstrained_pairs"].sum()),
        "settings": json.dumps(asdict(settings)),
        "runtime_s": seconds,
        "uncertainty": "linear STM, ellipse at exposure start",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.attrs = metadata
    dataset.to_parquet(args.out)
    image_index.attrs = {**metadata, **index_settings}  # keep the index settings for reuse
    image_index.to_parquet(images_path_for(args.out))
    print(f"Wrote {len(dataset)} object-image pairs to {args.out} "
          f"({seconds / 60:.1f} min)")
    if len(unconstrained):
        unconstrained_path = args.out.with_suffix(".unconstrained.csv")
        unconstrained.sort_values("designation").to_csv(unconstrained_path, index=False)
        print(f"{len(unconstrained)} objects had {int(unconstrained['n_unconstrained_pairs'].sum())} "
              f"object-image pairs with a 3-sigma semi-major axis > {settings.max_smaa_deg} deg; "
              f"left out of the dataset and listed in {unconstrained_path}")
    if failures:
        failed_path = args.out.with_suffix(".failed.csv")
        (pd.DataFrame(failures, columns=["designation", "error"])
         .sort_values("designation").to_csv(failed_path, index=False))
        print(f"ERROR: {len(failures)} objects failed (see {failed_path}); "
              "the dataset is marked incomplete.")
        sys.exit(1)


if __name__ == "__main__":
    main()
