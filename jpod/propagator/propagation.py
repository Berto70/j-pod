"""N-body propagation of local asteroid orbits and provider-table enrichment."""

from pathlib import Path
import os
from concurrent.futures import ProcessPoolExecutor
import atexit

import numpy as np
import rebound
import astropy.units as u
from astropy.time import Time

from ..providers.schema import DEC_RATE_COLUMN, RA_RATE_COLUMN, RATE_UNIT
from .db_loader import get_asteroid_database
from .ephemeris import (
    ASTEROID_PERTURBER_GM_KM3_S2,
    PLANET_GM_KM3_S2,
    SOLAR_GM_KM3_S2,
    compute_sky_observables,
    get_asteroid_perturber_states_ecliptic,
    get_observer_state_ecliptic,
    get_observer_velocity_barycentric_icrs,
    get_planetary_states_ecliptic,
)


_STATE_COMPONENTS = ("x", "y", "z", "vx", "vy", "vz")
_COVARIANCE_COLUMNS = [
    f"cov_cart_{i}{j}" for i in range(1, 7) for j in range(i, 7)
]
LOCAL_ORBIT_SOURCE = "Local orbit catalog"

_POOL = None  # Global process pool for parallel propagation; initialized on first use.
_POOL_WORKERS = None  # Number of workers in the global process pool; initialized on first use.

def _covariance_from_row(row):
    # Catalog stores the 21 upper-triangle elements of a symmetric 6x6 matrix.
    values = row[_COVARIANCE_COLUMNS].to_numpy(dtype=float)
    if np.isnan(values).all():
        return None
    if not np.isfinite(values).all():
        raise ValueError(
            f"{row.name}: Cartesian covariance is only partially populated"
        )

    upper = np.triu_indices(6)
    covariance = np.zeros((6, 6), dtype=float)
    # Fill the stored triangle, then mirror it without doubling the diagonal.
    covariance[upper] = values
    covariance = covariance + covariance.T - np.diag(np.diag(covariance))
    return covariance


def _new_simulation(epoch_tt, orbit_group, project_root=None):
    # Every particle is initialized at the same catalog epoch in heliocentric AU.
    sim = rebound.Simulation()
    sim.units = ("AU", "yr", "Msun")
    # IAS15 is an adaptive high-accuracy integrator for the non-Keplerian system.
    sim.integrator = "ias15"

    # REBOUND's origin particle is the Sun; its GM is one solar mass in these units.
    planet_states = get_planetary_states_ecliptic(epoch_tt)
    sim.add(m=1.0)
    for body, (position, velocity) in planet_states.items():
        # Planetary GM ratios preserve each body's mass relative to the Sun.
        sim.add(
            m=PLANET_GM_KM3_S2[body] / SOLAR_GM_KM3_S2,
            x=position[0],
            y=position[1],
            z=position[2],
            vx=velocity[0],
            vy=velocity[1],
            vz=velocity[2],
        )

    # Keep the large SPK kernel in the checkout rather than duplicating it in wheels.
    kernel_path = None
    if project_root is not None:
        propagator_dir = Path(project_root) / "jpod" / "propagator"
        for candidate in (
            propagator_dir / "sb441-n16.bsp",
            propagator_dir / "data" / "sb441-n16.bsp",
        ):
            if candidate.is_file():
                kernel_path = candidate
                break
    if kernel_path is None:
        perturber_states = get_asteroid_perturber_states_ecliptic(epoch_tt)
    else:
        perturber_states = get_asteroid_perturber_states_ecliptic(
            epoch_tt, kernel_path=kernel_path
        )
    for body_id, (position, velocity) in perturber_states.items():
        sim.add(
            m=ASTEROID_PERTURBER_GM_KM3_S2[body_id] / SOLAR_GM_KM3_S2,
            x=position[0],
            y=position[1],
            z=position[2],
            vx=velocity[0],
            vy=velocity[1],
            vz=velocity[2],
        )
    sim.N_active = sim.N  # All massive bodies are active; test particles are added below.
    asteroid_indices = {}
    covariances = {}
    # The catalog asteroids are massless test particles: they feel the system,
    # but do not alter the Sun, planets, or massive asteroid trajectories.
    for designation, row in orbit_group.iterrows():
        state = row.loc[list(_STATE_COMPONENTS)].to_numpy(dtype=float)
        if not np.isfinite(state).all():
            raise ValueError(f"{designation}: Cartesian state contains non-finite values")
        # Avoid adding an object twice as both a massive perturber and test body.
        body_id = next(
            (
                body_id
                for body_id in ASTEROID_PERTURBER_GM_KM3_S2
                if designation == str(body_id - 2000000)
            ),
            None,
        )
        if body_id is not None:
            raise ValueError(
                f"{designation}: a local target is also a massive asteroid "
                "perturber; it cannot be propagated as a separate test particle"
            )
        sim.add(m=0.0, **dict(zip(_STATE_COMPONENTS, state)))
        asteroid_indices[designation] = sim.N - 1
        # Covariance is optional; when present it is propagated with variations below.
        covariances[designation] = _covariance_from_row(row)

    variations = {}
    for designation, particle_index in asteroid_indices.items():
        if covariances[designation] is None:
            continue
        variation_group = []
        # A basis perturbation for each of the six initial state components
        # lets REBOUND numerically integrate the state-transition matrix.
        for component in _STATE_COMPONENTS:
            variation = sim.add_variation(testparticle=particle_index)
            variation_particle = variation.particles[0]
            setattr(variation_particle, component, 1.0)
            variation_group.append(variation)
        variations[designation] = variation_group

    return sim, asteroid_indices, covariances, variations


def _state_from_simulation(sim, particle_index):
    # REBOUND coordinates are relative to its moving origin particle (the Sun).
    asteroid = sim.particles[particle_index]
    sun = sim.particles[0]
    position = np.array([asteroid.x - sun.x, asteroid.y - sun.y, asteroid.z - sun.z])
    velocity = np.array(
        [asteroid.vx - sun.vx, asteroid.vy - sun.vy, asteroid.vz - sun.vz]
    )
    return position, velocity


def _state_transition_matrix(variation_group):
    # Each integrated variation is one column: final state change per initial change.
    transition = np.empty((6, 6), dtype=float)
    for column, variation in enumerate(variation_group):
        particle = variation.particles[0]
        transition[:, column] = [
            particle.x,
            particle.y,
            particle.z,
            particle.vx,
            particle.vy,
            particle.vz,
        ]
    return transition


def propagate(matched_df, epochs, location, project_root=None):
    """Propagate matched objects to comparison/start/end epochs.

    Input catalog states are heliocentric ecliptic-J2000 states at individual
    TT epochs. Objects sharing an epoch are integrated together. Apparent sky
    quantities are evaluated at the exposure start and end; covariance is
    projected to the sky at the exposure start.
    """
    if matched_df.empty:
        return {}

    # Keep all requested instants on a consistent TT time scale for dynamics.
    comparison_epoch, start_epoch, end_epoch = (Time(epoch).tt for epoch in epochs)
    requested_epochs = []
    for epoch in (comparison_epoch, start_epoch, end_epoch):
        # Merge effectively identical times so they are integrated only once.
        if not any(abs((epoch - present).to_value(u.s)) < 1e-5 for present in requested_epochs):
            requested_epochs.append(epoch)
    # Integrate chronologically; this also supports epochs before/after catalog epoch.
    requested_epochs.sort(key=lambda epoch: float(epoch.mjd))

    observer_states = {}
    for epoch in requested_epochs:
        # Dynamics use heliocentric states; apparent aberration also needs
        # the observer's barycentric ICRS velocity.
        observer_states[float(epoch.mjd)] = (
            *get_observer_state_ecliptic(epoch, location),
            get_observer_velocity_barycentric_icrs(epoch, location),
        )
    snapshots = {designation: {} for designation in matched_df.index}

    # One simulation can propagate every matched object with the same source epoch.
    for catalog_epoch_mjd, orbit_group in matched_df.groupby(
        "epoch_mjd_tdt", sort=True
    ):
        catalog_epoch = Time(
            float(catalog_epoch_mjd), format="mjd", scale="tt"
        )
        sim, asteroid_indices, covariances, variations = _new_simulation(
            catalog_epoch, orbit_group, project_root
        )

        for epoch in requested_epochs:
            # REBOUND time is measured from the initialized catalog epoch in years.
            sim.integrate((epoch - catalog_epoch).to_value(u.yr))
            r_obs, v_obs, v_obs_bary_icrs = observer_states[float(epoch.mjd)]
            # The uncertainty ellipse is requested at the exposure start only.
            is_start = abs((epoch - start_epoch).to_value(u.s)) < 1e-5

            for designation, particle_index in asteroid_indices.items():
                r_ast, v_ast = _state_from_simulation(sim, particle_index)
                covariance_at_epoch = None
                if is_start and designation in variations:
                    # Linear covariance propagation: P(t) = Phi P0 Phi^T.
                    transition = _state_transition_matrix(variations[designation])
                    covariance_at_epoch = (
                        transition
                        @ covariances[designation]
                        @ transition.T
                    )

                # Convert the propagated state into apparent ICRS sky observables.
                snapshots[designation][float(epoch.mjd)] = compute_sky_observables(
                    r_ast,
                    v_ast,
                    covariance_at_epoch,
                    r_obs,
                    v_obs,
                    v_obs_bary_icrs,
                    compute_ellipse=is_start,
                )

    def snapshot_at(designation, epoch):
        epoch_mjd = float(epoch.mjd)
        # Match using the stored epoch key to avoid floating-point exact equality.
        key = min(
            snapshots[designation],
            key=lambda present: abs(present - epoch_mjd),
        )
        return snapshots[designation][key]

    results = {}
    for designation, row in matched_df.iterrows():
        # Start and end are separate apparent observations over the exposure.
        start = snapshot_at(designation, start_epoch)
        end = snapshot_at(designation, end_epoch)
        results[designation] = {
            # H is absolute magnitude from the catalog, not apparent V magnitude.
            "H": float(row["H"]) if np.isfinite(row["H"]) else None,
            "SMAA_3sigma": start["smaa_3sigma"],
            "SMIA_3sigma": start["smia_3sigma"],
            "THETA_3sigma": start["theta_3sigma"],
            "LOV_PA": start["lov_pa"],
            "RA": start["ra"],
            "DEC": start["dec"],
            "RA_end": end["ra"],
            "DEC_end": end["dec"],
            RA_RATE_COLUMN: start["ra_cosdec_rate"],
            DEC_RATE_COLUMN: start["dec_rate"],
            "sky_speed": start["sky_speed"],
        }
    return results

def _get_pool(n_workers):
    global _POOL, _POOL_WORKERS
    if _POOL is None or _POOL_WORKERS != n_workers:
        if _POOL is not None:
            _POOL.shutdown(wait=True)
        _POOL = ProcessPoolExecutor(max_workers=n_workers)
        _POOL_WORKERS = n_workers
    return _POOL

def _close_pool():
    if _POOL is not None:
        _POOL.shutdown(wait=True)

atexit.register(_close_pool)


def propagate_parallel(matched_df, epochs, location, project_root=None, n_workers=None):
    n_workers = n_workers or max(1, (os.cpu_count() or 2)-1)
    if n_workers == 1 or len(matched_df) < 2 * n_workers:
        return propagate(matched_df, epochs, location, project_root)
    n_chunks = 3 * n_workers
    chunks = [matched_df.iloc[i::n_chunks] for i in range(n_chunks)]
    pool = _get_pool(n_workers)
    futures = [pool.submit(propagate,c, epochs, location, project_root) for c in chunks]
    results = {}
    for f in futures:
        results.update(f.result())
    return results

def enrich_with_local_orbits(
    table,
    start_obs,
    end_obs,
    observatory_code,
    project_root=None,
):
    """Replace provider ephemerides with local orbits where catalog matches."""
    if len(table) == 0:
        return table

    # Preserve the source's original values for unmatched rows and comparison.
    provider = str(table["provider"][0])
    provider_epoch = Time(
        float(table.meta["provider_epoch_jd"]), format="jd", scale="utc"
    )
    observation_start = Time(start_obs).utc
    observation_end = Time(end_obs).utc

    # Keep provider outputs alongside the local replacement for traceability.
    for name in (
        "RA",
        "DEC",
        "V",
        "posunc",
        RA_RATE_COLUMN,
        DEC_RATE_COLUMN,
        "sky_speed",
    ):
        table[f"{name}_provider"] = table[name].copy()

    n_rows = len(table)
    # Initialize local-only result fields; unmatched rows retain provider values.
    table["H"] = np.full(n_rows, np.nan) * u.mag
    table["SMAA_3sigma"] = np.full(n_rows, np.nan) * u.arcsec
    table["SMIA_3sigma"] = np.full(n_rows, np.nan) * u.arcsec
    table["THETA_3sigma"] = np.full(n_rows, np.nan) * u.deg
    table["LOV_PA"] = np.full(n_rows, np.nan) * u.deg
    table["source"] = np.full(n_rows, provider, dtype="U40")
    table["provider_epoch"] = np.full(
        n_rows, provider_epoch.utc.isot, dtype="U32"
    )
    table["observation_epoch"] = np.full(
        n_rows, observation_start.utc.isot, dtype="U32"
    )

    # Estimate fallback end coordinates for rows that cannot be locally propagated.
    # RA_RATE_COLUMN is eastward angular motion (dRA*cos(dec)), hence the cos(dec) divisor.
    exposure_seconds = float((observation_end - observation_start).to_value(u.s))
    eastward_change = (
        table[RA_RATE_COLUMN] * exposure_seconds * u.s
    ).to_value(u.deg)
    northward_change = (
        table[DEC_RATE_COLUMN] * exposure_seconds * u.s
    ).to_value(u.deg)
    table["RA_end"] = (
        table["RA"].to_value(u.deg)
        + eastward_change / np.cos(np.radians(table["DEC"].to_value(u.deg)))
    ) * u.deg
    table["DEC_end"] = (
        table["DEC"].to_value(u.deg) + northward_change
    ) * u.deg

    database = get_asteroid_database(project_root)
    # Match the SkyBoT-discovered candidates against the merged local orbit catalog.
    matched_df, skybot_mapping = database.match_from_skybot(table)
    if matched_df.empty:
        print(
            f"No local orbit match for {n_rows} provider candidates; "
            "retaining provider ephemerides."
        )
        return table

    # Provider epoch is used for the comparison snapshot; observation times define
    # the exposure snapshots and are passed with the requested observatory code.
    local_results = propagate_parallel(
        matched_df,
        (provider_epoch, observation_start, observation_end),
        observatory_code,
        project_root,
    )
    for designation, row_indices in skybot_mapping.items():
        result = local_results[designation]
        for row_index in row_indices:
            # Replace provider astrometry only for rows with a catalog orbit match.
            table["RA"][row_index] = result["RA"] * u.deg
            table["DEC"][row_index] = result["DEC"] * u.deg
            table["RA_end"][row_index] = result["RA_end"] * u.deg
            table["DEC_end"][row_index] = result["DEC_end"] * u.deg
            table[RA_RATE_COLUMN][row_index] = (
                result[RA_RATE_COLUMN] * RATE_UNIT
            )
            table[DEC_RATE_COLUMN][row_index] = (
                result[DEC_RATE_COLUMN] * RATE_UNIT
            )
            table["sky_speed"][row_index] = result["sky_speed"] * RATE_UNIT
            table["source"][row_index] = LOCAL_ORBIT_SOURCE
            # V remains the provider's apparent magnitude for now; only H is
            # supplied by the local catalog until the magnitude model is added.
            for column, unit in (
                ("H", u.mag),
                ("SMAA_3sigma", u.arcsec),
                ("SMIA_3sigma", u.arcsec),
                ("THETA_3sigma", u.deg),
                ("LOV_PA", u.deg),
            ):
                value = result[column]
                table[column][row_index] = (
                    np.nan if value is None else value
                ) * unit

    print(
        f"Propagated {len(skybot_mapping)} of {n_rows} provider candidates "
        f"from the local orbit catalog; unmatched candidates retain provider "
        "ephemerides."
    )
    return table
