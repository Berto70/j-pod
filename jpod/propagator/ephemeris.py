"""Convert propagated Cartesian states into observer-centered sky quantities."""

from functools import lru_cache
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import (
    BarycentricMeanEcliptic,
    EarthLocation,
    ICRS,
    SkyCoord,
    get_body_barycentric_posvel,
    solar_system_ephemeris,
)
from astropy.time import Time
from jplephem.spk import SPK

from ..config import OBSCODES_JSON
from ..fits_header.obscodes import load_obscodes


C_AU_PER_YR = 63241.07708426628
RAD2ARCSEC = 206264.80624709636
YR_TO_HOUR = 365.25 * 24.0
MPC_EARTH_RADIUS_M = 6_378_137.0
# This kernel supplies the SB441-N16 asteroid trajectories used as perturbers.
ASTEROID_PERTURBER_KERNEL = (
    Path(__file__).with_name("data") / "sb441-n16.bsp"
)
ASTEROID_PERTURBER_KERNEL_URL = (
    "https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/"
    "asteroids_de441/sb441-n16.bsp"
)


def _ecliptic_to_icrs_matrix():
    # Transform the three ecliptic Cartesian axes; they become matrix columns.
    basis = np.eye(3)
    # Fix the ecliptic frame at J2000 so catalog and kernel states share axes.
    ecliptic = BarycentricMeanEcliptic(equinox=Time("J2000"))
    coordinates = SkyCoord(
        x=basis[:, 0] * u.au,
        y=basis[:, 1] * u.au,
        z=basis[:, 2] * u.au,
        representation_type="cartesian",
        frame=ecliptic,
    )
    return coordinates.transform_to(ICRS()).cartesian.xyz.to_value(u.au)


# Use the transpose for the inverse rotation because these axes are orthonormal.
R_ECL2ICRS = _ecliptic_to_icrs_matrix()
R_ICRS2ECL = R_ECL2ICRS.T

PLANET_NAMES = (
    "mercury",
    "venus",
    "earth",
    "mars",
    "jupiter",
    "saturn",
    "uranus",
    "neptune",
)

# JPL DE440 body GM values (km^3/s^2), expressed in solar-mass units for REBOUND.
SOLAR_GM_KM3_S2 = 132712440041.279419
PLANET_GM_KM3_S2 = {
    "mercury": 22031.8685514,
    "venus": 324858.592,
    "earth": 398600.43550702266,
    "moon": 4902.8001184575496,
    "mars": 42828.37362069909,
    "jupiter": 126686531.9003704,
    "saturn": 37931206.23436167,
    "uranus": 5793951.256527211,
    "neptune": 6835103.145462294,
}

# JPL gm_Horizons.pck values for the SB441-N16 asteroid perturbers.
ASTEROID_PERTURBER_GM_KM3_S2 = {
    2000001: 62.628888644409933,
    2000002: 13.665878145967422,
    2000003: 1.9205707002025889,
    2000004: 17.288232879171513,
    2000007: 1.1398723232184107,
    2000010: 5.6251476453852289,
    2000015: 2.0230209871098284,
    2000016: 1.5896582441709424,
    2000031: 1.0793714577033560,
    2000052: 2.6830359242821795,
    2000065: 0.93810575639151328,
    2000087: 2.1682320736996910,
    2000088: 1.1898077088121908,
    2000107: 1.4437384031866001,
    2000511: 3.8944831481705644,
    2000704: 2.8304096393299849,
}


def get_planetary_states_ecliptic(epoch_tt):
    """Return heliocentric planet and Moon states in AU and AU/year."""
    epoch_tt = Time(epoch_tt).tt
    with solar_system_ephemeris.set("de440s"):
        # Astropy returns barycentric states; the integrator is initialized at the Sun.
        sun_r, sun_v = get_body_barycentric_posvel("sun", epoch_tt)
        states = {}
        for body in (*PLANET_NAMES, "moon"):
            body_r, body_v = get_body_barycentric_posvel(body, epoch_tt)
            # Subtract the Sun, then rotate into the integrator's ecliptic frame.
            r_icrs = (body_r - sun_r).xyz.to_value(u.au)
            v_icrs = (body_v - sun_v).xyz.to_value(u.au / u.yr)
            states[body] = (
                R_ICRS2ECL @ r_icrs,
                R_ICRS2ECL @ v_icrs,
            )
    return states


@lru_cache(maxsize=1)
def _open_asteroid_perturber_kernel(path: str):
    return SPK.open(path)


def get_asteroid_perturber_states_ecliptic(
    epoch_tt, kernel_path=ASTEROID_PERTURBER_KERNEL
):
    """Return JPL SB441-N16 asteroid states in heliocentric ecliptic J2000."""
    path = Path(kernel_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"JPL SB441-N16 asteroid kernel not found at {path}. "
            f"Download it from {ASTEROID_PERTURBER_KERNEL_URL}."
        )

    # SPK time arguments are TDB, even though catalog epochs are carried as TT.
    epoch_tdb = Time(epoch_tt).tdb
    epoch_jd = float(epoch_tdb.jd)
    with solar_system_ephemeris.set("de440s"):
        # Kernel asteroid states are SSB-centered; retrieve the Sun in that frame.
        sun_r, sun_v = get_body_barycentric_posvel("sun", epoch_tdb)
    sun_r_km = sun_r.xyz.to_value(u.km)
    sun_v_km_s = sun_v.xyz.to_value(u.km / u.s)

    kernel = _open_asteroid_perturber_kernel(str(path))
    states = {}
    for body_id in ASTEROID_PERTURBER_GM_KM3_S2:
        # This SPK stores each asteroid relative to NAIF 10 (the SSB).
        # jplephem's pair lookup returns only the last segment, so find the
        # segment whose time interval actually contains this epoch.
        segments = [
            segment
            for segment in kernel.segments
            if segment.center == 10 and segment.target == body_id
        ]
        if not segments:
            raise ValueError(
                f"JPL SB441-N16 kernel does not contain asteroid {body_id}"
            )
        segment = next(
            (
                segment
                for segment in segments
                if segment.start_jd <= epoch_jd <= segment.end_jd
            ),
            None,
        )
        if segment is None:
            raise ValueError(
                f"JPL SB441-N16 kernel does not cover epoch "
                f"{epoch_tdb.isot} for asteroid {body_id}"
            )

        # Differentiate the SPK polynomial to get position (km) and velocity
        # (km/s) in ICRF, then subtract the DE440s Sun state for heliocentric data.
        position_km, velocity_km_s = segment.compute_and_differentiate(
            epoch_jd
        )
        position_icrs = (position_km - sun_r_km) * u.km
        velocity_icrs = (velocity_km_s - sun_v_km_s) * u.km / u.s
        # REBOUND uses AU and AU/year; its axes are heliocentric ecliptic J2000.
        states[body_id] = (
            R_ICRS2ECL @ position_icrs.to_value(u.au),
            R_ICRS2ECL @ velocity_icrs.to_value(u.au / u.yr),
        )
    return states


def _observatory_location(location_code):
    code = str(location_code).strip()
    if code == "500":
        return None

    entry = load_obscodes(str(OBSCODES_JSON)).get(code)
    if entry is None:
        raise ValueError(
            f"MPC observatory code {code!r} has no fixed location in "
            f"{OBSCODES_JSON}"
        )

    # The MPC registry stores geocentric Cartesian coordinates in Earth radii.
    x, y, z = np.asarray(entry["xyz"], dtype=float) * MPC_EARTH_RADIUS_M
    return EarthLocation.from_geocentric(x * u.m, y * u.m, z * u.m)


def get_observer_state_ecliptic(epoch_tt, location_code):
    """Return heliocentric observer position/velocity in ecliptic J2000."""
    epoch_tt = Time(epoch_tt).tt
    with solar_system_ephemeris.set("de440s"):
        # Get Earth and Sun barycentric states to form an observer-centered vector.
        earth_r, earth_v = get_body_barycentric_posvel("earth", epoch_tt)
        sun_r, sun_v = get_body_barycentric_posvel("sun", epoch_tt)

    # Subtracting the Sun gives the geocenter's heliocentric position and velocity.
    r_obs_icrs = (earth_r - sun_r).xyz.to_value(u.au)
    v_obs_icrs = (earth_v - sun_v).xyz.to_value(u.au / u.yr)

    location = _observatory_location(location_code)
    if location is not None:
        # Add the observatory's position and rotational velocity relative to Earth.
        gcrs = location.get_gcrs(obstime=epoch_tt)
        r_obs_icrs += gcrs.cartesian.xyz.to_value(u.au)
        v_obs_icrs += gcrs.velocity.d_xyz.to_value(u.au / u.yr)

    # Return heliocentric states in the same frame used by the asteroid simulation.
    return R_ICRS2ECL @ r_obs_icrs, R_ICRS2ECL @ v_obs_icrs


def get_observer_velocity_barycentric_icrs(epoch_tt, location_code):
    """Return the observer's barycentric ICRS velocity in AU/year."""
    epoch_tt = Time(epoch_tt).tt
    with solar_system_ephemeris.set("de440s"):
        # Aberration depends on the observer's velocity relative to the SSB.
        _, earth_v = get_body_barycentric_posvel("earth", epoch_tt)

    velocity = earth_v.xyz.to_value(u.au / u.yr)
    location = _observatory_location(location_code)
    if location is not None:
        # A ground site also has Earth's rotational velocity in GCRS axes.
        gcrs = location.get_gcrs(obstime=epoch_tt)
        velocity += gcrs.velocity.d_xyz.to_value(u.au / u.yr)
    return velocity


def _stellar_aberration(direction_icrs, beta):
    # beta is the barycentric observer velocity divided by the speed of light.
    beta_squared = float(np.dot(beta, beta))
    gamma = 1.0 / np.sqrt(1.0 - beta_squared)
    # This stable identity equals (gamma - 1) / |beta|**2.
    gamma_minus_one_over_beta_squared = gamma**2 / (gamma + 1.0)
    beta_dot_direction = float(np.dot(beta, direction_icrs))
    # Lorentz-transform the incoming ray into the observer's instantaneous frame.
    scale = gamma + gamma_minus_one_over_beta_squared * beta_dot_direction
    denominator = gamma * (1.0 + beta_dot_direction)
    numerator = direction_icrs + scale * beta
    apparent_direction = numerator / denominator
    # The Jacobian propagates angular rates and positional covariance through
    # the same aberration transform (with the observer velocity held fixed).
    jacobian = (
        np.eye(3) + gamma_minus_one_over_beta_squared * np.outer(beta, beta)
    ) / denominator - np.outer(numerator, gamma * beta) / denominator**2
    return apparent_direction, jacobian


def compute_sky_observables(
    r_ast_ecl,
    v_ast_ecl,
    P_cart_ecl,
    r_obs_ecl,
    v_obs_ecl,
    v_obs_bary_icrs,
    compute_ellipse=True,
):
    """Calculate apparent ICRS positions, rates, and a 3-sigma sky ellipse.

    Target and heliocentric observer states are ecliptic J2000 in AU/AU-year;
    the separate barycentric observer velocity is ICRS in AU/year for aberration.
    """
    # Normalize inputs to plain arrays before applying frame matrices and derivatives.
    r_ast_ecl = np.asarray(r_ast_ecl, dtype=float)
    v_ast_ecl = np.asarray(v_ast_ecl, dtype=float)
    r_obs_ecl = np.asarray(r_obs_ecl, dtype=float)
    v_obs_ecl = np.asarray(v_obs_ecl, dtype=float)
    v_obs_bary_icrs = np.asarray(v_obs_bary_icrs, dtype=float)

    # Solve the one-way light time by repeatedly updating the retarded range.
    tau_yr = 0.0
    for _ in range(3):
        rho_ecl = r_ast_ecl - v_ast_ecl * tau_yr - r_obs_ecl
        delta = np.linalg.norm(rho_ecl)
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("Asteroid and observer positions are not distinct")
        tau_yr = delta / C_AU_PER_YR

    rho_ecl = r_ast_ecl - v_ast_ecl * tau_yr - r_obs_ecl
    delta = np.linalg.norm(rho_ecl)
    # The line of sight starts as an astrometric, light-time-corrected vector.
    rho_icrs = R_ECL2ICRS @ rho_ecl

    direction = rho_ecl / delta
    # Differentiate tau = range/c to account for the moving target at emission.
    tau_rate = np.dot(direction, v_ast_ecl - v_obs_ecl) / (
        C_AU_PER_YR + np.dot(direction, v_ast_ecl)
    )
    # The target velocity is scaled by (1 - tau_rate); the observer is at reception.
    drho_icrs = R_ECL2ICRS @ (
        v_ast_ecl * (1.0 - tau_rate) - v_obs_ecl
    )

    # Project the changing relative vector onto the unit-sphere tangent plane.
    direction_icrs = rho_icrs / delta
    direction_rate_icrs = (
        drho_icrs
        - direction_icrs * np.dot(direction_icrs, drho_icrs)
    ) / delta
    # Apply stellar aberration to the direction and its angular derivative.
    beta = v_obs_bary_icrs / C_AU_PER_YR
    apparent_direction, aberration_jacobian = _stellar_aberration(
        direction_icrs, beta
    )
    apparent_direction_rate = aberration_jacobian @ direction_rate_icrs

    rx, ry, rz = apparent_direction
    r_xy = np.hypot(rx, ry)
    if r_xy <= np.finfo(float).eps:
        raise ValueError("Apparent rates are singular at the celestial pole")

    # Convert the apparent unit direction to ICRS right ascension and declination.
    ra_deg = np.degrees(np.mod(np.arctan2(ry, rx), 2.0 * np.pi))
    dec_deg = np.degrees(np.arctan2(rz, r_xy))
    ra_rad = np.arctan2(ry, rx)
    dec_rad = np.arctan2(rz, r_xy)
    # East and north are orthogonal unit vectors in the apparent tangent plane.
    east = np.array([-np.sin(ra_rad), np.cos(ra_rad), 0.0])
    north = np.array(
        [
            -np.sin(dec_rad) * np.cos(ra_rad),
            -np.sin(dec_rad) * np.sin(ra_rad),
            np.cos(dec_rad),
        ]
    )
    # The RA component is d(RA)*cos(DEC), matching provider/output convention.
    ra_cosdec_rate = (
        np.dot(east, apparent_direction_rate) * RAD2ARCSEC / YR_TO_HOUR
    )
    dec_rate = (
        np.dot(north, apparent_direction_rate) * RAD2ARCSEC / YR_TO_HOUR
    )

    out = {
        "ra": ra_deg,
        "dec": dec_deg,
        "ra_cosdec_rate": ra_cosdec_rate,
        "dec_rate": dec_rate,
        "sky_speed": np.hypot(ra_cosdec_rate, dec_rate),
        "smaa_3sigma": None,
        "smia_3sigma": None,
        "theta_3sigma": None,
        "lov_pa": None,
    }

    if compute_ellipse and P_cart_ecl is not None:
        # Rotate only the position block; the sky ellipse is positional uncertainty.
        P_cart_ecl = np.asarray(P_cart_ecl, dtype=float)
        P_rr_icrs = (
            R_ECL2ICRS @ P_cart_ecl[:3, :3] @ R_ECL2ICRS.T
        )
        # Map state-position errors through normalization, aberration, then sky angles.
        position_projection = (
            np.eye(3) - np.outer(direction_icrs, direction_icrs)
        ) / delta
        H = (
            np.vstack((east, north))
            @ aberration_jacobian
            @ position_projection
        )
        P_sky = (H @ P_rr_icrs @ H.T) * RAD2ARCSEC**2
        P_sky = (P_sky + P_sky.T) / 2.0
        # Eigenvectors give the major/minor axes and their tangent-plane angles.
        eigvals, eigvecs = np.linalg.eigh(P_sky)
        eig_scale = max(float(np.max(np.abs(eigvals))), np.finfo(float).tiny)
        if eigvals[0] < -100.0 * np.finfo(float).eps * eig_scale:
            raise ValueError("Projected asteroid covariance is not positive semidefinite")
        eigvals = np.maximum(eigvals, 0.0)

        theta = np.degrees(
            np.arctan2(eigvecs[1, 1], eigvecs[0, 1])
        ) % 180.0
        # LOV_PA is the major-axis direction in the existing north-through-east convention.
        lov_pa = np.degrees(
            np.arctan2(eigvecs[0, 1], eigvecs[1, 1])
        ) % 180.0
        if np.isclose(lov_pa, 180.0, atol=1e-12):
            lov_pa = 0.0
        out.update(
            {
                "smaa_3sigma": 3.0 * np.sqrt(eigvals[1]),
                "smia_3sigma": 3.0 * np.sqrt(eigvals[0]),
                "theta_3sigma": theta,
                "lov_pa": lov_pa,
            }
        )

    return out
