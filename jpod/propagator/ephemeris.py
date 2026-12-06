"""Observer geometry and conversion of propagated states into sky quantities."""


import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation
from astropy.time import Time

from ..config import ELLIPSE_NSIGMA, OBSCODES_JSON
from ..fits_header.obscodes import load_obscodes


C_AU_PER_YR = 63241.07708426628
RAD2ARCSEC = 206264.80624709636
YR_TO_HOUR = 365.25 * 24.0
DAYS_PER_YEAR = 365.25  # Julian year, the convention of C_AU_PER_YR and YR_TO_HOUR
MPC_EARTH_RADIUS_M = 6_378_137.0


def _ecliptic_to_icrs_matrix():
    # Transform the three ecliptic Cartesian axes; they become matrix columns.
    eps = np.radians(84381.448 / 3600.0)  # IAU 1976 obliquity, as in OrbFit (ECLM J2000)
    c, s = np.cos(eps), np.sin(eps)
    return np.array([[1.0, 0.0, 0.0],
                    [0.0, c, -s],
                    [0.0, s, c]])
R_ECL2ICRS = _ecliptic_to_icrs_matrix()
R_ICRS2ECL = R_ECL2ICRS.T  # Use the transpose for the inverse rotation because these axes are orthonormal.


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


def observer_states_barycentric_icrs(ephem, times_utc, location_code):
    """Barycentric ICRS observer positions [au] and velocities [au/d].

    The geocenter comes from the same JPL planetary ephemeris that ASSIST
    integrates with; the topocentric offset is the observatory's GCRS position
    and velocity (GCRS axes are aligned with ICRS). ``times_utc`` is an array
    Time; returns arrays of shape (n, 3).
    """
    times = Time(times_utc)
    t_rel = times.tdb.jd - ephem.jd_ref
    position = np.empty((len(times), 3))
    velocity = np.empty((len(times), 3))
    for k, t in enumerate(t_rel):
        earth = ephem.get_particle("earth", float(t))
        position[k] = earth.xyz
        velocity[k] = earth.vxyz
    location = _observatory_location(location_code)
    if location is not None:
        gcrs_position, gcrs_velocity = location.get_gcrs_posvel(obstime=times)
        position += gcrs_position.xyz.to_value(u.au).T
        velocity += gcrs_velocity.xyz.to_value(u.au / u.day).T
    return position, velocity


def sun_states_barycentric_icrs(ephem, times):
    """Barycentric ICRS Sun positions [au] and velocities [au/d] at TDB times."""
    t_rel = Time(times).tdb.jd - ephem.jd_ref
    position = np.empty((len(t_rel), 3))
    velocity = np.empty((len(t_rel), 3))
    for k, t in enumerate(t_rel):
        sun = ephem.get_particle("sun", float(t))
        position[k] = sun.xyz
        velocity[k] = sun.vxyz
    return position, velocity


def compute_sky_observables(
    r_ast_ecl,
    v_ast_ecl,
    P_cart_ecl,
    r_obs_ecl,
    v_obs_ecl,
    v_obs_bary_icrs=None,
    compute_ellipse=True,
    position_cov_sqrt_ecl=None,
):
    """Calculate astrometric ICRS positions, rates, and a 3-sigma sky ellipse.

    Positions are astrometric: light-time corrected, WITHOUT stellar
    aberration (same convention as JPL Horizons quantity 1 and SkyBoT/MPC).
    Target and heliocentric observer states are ecliptic J2000 in AU/AU-year.
    ``v_obs_bary_icrs`` is accepted for backward compatibility and ignored.

    The position covariance can instead be given as a square-root factor
    ``position_cov_sqrt_ecl`` (3 x k, P_rr = S S^T, ecliptic, au); then the sky
    covariance is formed as A A^T with A = H S, which is positive semidefinite
    by construction. Use it for very elongated covariances, where forming
    P = Phi P0 Phi^T first loses the minor axis to round-off.
    """
    # Normalize inputs to plain arrays before applying frame matrices and derivatives.
    r_ast_ecl = np.asarray(r_ast_ecl, dtype=float)
    v_ast_ecl = np.asarray(v_ast_ecl, dtype=float)
    r_obs_ecl = np.asarray(r_obs_ecl, dtype=float)
    v_obs_ecl = np.asarray(v_obs_ecl, dtype=float)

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
    # The line of sight is the astrometric, light-time-corrected vector.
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

    rx, ry, rz = direction_icrs
    r_xy = np.hypot(rx, ry)
    if r_xy <= np.finfo(float).eps:
        raise ValueError("Rates are singular at the celestial pole")

    # Convert the unit direction to ICRS right ascension and declination.
    ra_deg = np.degrees(np.mod(np.arctan2(ry, rx), 2.0 * np.pi))
    dec_deg = np.degrees(np.arctan2(rz, r_xy))
    ra_rad = np.arctan2(ry, rx)
    dec_rad = np.arctan2(rz, r_xy)
    # East and north are orthogonal unit vectors in the tangent plane.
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
        np.dot(east, direction_rate_icrs) * RAD2ARCSEC / YR_TO_HOUR
    )
    dec_rate = (
        np.dot(north, direction_rate_icrs) * RAD2ARCSEC / YR_TO_HOUR
    )

    out = {
        "ra": ra_deg,
        "dec": dec_deg,
        "ra_cosdec_rate": ra_cosdec_rate,
        "dec_rate": dec_rate,
        "sky_speed": np.hypot(ra_cosdec_rate, dec_rate),
        "delta_au": delta,          # light-time-corrected observer distance
        "light_time_yr": tau_yr,
        "smaa_3sigma": None,
        "smia_3sigma": None,
        "theta_3sigma": None,
        "lov_pa": None,
    }

    if P_cart_ecl is not None and position_cov_sqrt_ecl is not None:
        raise ValueError("give either P_cart_ecl or position_cov_sqrt_ecl, not both")
    if compute_ellipse and (P_cart_ecl is not None or position_cov_sqrt_ecl is not None):
        # Map state-position errors through normalization, then onto sky angles.
        position_projection = (
            np.eye(3) - np.outer(direction_icrs, direction_icrs)
        ) / delta
        H = np.vstack((east, north)) @ position_projection
        if position_cov_sqrt_ecl is not None:
            A = H @ (R_ECL2ICRS @ np.asarray(position_cov_sqrt_ecl, dtype=float)) * RAD2ARCSEC
            P_sky = A @ A.T
        else:
            # Rotate only the position block; the sky ellipse is positional uncertainty.
            P_cart_ecl = np.asarray(P_cart_ecl, dtype=float)
            P_rr_icrs = (
                R_ECL2ICRS @ P_cart_ecl[:3, :3] @ R_ECL2ICRS.T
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
                "smaa_3sigma": ELLIPSE_NSIGMA * np.sqrt(eigvals[1]),
                "smia_3sigma": ELLIPSE_NSIGMA * np.sqrt(eigvals[0]),
                "theta_3sigma": theta,
                "lov_pa": lov_pa,
            }
        )

    return out