import astropy.units as u
from astropy.coordinates import EarthLocation, get_body_barycentric_posvel, solar_system_ephemeris
from astropy.time import Time
import numpy as np

C_AU_PER_YR = 63241.07708426628
EPS_J2000 = np.radians(23.43929111111111)
RAD2ARCSEC = 206264.80624709636
YR_TO_MIN = 365.25 * 24.0 * 60.0

R_ECL2EQ = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, np.cos(EPS_J2000), -np.sin(EPS_J2000)],
        [0.0, np.sin(EPS_J2000), np.cos(EPS_J2000)],
    ]
)


def get_observer_state_ecliptic(epoch_tt, location_code):
    """Restituisce (r_obs_ecl [AU], v_obs_ecl [AU/yr]) dell'osservatorio."""
    with solar_system_ephemeris.set("de440s"):
        r_e, v_e = get_body_barycentric_posvel("earth", epoch_tt)
        r_s, v_s = get_body_barycentric_posvel("sun", epoch_tt)

    r_earth_eq = (r_e - r_s).xyz.to_value(u.AU)
    v_earth_eq = (v_e - v_s).xyz.to_value(u.AU / u.yr)

    # Posizione e velocità topocentrica dell'osservatorio rispetto al geocentro
    loc = EarthLocation.of_site(location_code)
    gcrs = loc.get_gcrs(obstime=epoch_tt)
    r_topo_eq = gcrs.cartesian.xyz.to_value(u.AU)
    v_topo_eq = gcrs.velocity.d_xyz.to_value(u.AU / u.yr)

    r_obs_ecl = R_ECL2EQ.T @ (r_earth_eq + r_topo_eq)
    v_obs_ecl = R_ECL2EQ.T @ (v_earth_eq + v_topo_eq)
    return r_obs_ecl, v_obs_ecl


def compute_sky_observables(r_ast_ecl, v_ast_ecl, P_cart_ecl, r_obs_ecl, v_obs_ecl, compute_ellipse=True):
    """
    Calcola RA, Dec, ratei di moto (arcsec/min) e ellisse 3-sigma
    partendo dallo stato cartesiano eclittico di REBOUND.
    """
    # 1. Correzione tempo-luce (2 iterazioni)
    tau_yr = 0.0
    for _ in range(2):
        r_ast_ret = r_ast_ecl - v_ast_ecl * tau_yr
        rho_ecl = r_ast_ret - r_obs_ecl
        delta = np.linalg.norm(rho_ecl)
        tau_yr = delta / C_AU_PER_YR

    # Velocità relativa topocentrica
    drho_ecl = v_ast_ecl - v_obs_ecl

    # 2. Rotazione in Equatoriale J2000
    rho_eq = R_ECL2EQ @ rho_ecl
    drho_eq = R_ECL2EQ @ drho_ecl
    rx, ry, rz = rho_eq
    vx, vy, vz = drho_eq
    R_xy = np.hypot(rx, ry)

    # 3. Coordinate sferiche (gradi)
    ra_deg = np.degrees(np.mod(np.arctan2(ry, rx), 2.0 * np.pi))
    dec_deg = np.degrees(np.arcsin(rz / delta))

    # 4. Ratei di moto (arcsec / minuto, standard Horizons/SkyBoT)
    ra_cosdec_rate = ((rx * vy - ry * vx) / (delta * R_xy)) * (RAD2ARCSEC / YR_TO_MIN)
    dec_rate = ((vz * R_xy**2 - rz * (rx * vx + ry * vy)) / (delta**2 * R_xy)) * (RAD2ARCSEC / YR_TO_MIN)
    sky_speed = np.hypot(ra_cosdec_rate, dec_rate)

    out = {
        "ra": ra_deg,
        "dec": dec_deg,
        "ra_cosdec_rate": ra_cosdec_rate,
        "dec_rate": dec_rate,
        "sky_speed": sky_speed,
        "smaa_3sigma": None,
        "smia_3sigma": None,
        "theta_3sigma": None,
        "lov_pa": None,
    }

    # 5. Proiezione covarianza sul cielo (solo se richiesta, es. all'epoca di start)
    if compute_ellipse and P_cart_ecl is not None:
        P_rr_eq = R_ECL2EQ @ P_cart_ecl[:3, :3] @ R_ECL2EQ.T
        H = np.array(
            [
                [-ry / (delta * R_xy), rx / (delta * R_xy), 0.0],
                [-(rx * rz) / (delta**2 * R_xy), -(ry * rz) / (delta**2 * R_xy), R_xy / (delta**2)],
            ]
        )
        P_sky = (H @ P_rr_eq @ H.T) * (RAD2ARCSEC**2)

        eigvals, eigvecs = np.linalg.eigh(P_sky)
        # Moltiplica per 3 per ottenere SMAA_3sigma e SMIA_3sigma
        smaa_3sigma = 3.0 * np.sqrt(max(0.0, eigvals[1]))
        smia_3sigma = 3.0 * np.sqrt(max(0.0, eigvals[0]))
        v1 = eigvecs[:, 1]  # Autovettore associato all'asse maggiore
        theta = np.degrees(np.arctan2(v1[0], v1[1])) % 180.0
        lov_pa = (90.0 - theta) % 180.0

        out.update(
            {
                "smaa_3sigma": smaa_3sigma,
                "smia_3sigma": smia_3sigma,
                "theta_3sigma": theta,
                "lov_pa": lov_pa,
            }
        )

    return out
