"""Predicted apparent V magnitude from the IAU H,G system (Bowell et al. 1989).

V = H + 5 log10(r Delta) - 2.5 log10[(1 - G) Phi1(alpha) + G Phi2(alpha)]

with r and Delta in au. Phi1 and Phi2 use the full Bowell et al. (1989, Eq. A4)
form, with the weighting W = exp(-90.56 tan^2(alpha/2)), as in sbpy
(`sbpy.photometry.HG`). At alpha >= 5 deg it differs from the simplified
two-exponential form (A1=3.33, B1=0.63, A2=1.87, B2=1.22) by <= 0.02 mag, and
by <= 0.003 mag at 20-140 deg.

The H,G relation was fitted for alpha <= 120 deg. Above that, V is an
extrapolation, which is why callers keep the phase angle beside V.
"""

import numpy as np

# Bowell et al. (1989) Eq. A4 coefficients: index 0 -> Phi1, index 1 -> Phi2.
_A = (3.332, 1.862)
_B = (0.631, 1.218)
_C = (0.986, 0.238)
_W_COEFF = 90.56


def _bowell_phi(phase_angle_rad, index):
    alpha = np.asarray(phase_angle_rad, dtype=float)
    sin_a = np.sin(alpha)
    tan_half = np.tan(alpha / 2.0)
    weight = np.exp(-_W_COEFF * tan_half**2)
    phi_small = 1.0 - _C[index] * sin_a / (0.119 + 1.341 * sin_a - 0.754 * sin_a**2)
    phi_large = np.exp(-_A[index] * tan_half**_B[index])
    return weight * phi_small + (1.0 - weight) * phi_large


def hg_apparent_magnitude(H, G, r_au, delta_au, phase_angle_deg):
    """Apparent V magnitude (airless, no lightcurve) from H, G and geometry."""
    H = np.asarray(H, dtype=float)
    G = np.asarray(G, dtype=float)
    r_au = np.asarray(r_au, dtype=float)
    delta_au = np.asarray(delta_au, dtype=float)
    alpha_deg = np.asarray(phase_angle_deg, dtype=float)
    if np.any(r_au <= 0) or np.any(delta_au <= 0):
        raise ValueError("r and Delta must be positive")
    if np.any((alpha_deg < 0) | (alpha_deg > 180)):
        raise ValueError("phase angle must be in [0, 180] deg")
    alpha = np.radians(alpha_deg)
    reduced = (1.0 - G) * _bowell_phi(alpha, 0) + G * _bowell_phi(alpha, 1)
    with np.errstate(divide="ignore"):
        # At alpha = 180 deg the illuminated fraction is zero: V = +inf (invisible).
        return H + 5.0 * np.log10(r_au * delta_au) - 2.5 * np.log10(reduced)


def photometric_geometry(r_ast_helio_emit, r_obs_helio):
    """Heliocentric distance r, observer distance Delta [au] and phase angle [deg].

    ``r_ast_helio_emit`` is the asteroid's heliocentric position at light-emission
    time (t - tau); ``r_obs_helio`` is the observer's at reception time t. This is
    the light-time-aberrated convention of JPL Horizons quantities 19, 20 and 24.
    """
    r_vec = np.asarray(r_ast_helio_emit, dtype=float)
    to_observer = np.asarray(r_obs_helio, dtype=float) - r_vec
    r = np.linalg.norm(r_vec, axis=-1)
    delta = np.linalg.norm(to_observer, axis=-1)
    # Angle at the asteroid between the Sun direction (-r_vec) and the observer direction.
    cos_alpha = np.sum(-r_vec * to_observer, axis=-1) / (r * delta)
    phase = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))
    return r, delta, phase
