"""Detection probability: P_det = P_pos * P_mag.

P_pos : probability that the true position (2D Gaussian built from the
        propagated 3-sigma uncertainty ellipse) is inside the image at the
        start and at the end of the exposure.
P_mag : probability that the true magnitude (Gaussian around V_trailing, width
        sigma_V) is brighter than the limiting magnitude. sigma_V is either one
        number for every pair or, with --sigmav model, computed per pair by
        predicted_magnitude_sigma().
"""

import astropy.units as u
import numpy as np
from scipy.stats import multivariate_normal, norm

from .config import (
    ELLIPSE_NSIGMA,
    LIGHTCURVE_AMPLITUDE_MAG,
    LIGHTCURVE_PHASE_SLOPE_PER_DEG,
    SIGMA_G,
    SIGMA_H_MAG,
    SIGMA_V_MINUS_FILTER,
    V_MINUS_FILTER,
)
from .propagator.magnitude import hg_apparent_magnitude

MIN_VARIANCE = 1e-6   # pixel^2, avoids singular covariances for tiny ellipses


def pixel_covariance(sigma_a, sigma_b, angle_deg):
    """Covariance matrix (pixel^2) of a Gaussian whose 1-sigma ellipse has
    semi-axes sigma_a, sigma_b (pixels) and major axis at angle_deg
    (CCW from +x)."""
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, -s], [s, c]])
    return rot @ np.diag([sigma_a**2, sigma_b**2]) @ rot.T

def bounds_inside_both_ends(nx, ny, dx, dy):
    """Rectangle (xmin, xmax, ymin, ymax) of the start position for which the object is inside the image
    both at the start and at the end of the exposure.
    The object moves by (dx,dy) pixels during the exposure. It is inside the image at the start if xmin <= x <= xmax (same for y),
    and at the end if xmin <= x+dx <= xmax. Both conditions together give x in [max(xmin, xmin-dx), min(xmax, xmax-dx)]: the image rectangle 
    intersected with itself shifted back by the motion, which is again a rectangle. 
    """
    xmin, xmax, ymin, ymax = -0.5, nx-0.5, -0.5, ny - 0.5
    return (max(xmin,xmin-dx), min(xmax, xmax-dx),
            max(ymin, ymin-dy), min(ymax, ymax-dy))

def position_probability(mu, cov, xmin, xmax, ymin, ymax):
    """Probability that a 2D Gaussian (mean mu, covariance cov, in pixels)
    falls inside the rectangle xmin <= x <= xmax, ymin <= y <= ymax. 
    Uses inclusion-exclusion on the bivariate CDF
    """
    if xmax <= xmin or ymax <= ymin:
        return 0.0
    cov = np.asarray(cov, dtype=float) + MIN_VARIANCE*np.eye(2)
   
    def cdf(x, y):
        # Very elongated but valid uncertainty ellipses can be numerically
        # singular at pixel precision. Their covariance is positive
        # semidefinite, so let SciPy evaluate the degenerate limit.
        return multivariate_normal.cdf(
            [x, y], mean=mu, cov=cov, allow_singular=True
        )

    p = cdf(xmax, ymax) - cdf(xmin, ymax) - cdf(xmax, ymin) + cdf(xmin, ymin)
    return p


def magnitude_probability(v, v_lim, sigma_v):
    """P(V_true <= V_lim) for V_true ~ N(v, sigma_v^2). NaN if v is NaN."""
    return norm.cdf((v_lim - v) / sigma_v)


def filter_colour(filter_name):
    """V - m colour of the filter (config.V_MINUS_FILTER); raises if it is not listed."""
    if filter_name not in V_MINUS_FILTER:
        raise ValueError(
            f"no V - m colour for filter {filter_name!r}: add it to V_MINUS_FILTER in "
            f"jpod/config.py (listed: {', '.join(V_MINUS_FILTER)})"
        )
    return V_MINUS_FILTER[filter_name]


def predicted_magnitude_sigma(G, phase_angle_deg, sigma_h_mag, sigma_g,
                              lightcurve_amplitude_mag, lightcurve_phase_slope_per_deg,
                              sigma_colour_mag):
    """Standard deviation [mag] of the predicted magnitude of each pair.

    sigma^2 = sigma_h^2 + sigma_G_term^2 + sigma_lc^2 + sigma_colour^2, with
    sigma_G_term = |V(G + sigma_g) - V(G - sigma_g)| / 2 at the phase angle (the
    H,G function of propagator/magnitude.py; H, r and Delta cancel), and
    sigma_lc = A / (2 sqrt 2), A = lightcurve_amplitude_mag
    * (1 + lightcurve_phase_slope_per_deg * alpha): the standard deviation of a
    sinusoid of peak-to-peak amplitude A at a random rotational phase. Pass
    sigma_colour_mag = 0 when no colour is applied. See config.py for the values.
    """
    G = np.asarray(G, dtype=float)
    alpha_deg = np.asarray(phase_angle_deg, dtype=float)
    if G.shape != alpha_deg.shape:
        raise ValueError(f"G {G.shape} and phase angle {alpha_deg.shape} differ in shape")
    for name, value in (("sigma_h_mag", sigma_h_mag), ("sigma_g", sigma_g),
                        ("lightcurve_amplitude_mag", lightcurve_amplitude_mag),
                        ("lightcurve_phase_slope_per_deg", lightcurve_phase_slope_per_deg),
                        ("sigma_colour_mag", sigma_colour_mag)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {value}")
    finite = np.isfinite(G) & np.isfinite(alpha_deg)
    sigma = np.full(G.shape, np.nan)
    g, a = G[finite], alpha_deg[finite]
    ones = np.ones_like(g)
    sigma_g_term = np.abs(hg_apparent_magnitude(0.0 * ones, g + sigma_g, ones, ones, a)
                          - hg_apparent_magnitude(0.0 * ones, g - sigma_g, ones, ones, a)) / 2.0
    amplitude = lightcurve_amplitude_mag * (1.0 + lightcurve_phase_slope_per_deg * a)
    sigma_lc = amplitude / (2.0 * np.sqrt(2.0))
    sigma[finite] = np.sqrt(sigma_h_mag**2 + sigma_g_term**2 + sigma_lc**2 + sigma_colour_mag**2)
    if not np.all(np.isfinite(sigma[finite])):
        bad = np.flatnonzero(finite)[~np.isfinite(sigma[finite])]
        raise ValueError(f"sigma_V is not finite for rows {bad[:10].tolist()} "
                         f"(phase angles {alpha_deg[bad[:10]].tolist()} deg)")
    return sigma


def _plain(column):
    """Column -> float array, with masked values replaced by NaN."""
    values = column.value if isinstance(column, u.Quantity) else column
    return np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)


def add_detection_probability(table, info, v_lim, m_lim, sigma_v):
    """Add the columns sigma_V, P_pos, P_mag and P_det.

    sigma_v is the standard deviation [mag] of the predicted magnitude, the same
    for every pair, or "model" for predicted_magnitude_sigma() per pair (needs
    the G and phase_angle columns; adds the colour spread SIGMA_V_MINUS_FILTER of
    the image's filter when comparing with MAGLIM).

    The table needs x_pix, y_pix and x_pix_end, y_pix_end (positions at the
    start and end of the exposure, from filter_in_image), the 3-sigma ellipse
    (SMAA_3sigma, SMIA_3sigma, ellipse_angle), V and V_trailing. P_pos is the
    probability of being inside the image at both times. P_mag uses V_trailing,
    or V where V_trailing is NaN (no FWHM). It is compared with the header
    limit m_lim (in the image's filter, after the V - filter colour) or,
    without one, with the V-band limit v_lim. Objects with unknown V get NaN in P_mag and P_det.
    """
    scale = info.pixel_scale
    n = len(table)

    x = _plain(table["x_pix"])
    y = _plain(table["y_pix"])
    x_end = _plain(table["x_pix_end"])
    y_end = _plain(table["y_pix_end"])
    a = u.Quantity(table["SMAA_3sigma"]).to_value(u.arcsec) / ELLIPSE_NSIGMA / scale
    b = u.Quantity(table["SMIA_3sigma"]).to_value(u.arcsec) / ELLIPSE_NSIGMA / scale
    ang = u.Quantity(table["ellipse_angle"]).to_value(u.deg)

    p_pos = np.empty(n)
    for i in range(n):
        cov = pixel_covariance(a[i], b[i], ang[i])
        # Gaussian centered on the start position; the area to integrate is the set of start positions that keep the object inside
        # the image until the end of the exposure
        bounds = bounds_inside_both_ends(info.nx, info.ny,
                                         x_end[i]-x[i], y_end[i]-y[i])
        p_pos[i] = position_probability((x[i], y[i]), cov, *bounds)

    visual_magnitude = _plain(table["V"])
    trail_adjusted_magnitude = _plain(table["V_trailing"])
    magnitude_for_probability = np.where(
        np.isfinite(trail_adjusted_magnitude), trail_adjusted_magnitude, visual_magnitude
    )
    if sigma_v == "model":
        if m_lim is not None:
            if info.filter_name not in SIGMA_V_MINUS_FILTER:
                raise ValueError(
                    f"no colour spread for filter {info.filter_name!r}: add it to "
                    f"SIGMA_V_MINUS_FILTER in jpod/config.py (listed: {', '.join(SIGMA_V_MINUS_FILTER)})"
                )
            sigma_colour = SIGMA_V_MINUS_FILTER[info.filter_name]
        else:
            sigma_colour = 0.0  # V-band limit: no colour conversion
        sigma = predicted_magnitude_sigma(
            _plain(table["G"]), u.Quantity(table["phase_angle"]).to_value(u.deg),
            SIGMA_H_MAG, SIGMA_G, LIGHTCURVE_AMPLITUDE_MAG, LIGHTCURVE_PHASE_SLOPE_PER_DEG,
            sigma_colour,
        )
        missing = np.isfinite(magnitude_for_probability) & ~np.isfinite(sigma)
        if np.any(missing):
            raise ValueError(f"{int(missing.sum())} pairs have a magnitude but no G or phase "
                             f"angle for sigma_V, e.g. {table['Name'][np.flatnonzero(missing)[0]]}")
    else:
        if not (np.isfinite(sigma_v) and sigma_v > 0):
            raise ValueError(f"sigma_v must be a positive number or 'model', got {sigma_v!r}")
        sigma = np.full(n, float(sigma_v))

    if m_lim is not None:
        # The header limit is in the image's filter: compare m = V - (V - m). A
        # constant shift leaves the Gaussian width unchanged.
        filter_magnitude = magnitude_for_probability - filter_colour(info.filter_name)
        p_mag = magnitude_probability(filter_magnitude, m_lim, sigma)
    else:
        p_mag = magnitude_probability(magnitude_for_probability, v_lim, sigma)

    table["sigma_V"] = sigma * u.mag
    table["sigma_V"].info.format = ".3g"
    table["P_pos"] = p_pos
    table["P_mag"] = p_mag
    table["P_det"] = p_pos * p_mag
    for name in ("P_pos", "P_mag", "P_det"):
        table[name].info.format = ".3g"
    return table
