"""Detection probability: P_det = P_pos * P_mag.

P_pos : probability that the true position (2D Gaussian built from the
        propagated 3-sigma uncertainty ellipse) is inside the image at the
        start and at the end of the exposure.
P_mag : probability that the true magnitude (Gaussian around V_trailing, width
        sigma_V) is brighter than the limiting magnitude.
"""

import astropy.units as u
import numpy as np
from scipy.stats import multivariate_normal, norm

from .config import ELLIPSE_NSIGMA, V_MINUS_FILTER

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


def _plain(column):
    """Column -> float array, with masked values replaced by NaN."""
    values = column.value if isinstance(column, u.Quantity) else column
    return np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)


def add_detection_probability(table, info, v_lim, m_lim, sigma_v):
    """Add the columns P_pos, P_mag and P_det.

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
    if m_lim is not None:
        # The header limit is in the image's filter: compare m = V - (V - m). A
        # constant shift leaves the Gaussian width unchanged.
        filter_magnitude = magnitude_for_probability - filter_colour(info.filter_name)
        p_mag = magnitude_probability(filter_magnitude, m_lim, sigma_v)
    else:
        p_mag = magnitude_probability(magnitude_for_probability, v_lim, sigma_v)

    table["P_pos"] = p_pos
    table["P_mag"] = p_mag
    table["P_det"] = p_pos * p_mag
    for name in ("P_pos", "P_mag", "P_det"):
        table[name].info.format = ".3g"
    return table
