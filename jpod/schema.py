"""Shared column names and units of the per-image results table."""

import numpy as np
import astropy.units as u


RA_RATE_COLUMN = "RA_cosdec_rate"
DEC_RATE_COLUMN = "DEC_rate"
RATE_UNIT = u.arcsec / u.hour


def sky_speed(ra_cosdec_rate, dec_rate):
    """Return speed from east/north tangent-plane components.

    The RA component already includes cos(DEC), so applying another cosine
    here would incorrectly reduce the eastward motion a second time.
    """
    return np.hypot(ra_cosdec_rate, dec_rate)
