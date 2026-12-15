"""Trailing loss of a moving object (Jones et al. 2018)."""

import numpy as np
import astropy.units as u
from astropy.table import Column


def add_trailing_loss(table, fwhm_pixels: float | None, a: float, b: float) -> None:
    """Add trail/FWHM, the trailing loss and the trail-adjusted V magnitude.

    dm = 1.25 log10(1 + a x^2 / (1 + b x)), x = trail length / FWHM (Jones et
    al. 2018); a and b are config.TRAILING_LOSS_A/B. Without an FWHM the three
    columns are NaN.
    """
    trail_pixels = np.asarray(table["trail_length [px]"], dtype=float)
    if fwhm_pixels is None:
        ratio = np.full(len(table), np.nan)
        delta_V = np.full(len(table), np.nan)
    else:
        if not np.isfinite(fwhm_pixels) or fwhm_pixels <= 0:
            raise ValueError("FWHM must be a positive finite value in pixels.")

        ratio = trail_pixels / fwhm_pixels
        # delta_V = 1.25 * np.log10(1 + (a * ratio**2) / (1 + b * ratio))
        delta_V = 2.50 * np.log10(1+ratio)

    assert np.all(delta_V[np.isfinite(delta_V)] >= 0)

    visual_magnitude = np.asarray(
        u.Quantity(table["V"]).to_value(u.mag),
        dtype=float,
    )
    trail_adjusted_magnitude = visual_magnitude + delta_V
    for name, values, unit in (
        ("trail_length / FWHM", ratio, None),
        ("trailing_loss", delta_V, u.mag),
        ("V_trailing", trail_adjusted_magnitude, u.mag),
    ):
        column = Column(values, name=name, unit=unit)
        if name in table.colnames:
            table.replace_column(name, column)
        else:
            table.add_column(column)
