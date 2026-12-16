"""Native-filter limit in a 2xFWHM aperture, calibrated like MAGLIM.

    python -m pytest validation/check_native_limit_2fwhm.py -q

calculate_native_limiting_magnitude must give the dept2fwhm depth (5 sigma of the
pixel noise in a 2xFWHM-diameter aperture, header FWHM) and add_detection_probability
must treat it exactly like a header MAGLIM with MAGLIMAP = 2FWHM. Data check on real
frames: validation/check_native_limit.py.
"""
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable

from jpod.config import MAGLIM_CALIBRATION, NATIVE_LIMIT_SNR
from jpod.detection import add_detection_probability
from jpod.photometric_calibration import calculate_native_limiting_magnitude

PIXEL_SCALE = 0.5563          # arcsec / px, T80Cam
ZP = 27.5                     # mag, image units per exposure
SIGMA_PIX = 12.0              # sky noise per pixel, image units


def image(fwhm_arcsec):
    header_fwhm = None if fwhm_arcsec is None else fwhm_arcsec / PIXEL_SCALE
    return SimpleNamespace(image_unit_kind="adu", image_unit_reason=None,
                           pixel_scale=PIXEL_SCALE, header_fwhm=header_fwhm)


def limit(fwhm_arcsec, snr=NATIVE_LIMIT_SNR):
    return calculate_native_limiting_magnitude(image(fwhm_arcsec), SimpleNamespace(noise=SIGMA_PIX), ZP, snr)


@pytest.mark.parametrize("fwhm_arcsec", [0.8, 1.2, 2.0, 4.0])
def test_analytic_2fwhm_depth(fwhm_arcsec):
    result = limit(fwhm_arcsec)
    fwhm_px = fwhm_arcsec / PIXEL_SCALE
    expected = ZP - 2.5 * np.log10(5.0 * SIGMA_PIX * np.sqrt(np.pi * fwhm_px**2))
    assert result.value == pytest.approx(expected, abs=1e-12)
    assert result.aperture == "2FWHM"
    assert result.fwhm_pixels == pytest.approx(fwhm_px)
    assert result.aperture_area_pixels == pytest.approx(np.pi * fwhm_px**2)


@pytest.mark.parametrize("fwhm_arcsec", [0.8, 1.5, 3.0, 4.0])
def test_relation_to_the_3arcsec_depth(fwhm_arcsec):
    # The J-VAR CSV identity: dept2fwhm - depth3arc5s = -2.5 log10(2 FWHM / 3").
    depth_3arcsec = ZP - 2.5 * np.log10(5.0 * SIGMA_PIX * np.sqrt(np.pi * (1.5 / PIXEL_SCALE) ** 2))
    assert limit(fwhm_arcsec).value - depth_3arcsec == pytest.approx(
        -2.5 * np.log10(2 * fwhm_arcsec / 3.0), abs=1e-12)


def test_calibration_and_snr_are_consistent():
    assert NATIVE_LIMIT_SNR == 5.0            # dept2fwhm is a 5-sigma depth
    assert "2FWHM" in MAGLIM_CALIBRATION


def test_no_header_fwhm_is_unavailable():
    result = limit(None)
    assert result.value is None
    assert "header FWHM" in result.unavailable_reason


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_bad_header_fwhm_raises(bad):
    info = image(1.0)
    info.header_fwhm = bad
    with pytest.raises(ValueError, match="header FWHM"):
        calculate_native_limiting_magnitude(info, SimpleNamespace(noise=SIGMA_PIX), ZP, 5.0)


def pairs():
    n = 5
    return QTable({
        "Name": [f"obj{i}" for i in range(n)],
        "x_pix": np.full(n, 500.0), "y_pix": np.full(n, 500.0),
        "x_pix_end": np.full(n, 505.0), "y_pix_end": np.full(n, 500.0),
        "SMAA_3sigma": np.full(n, 3.0) * u.arcsec, "SMIA_3sigma": np.full(n, 2.0) * u.arcsec,
        "ellipse_angle": np.zeros(n) * u.deg,
        "V": np.array([19.0, 20.5, 21.0, 21.5, 22.5]) * u.mag,
        "V_trailing": np.array([19.1, 20.6, 21.1, 21.6, 22.6]) * u.mag,
    })


def detection_info():
    return SimpleNamespace(pixel_scale=PIXEL_SCALE, nx=1000, ny=1000, filter_name="rSDSS",
                           header_lim_mag_aperture="2FWHM")


def test_calculated_limit_is_calibrated_like_header_maglim():
    m_lim = 21.0
    header = add_detection_probability(pairs(), detection_info(), 21.5, m_lim, 0.3, "header")
    calculated = add_detection_probability(pairs(), detection_info(), 21.5, m_lim, 0.3,
                                           "calculated", "2FWHM")
    np.testing.assert_array_equal(np.asarray(header["P_mag"]), np.asarray(calculated["P_mag"]))
    # and the calibration is really applied: the uncalibrated threshold differs
    offset = MAGLIM_CALIBRATION["2FWHM"]["m50_offset_mag"]
    shifted = add_detection_probability(pairs(), detection_info(), 21.5, m_lim + offset, 0.3, "header")
    assert not np.allclose(np.asarray(shifted["P_mag"]), np.asarray(calculated["P_mag"]))


def test_calculated_limit_needs_its_aperture():
    with pytest.raises(ValueError, match="m_lim_aperture"):
        add_detection_probability(pairs(), detection_info(), 21.5, 21.0, 0.3, "calculated")
    with pytest.raises(ValueError, match="no calibration"):
        add_detection_probability(pairs(), detection_info(), 21.5, 21.0, 0.3, "calculated", "3ARC")
