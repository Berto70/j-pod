"""V-band images use the same native-filter limit as the other filters.

    pytest validation/check_vband_limit.py
"""
import numpy as np
import pytest

from jpod.config import (
    MAGLIM_CALIBRATION,
    SIGMA_V_MINUS_FILTER,
    TAXON_FRACTIONS,
    V_MINUS_FILTER,
)
from jpod.detection import filter_colours
from jpod.fits_header.metadata import canonical_filter_name


@pytest.mark.parametrize("name", ["V", "v", "Johnson V", "johnson-v", "Bessell_V", "V band"])
def test_v_spellings_share_one_key(name):
    assert canonical_filter_name(name) == "V"


def test_other_filters_unchanged():
    assert canonical_filter_name("rSDSS") == "rSDSS"
    assert canonical_filter_name(None) is None


def test_v_has_zero_colour_and_no_colour_spread():
    colours, fractions = filter_colours("V", V_MINUS_FILTER, TAXON_FRACTIONS)
    assert np.all(colours == 0.0)
    assert fractions.sum() == pytest.approx(1.0)
    assert SIGMA_V_MINUS_FILTER["V"] == 0.0


def test_v_uses_the_2fwhm_calibration():
    # The completeness offset and width were calibrated on rSDSS (J-VAR), not on V.
    assert "2FWHM" in MAGLIM_CALIBRATION
