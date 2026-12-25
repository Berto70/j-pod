"""Checks of the taxonomic colour mixture in P_mag (pytest validation/check_colour_mixture.py)."""
import numpy as np
import pytest
from scipy.stats import norm

from jpod import config
from jpod.detection import (
    filter_colours,
    maglim_calibration,
    magnitude_probability,
    mixture_magnitude_probability,
)

V = np.array([18.0, 20.5, 21.0, 21.6, 23.0, np.nan])
M_LIM = 21.2
SIGMA = np.array([0.2, 0.3, 0.35, 0.4, 0.3, 0.3])


def test_one_complex_is_the_single_colour_formula():
    p = mixture_magnitude_probability(V, M_LIM, SIGMA, np.array([0.23]), np.array([1.0]))
    np.testing.assert_allclose(p, magnitude_probability(V - 0.23, M_LIM, SIGMA), equal_nan=True)


def test_equal_colours_reduce_to_one_colour():
    p = mixture_magnitude_probability(V, M_LIM, SIGMA, np.array([0.2, 0.2, 0.2]), np.array([0.5, 0.3, 0.2]))
    np.testing.assert_allclose(p, magnitude_probability(V - 0.2, M_LIM, SIGMA), equal_nan=True)


def test_mixture_is_weighted_sum_and_bounded():
    c, f = filter_colours("rSDSS", config.V_MINUS_FILTER, config.TAXON_FRACTIONS)
    p = mixture_magnitude_probability(V, M_LIM, SIGMA, c, f)
    expected = sum(fk * norm.cdf((M_LIM - (V - ck)) / SIGMA) for ck, fk in zip(c, f))
    np.testing.assert_allclose(p, expected, equal_nan=True)
    ok = np.isfinite(p)
    assert np.all((p[ok] >= 0) & (p[ok] <= 1))
    assert np.isnan(p[-1])
    # bluer colour (C) means a fainter magnitude in the filter: P lies between the two extremes
    lo = magnitude_probability(V - c.min(), M_LIM, SIGMA)
    hi = magnitude_probability(V - c.max(), M_LIM, SIGMA)
    assert np.all((p[ok] >= lo[ok] - 1e-12) & (p[ok] <= hi[ok] + 1e-12))


def test_config_values():
    c, f = filter_colours("rSDSS", config.V_MINUS_FILTER, config.TAXON_FRACTIONS)
    assert abs(f.sum() - 1) < 1e-12
    mean = float(np.sum(c * f))
    assert 0.23 < mean < 0.25  # observed-fraction mean V - r ~ 0.24


def test_gri_colours_are_consistent():
    # V - g and V - r come from the same g - r (Lupton 2005): V - g = V - r - (g - r)
    for k in config.TAXON_FRACTIONS:
        g_minus_r = (config.V_MINUS_FILTER["rSDSS"][k] + 0.0038) / 0.4216
        assert config.V_MINUS_FILTER["gSDSS"][k] == pytest.approx(-0.5784 * g_minus_r - 0.0038, abs=0.01)
    for name in ("gSDSS", "rSDSS", "iSDSS"):
        filter_colours(name, config.V_MINUS_FILTER, config.TAXON_FRACTIONS)
        assert config.SIGMA_V_MINUS_FILTER[name] > 0


def test_same_limit_goes_deepest_in_i_and_shallowest_in_g():
    # asteroids are redder than V - m = 0: at equal depth, i > r > g in P_mag
    # (V = 18 left out: P_mag = 1 in every filter)
    p = {name: mixture_magnitude_probability(
            V[1:-1], M_LIM, SIGMA[1:-1], *filter_colours(name, config.V_MINUS_FILTER, config.TAXON_FRACTIONS))
         for name in ("gSDSS", "rSDSS", "iSDSS")}
    assert np.all(p["iSDSS"] > p["rSDSS"]) and np.all(p["rSDSS"] > p["gSDSS"])


def test_m50_offset_per_filter():
    # J-PLUS M50S - DEPTH2FWHM5S (25 Dec 2026) + 0.359 (g), 0.337 (i); other filters keep the rSDSS value
    assert maglim_calibration("2FWHM", "gSDSS") == (0.23, 0.18)
    assert maglim_calibration("2FWHM", "rSDSS") == (0.18, 0.18)
    assert maglim_calibration("2FWHM", "iSDSS") == (0.12, 0.18)
    assert maglim_calibration("2FWHM", "V") == (0.18, 0.18)
    with pytest.raises(ValueError, match="no calibration"):
        maglim_calibration("3ARC", "gSDSS")


@pytest.mark.parametrize("colours,fractions,match", [
    ({"rSDSS": {"S": 0.26}}, {"S": 0.6, "C": 0.4}, "must be the same"),
    ({"rSDSS": {"S": 0.26, "C": 0.19}}, {"S": 0.6, "C": 0.3}, "sum to 1"),
    ({"rSDSS": {"S": 0.26, "C": 0.19}}, {"S": 1.0, "C": 0.0}, "positive"),
    ({"gSDSS": {"S": 0.26}}, {"S": 1.0}, "no V - m colour"),
])
def test_bad_configuration_raises(colours, fractions, match):
    with pytest.raises(ValueError, match=match):
        filter_colours("rSDSS", colours, fractions)
