"""Overlap filter for objects far from the image (large 3-sigma ellipses).

    python -m pytest validation/check_far_field.py -q

A T80Cam TPV WCS (validation/header_example.txt) cannot be inverted far from
the image: world_to_pixel returns NaN beyond ~4 deg. Objects whose nominal
position is that far but whose 3-sigma ellipse reaches the image must still get
a finite ellipse angle and pixel position (from the undistorted WCS), be kept
when the ellipse points at the image and dropped when it does not. Near the
image nothing changes.
"""
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_synthetic_fits import header_from_dump  # noqa: E402

from jpod.config import OBSCODES_JSON  # noqa: E402
from jpod.image_geometry import (  # noqa: E402
    add_ellipse_image_angle, filter_in_image, load_image, sky_direction_angle, undistorted_wcs,
)

HEADER = Path(__file__).resolve().parent / "header_example.txt"


@pytest.fixture(scope="module")
def info(tmp_path_factory):
    header = header_from_dump(HEADER)
    header["NAXIS1"], header["NAXIS2"] = 1501, 1401     # small image, same WCS
    header["CRPIX1"], header["CRPIX2"] = 751.0, 701.0
    path = tmp_path_factory.mktemp("far") / "img.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((1401, 1501), np.float32), header,
                                                    name="IMAGE")]).writeto(path)
    return load_image(str(path), "Z32", None, None, OBSCODES_JSON, read_data=False)


def _table(info, seps_deg, offset_pa_deg, smaa_deg, towards):
    pos = [info.center.directional_offset_by(pa * u.deg, s * u.deg)
           for s, pa in zip(seps_deg, offset_pa_deg)]
    lov = [(p.position_angle(info.center).deg + (0 if t else 90)) % 180 for p, t in zip(pos, towards)]
    t = QTable()
    t["Name"] = [f"obj{i}" for i in range(len(pos))]
    t["RA"] = [p.ra.deg for p in pos] * u.deg
    t["DEC"] = [p.dec.deg for p in pos] * u.deg
    t["RA_end"], t["DEC_end"] = t["RA"], t["DEC"]
    t["SMAA_3sigma"] = np.asarray(smaa_deg) * u.deg.to(u.arcsec) * u.arcsec
    t["SMIA_3sigma"] = t["SMAA_3sigma"] / 10
    t["LOV_PA"] = lov * u.deg
    return t


def test_tpv_wcs_fails_far_away(info):
    far = info.center.directional_offset_by(30 * u.deg, 6 * u.deg)
    assert not np.isfinite(info.wcs.world_to_pixel(far)[0])
    assert np.isfinite(undistorted_wcs(info).world_to_pixel(far)[0])


def test_undistorted_wcs_matches_near_centre(info):
    lin = undistorted_wcs(info)
    for sep in (0.01, 0.05, 0.1):
        p = info.center.directional_offset_by(40 * u.deg, sep * u.deg)
        d = np.hypot(*(np.subtract(info.wcs.world_to_pixel(p), lin.world_to_pixel(p))))
        assert d < 1.0, (sep, d)


def test_far_objects_kept_or_dropped(info):
    t = _table(info, [5, 8, 20, 6], [10, 200, 300, 120], [6, 9, 25, 3], [True, True, True, False])
    add_ellipse_image_angle(t, info)
    assert np.isfinite(t["ellipse_angle"].value).all()
    kept = filter_in_image(t, info)
    assert list(kept["Name"]) == ["obj0", "obj1", "obj2"]
    assert np.isfinite(kept["x_pix"]).all() and np.isfinite(kept["y_pix"]).all()


def test_near_objects_unchanged(info):
    # within FAR_FIELD_RADII (1.5) image radii (0.16 deg for this 1501 x 1401 image)
    t = _table(info, [0.0, 0.05, 0.2], [0, 90, 200], [0.001, 0.01, 0.2], [True, True, True])
    add_ellipse_image_angle(t, info)
    coords = SkyCoord(t["RA"], t["DEC"])
    expected = sky_direction_angle(info.wcs, coords, t["LOV_PA"]) % 180
    np.testing.assert_allclose(t["ellipse_angle"].value, expected, atol=1e-12)
    kept = filter_in_image(t, info)
    x, y = info.wcs.world_to_pixel(coords)
    np.testing.assert_allclose(kept["x_pix"], x, atol=1e-9)
    np.testing.assert_allclose(kept["y_pix"], y, atol=1e-9)
