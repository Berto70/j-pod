"""Checks of j-pod-cutouts on synthetic T80Cam images (header of
validation/header_example.txt, shrunk to 1501 x 1401 pixels, Gaussian noise and
injected point sources at known sky positions).

    python -m pytest validation/check_cutouts.py -q

What is checked:
* the display orientation (exact flips/turns) against eight WCS orientations, and
  the array and point transforms against each other;
* that a source injected at the predicted position lands where the overlay puts
  it, and that sources injected 30" North and 30" East of it appear above and to
  the left in the PNG;
* the cutout box: minimum side, ellipse and motion extent, clipping at the edge
  (NaN pixels, alpha 0), and the skip of oversized boxes;
* that an ellipse spanning two abutting images of one night gives one cutout in
  each and a mosaic of both, with sources at their sky positions and each image's
  sky removed; that repeated exposures of one field (also offset by 45 px, with
  only slivers on the grid) are not mosaicked; the night label;
* the WCS of the written FITS cutout (TPV) against the image's, offset by the origin;
* the stretch limits against an independent implementation of Sect. 2.4.
"""
import importlib.util
import json
from pathlib import Path

import astropy.units as u
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable
from astropy.time import Time
from astropy.wcs import WCS
from PIL import Image

from jpod import cutouts
from jpod.config import CUTOUT_MIN_SIDE_PX, CUTOUT_PADDING_ARCSEC
from jpod.output import save_table_csv

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_synthetic_fits", HERE / "make_synthetic_fits.py")
make_synthetic_fits = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_synthetic_fits)

NX, NY = 1501, 1401
SKY, NOISE = 224.0, 15.8       # ADU, as make_synthetic_fits
FWHM_PX, AMPLITUDE = 3.0, 3000.0
TEST_MAX_SIDE_PX = 1800


def small_header(crval=None, shift_hours=0.0):
    header = make_synthetic_fits.header_from_dump(HERE / "header_example.txt")
    header["NAXIS1"], header["NAXIS2"] = NX, NY
    header["CRPIX1"], header["CRPIX2"] = (NX + 1) / 2, (NY + 1) / 2
    if crval is not None:
        header["CRVAL1"], header["CRVAL2"] = crval
    for card in ("DATE-OBS", "DATE-END"):
        header[card] = (Time(header[card]) + shift_hours * u.hour).isot
    return header


def write_image(path, header, sources, seed, sky=SKY):
    """Noise image with Gaussian point sources at the given sky positions."""
    rng = np.random.default_rng(seed)
    data = rng.normal(sky, NOISE, size=(NY, NX))
    wcs = WCS(header)
    yy, xx = np.mgrid[0:NY, 0:NX]
    sigma = FWHM_PX / 2.3548
    for coord in sources:
        x, y = wcs.world_to_pixel(coord)
        data += AMPLITUDE * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    hdu = fits.ImageHDU(data=data.astype(np.float32), header=header, name="IMAGE")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    return wcs


# Image conditions of the synthetic tables (j-pod >= 0.7.4 columns); imgA2 and
# imgA3 are written without them, as by an older j-pod.
CONDITIONS = {"imgA": {"exptime": 40.0, "FWHM": 1.23, "m50": 20.70, "m_lim_source": "header",
                       "trailing_loss": 0.12},
              "imgB": {"exptime": 10.0, "FWHM": 1.60, "m50": 20.10, "m_lim_source": "calculated",
                       "trailing_loss": 0.05}}


def write_table(path, rows, conditions=None):
    """A result table in j-pod's CSV format (save_table_csv), with the image
    conditions of main.add_image_conditions when given."""
    table = QTable()
    table["Name"] = [r["Name"] for r in rows]
    for name, unit in (("RA", u.deg), ("DEC", u.deg), ("RA_end", u.deg), ("DEC_end", u.deg),
                       ("SMAA_3sigma", u.arcsec), ("SMIA_3sigma", u.arcsec), ("LOV_PA", u.deg),
                       ("V", u.mag)):
        table[name] = [r[name] for r in rows] * unit
    table["P_pos"] = [r["P_pos"] for r in rows]
    table["P_mag"] = [r["P_det"] / r["P_pos"] for r in rows]     # P_det = P_pos * P_mag
    table["P_det"] = [r["P_det"] for r in rows]
    if conditions is not None:
        n = len(rows)
        table["exptime"] = np.full(n, conditions["exptime"]) * u.s
        table["FWHM"] = np.full(n, conditions["FWHM"]) * u.arcsec
        table["m50"] = np.full(n, conditions["m50"]) * u.mag
        table["m_lim_source"] = np.full(n, conditions["m_lim_source"])
        table["trailing_loss"] = np.full(n, conditions["trailing_loss"]) * u.mag
    save_table_csv(table, str(path.parent), path.name, table.colnames)


def row(name, start, end, smaa, smia, pa, p_pos=0.9, p_det=0.5):
    return {"Name": name, "RA": start.ra.deg, "DEC": start.dec.deg, "RA_end": end.ra.deg,
            "DEC_end": end.dec.deg, "SMAA_3sigma": smaa, "SMIA_3sigma": smia, "LOV_PA": pa,
            "V": 19.0, "P_pos": p_pos, "P_det": p_det}


def brightest(display, near, radius):
    """(column, row) of the brightest pixel within radius of near."""
    c0, r0 = int(round(near[0])), int(round(near[1]))
    box = display[r0 - radius: r0 + radius + 1, c0 - radius: c0 + radius + 1]
    r, c = np.unravel_index(np.nanargmax(box), box.shape)
    return c0 - radius + c, r0 - radius + r


# ---------------------------------------------------------------------------
# Orientation and transforms
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("flip_x", [False, True])
@pytest.mark.parametrize("n_rot", [0, 1, 2, 3])
def test_point_and_array_transforms_agree(flip_x, n_rot):
    rng = np.random.default_rng(1)
    shape = (7, 11)
    for _ in range(20):
        y, x = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        array = np.zeros(shape)
        array[y, x] = 1.0
        shown = cutouts.to_display(array, flip_x, n_rot)
        col, row_ = cutouts.points_to_display(x, y, shape, flip_x, n_rot)
        assert shown[int(row_), int(col)] == 1.0
        # A pixel vector maps like the difference of two points.
        c1, r1 = cutouts.points_to_display(x + 1.0, y + 2.0, shape, flip_x, n_rot)
        assert np.allclose(cutouts.display_vector(1.0, 2.0, flip_x, n_rot), (c1 - col, r1 - row_))


@pytest.mark.parametrize("rotation_deg", [0.0, 0.5, 90.0, 180.0, 270.0, -44.0])
@pytest.mark.parametrize("east_right", [False, True])
def test_display_orientation(rotation_deg, east_right):
    """North ends up (within 45 deg) and East left, whatever the WCS."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [150.0, 20.0]
    w.wcs.crpix = [50.0, 50.0]
    th = np.radians(rotation_deg)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    scale = 0.55 / 3600
    parity = np.diag([scale if east_right else -scale, scale])
    w.wcs.cd = rot @ parity
    flip_x, n_rot, residual = cutouts.display_orientation(w, 50.0, 50.0)
    assert abs(residual) <= 45.0
    north = cutouts._unit_pixel_vector(w, 50.0, 50.0, 0.0)
    east = cutouts._unit_pixel_vector(w, 50.0, 50.0, 90.0)
    n_col, n_row = cutouts.display_vector(*north, flip_x, n_rot)
    e_col, e_row = cutouts.display_vector(*east, flip_x, n_rot)
    assert n_row < 0 and abs(n_row) > abs(n_col)       # up on the display
    assert e_col < 0 and abs(e_col) > abs(e_row)       # left on the display
    if rotation_deg in (0.0, 0.5):
        assert abs(residual) < 1.0


@pytest.mark.parametrize("flip_x", [False, True])
@pytest.mark.parametrize("n_rot", [0, 1, 2, 3])
def test_display_wcs(flip_x, n_rot):
    """The RA/Dec axes of the plot PNG: the display WCS gives each display pixel
    the sky position the cutout's TPV WCS gives the same pixel value."""
    wcs = WCS(small_header())
    shape = (201, 301)                                    # odd, not square
    data = np.arange(shape[0] * shape[1], dtype=float).reshape(shape)
    shown = np.flipud(cutouts.to_display(data, flip_x, n_rot))   # row 0 at the bottom
    out = cutouts.display_wcs(wcs, shape, flip_x, n_rot)
    assert out.pixel_shape == (shown.shape[1], shown.shape[0])
    rng = np.random.default_rng(1)
    x, y = rng.integers(0, shape[1], 50), rng.integers(0, shape[0], 50)
    col, row = cutouts._display_y_up(x, y, shape, flip_x, n_rot)
    col, row = np.rint(col).astype(int), np.rint(row).astype(int)
    assert (shown[row, col] == data[y, x]).all()
    sep = wcs.pixel_to_world(x, y).separation(out.pixel_to_world(col, row)).to_value(u.arcsec)
    assert sep.max() < 1e-6


def test_plot_png_axes_are_ra_dec(tmp_path):
    grey = np.zeros((50, 60), np.uint8)
    alpha = np.full((50, 60), 255, np.uint8)
    w = cutouts.display_wcs(WCS(small_header()), (50, 60), True, 0)
    cutouts.write_plot_png(tmp_path / "p.png", grey, alpha, w, "title")
    assert (tmp_path / "p.png").is_file()


def test_ellipse_half_extents_match_outline():
    for a, b, angle in ((10.0, 2.0, 0.0), (10.0, 2.0, 33.0), (5.0, 0.0, 120.0), (3.0, 3.0, 77.0)):
        hx, hy = cutouts.ellipse_half_extents(a, b, angle)
        x, y = cutouts.ellipse_outline(0.0, 0.0, a, b, angle, n_points=200001)
        assert np.isclose(hx, np.abs(x).max(), rtol=1e-6) and np.isclose(hy, np.abs(y).max(), rtol=1e-6)


# ---------------------------------------------------------------------------
# Stretch
# ---------------------------------------------------------------------------
def test_stretch_limits_independent():
    rng = np.random.default_rng(3)
    image = rng.normal(100.0, 10.0, size=(401, 301))
    image[200, 150] = 1e5                     # a hot pixel in the centre: rejected
    image[:, :20] = np.nan
    vmin, vmax, n, sample = cutouts.stretch_limits(image, 0.75, 5.0, 5, 100)
    # Independent: central box of 75% of each side, median +- 5 std, 5 iterations.
    r0, c0 = round(401 * 0.125), round(301 * 0.125)
    values = image[r0:401 - r0, c0:301 - c0].ravel()
    values = values[np.isfinite(values)]
    for _ in range(5):
        keep = np.abs(values - np.median(values)) <= 5.0 * np.std(values)
        if keep.all():
            break
        values = values[keep]
    assert sample == "central"
    assert np.isclose(vmin, values.min()) and np.isclose(vmax, values.max())
    assert vmax < 1e5


def _ds9_test_images():
    """The six images whose zscale limits were read from DS9 8.5 ("scale zscale",
    contrast .25, sample 600, line 120; xpaget ds9 scale limits): sky with a
    gradient, Gaussian stars, NaN borders, odd shapes."""
    rng = np.random.default_rng(7)
    specs = [("sky", 600, 600, 0, False), ("stars", 600, 600, 60, False), ("nanedge", 640, 600, 40, True),
             ("rect", 900, 410, 80, False), ("small", 123, 97, 5, False), ("bright", 700, 650, 300, True)]
    images = {}
    for name, ny, nx, nstars, nan in specs:
        data = 100 + rng.normal(0, 8, (ny, nx)) + np.linspace(0, 15, nx)[None, :]
        yy, xx = np.mgrid[0:ny, 0:nx]
        for _ in range(nstars):
            x0, y0, flux = rng.uniform(0, nx), rng.uniform(0, ny), 10 ** rng.uniform(2.5, 5.5)
            data += flux / (2 * np.pi * 1.6**2) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.6**2))
        if nan:
            data[:, : nx // 3] = np.nan
            data[: ny // 5, :] = np.nan
        images[name] = data.astype(np.float32)   # as written to and read from FITS
    return images


DS9_ZSCALE_LIMITS = {   # DS9 8.5, printed to 6 significant figures
    "sky": (78.0706, 135.585), "stars": (79.2373, 133.068), "nanedge": (87.8541, 139.222),
    "rect": (79.8123, 161.749), "small": (79.4824, 165.928), "bright": (81.2091, 163.509),
}


def test_zscale_equals_ds9():
    """zscale levels equal DS9's for the same FITS array (to DS9's printed precision)."""
    for name, data in _ds9_test_images().items():
        vmin, vmax, n_sampled, sample = cutouts.display_levels(data, "zscale")
        ds9_min, ds9_max = DS9_ZSCALE_LIMITS[name]
        assert sample == "ds9 grid" and 300 < n_sampled < 700
        assert abs(vmin - ds9_min) < 1e-3 and abs(vmax - ds9_max) < 1e-3, (name, vmin, vmax)


def test_zscale_uses_fits_order():
    """DS9 samples FITS rows, so the levels follow the array as written to FITS, not
    the flipped display: a turned copy samples different pixels."""
    data = _ds9_test_images()["stars"]
    direct = cutouts.zscale_levels(data, 0.25, 600, 120)
    turned = cutouts.zscale_levels(np.rot90(data), 0.25, 600, 120)
    assert direct != turned


def test_display_levels_methods():
    """On a sky of Gaussian noise, the Rubin levels span about +-5 sigma (sky
    mid-grey), zscale a narrower range around the sky (as DS9 shows it),
    and the percentile levels the 0.25 and 99.75 % points of the pixels."""
    rng = np.random.default_rng(3)
    sky, noise = 300.0, 10.0
    image = rng.normal(sky, noise, (601, 601))
    rubin = cutouts.display_levels(image, "rubin")
    zscale = cutouts.display_levels(image, "zscale")
    percentile = cutouts.display_levels(image, "percentile")
    assert rubin[3] == "central" and zscale[3] == "ds9 grid" and percentile[3] == "all"
    assert 8 * noise < rubin[1] - rubin[0] < 10.5 * noise
    assert zscale[0] < sky < zscale[1] and zscale[1] - zscale[0] < 0.8 * (rubin[1] - rubin[0])
    assert np.isclose(percentile[0], np.percentile(image, 0.25))
    assert np.isclose(percentile[1], np.percentile(image, 99.75))
    with pytest.raises(ValueError):
        cutouts.display_levels(image, "log")


def test_stretch_uses_all_pixels_when_centre_is_empty():
    image = np.full((100, 100), np.nan)
    image[:, :5] = np.random.default_rng(4).normal(0.0, 1.0, size=(100, 5))
    assert cutouts.stretch_limits(image, 0.75, 5.0, 5, 100)[3] == "all"
    with pytest.raises(cutouts.UnusableCutout):
        cutouts.stretch_limits(image[:10, :5], 0.75, 5.0, 5, 100)


# ---------------------------------------------------------------------------
# End to end on synthetic images
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("cutouts")
    images, tables = root / "images", root / "tables"
    images.mkdir()
    tables.mkdir()
    header_a = small_header()
    wcs_a = WCS(header_a)
    scale = 0.5563  # approximate "/px, only to place the test objects
    # Image B abuts image A on its +x side.
    edge = wcs_a.pixel_to_world(NX - 1 + NX / 2, (NY - 1) / 2)
    header_b = small_header((edge.ra.deg, edge.dec.deg), shift_hours=0.5)   # same night
    header_a2 = small_header(shift_hours=1.0)   # the same field again, same night
    # The same field again, pointed 45 px lower. On SLIVER's grid A has a 39-row strip
    # and A3 an 84-row one: they share 46% of A3's part of the grid, which a test on
    # the grid alone would take for two fields; their whole footprints share 97%.
    shifted = wcs_a.pixel_to_world((NX - 1) / 2, (NY - 1) / 2 - 45)
    header_a3 = small_header((shifted.ra.deg, shifted.dec.deg), shift_hours=1.5)

    centre = wcs_a.pixel_to_world(700.0, 650.0)
    north = centre.directional_offset_by(0 * u.deg, 30 * u.arcsec)
    east = centre.directional_offset_by(90 * u.deg, 30 * u.arcsec)
    near_edge = wcs_a.pixel_to_world(40.0, 400.0)
    mover_start, mover_end = wcs_a.pixel_to_world(300.0, 1100.0), wcs_a.pixel_to_world(1100.0, 1150.0)
    long_ellipse = wcs_a.pixel_to_world(750.0, 300.0)
    boundary = wcs_a.pixel_to_world(NX - 20.0, 900.0)   # its ellipse crosses into image B
    in_a = wcs_a.pixel_to_world(NX - 150.0, 900.0)       # sources on both sides of the boundary
    in_b = boundary.directional_offset_by(90 * u.deg, 100 * 0.5563 * u.arcsec)

    write_image(images / "imgA.fits", header_a, [centre, north, east, near_edge, in_a], seed=10)
    write_image(images / "imgB.fits", header_b, [in_b], seed=11, sky=SKY + 500.0)  # brighter sky
    write_image(images / "imgA2.fits", header_a2, [], seed=12)
    write_image(images / "imgA3.fits", header_a3, [], seed=13)

    rows_a = [
        row("CENTRE", centre, centre, 1.0, 0.5, 0.0),
        row("EDGE", near_edge, near_edge, 2.0, 1.0, 0.0),
        row("MOVER", mover_start, mover_end, 2.0, 1.0, 0.0),
        row("LONG", long_ellipse, long_ellipse, 500 * scale, 5.0, 90.0),
        row("HUGE", centre, centre, 4000 * scale, 3000 * scale, 0.0, p_pos=0.01, p_det=0.01),
        row("SPLIT", boundary, boundary, 200 * scale, 20 * scale, 90.0, p_pos=0.6, p_det=0.4),
    ]
    rows_a.append(row("REVISIT", centre, centre, 1.0, 0.5, 0.0))
    # An ellipse below image A whose tip just reaches A and A3 (thin slivers on the grid).
    sliver = wcs_a.pixel_to_world(700.0, -400.0)
    rows_a.append(row("SLIVER", sliver, sliver, 420 * scale, 5.0, 0.0, p_pos=0.01, p_det=0.001))
    rows_a3 = [row("SLIVER", sliver, sliver, 420 * scale, 5.0, 0.0, p_pos=0.01, p_det=0.001)]
    rows_b = [row("SPLIT", boundary, boundary, 200 * scale, 20 * scale, 90.0, p_pos=0.3, p_det=0.2)]
    rows_a2 = [row("REVISIT", centre, centre, 1.0, 0.5, 0.0)]
    write_table(tables / "imgA_results.csv", rows_a, CONDITIONS["imgA"])
    write_table(tables / "imgB_results.csv", rows_b, CONDITIONS["imgB"])
    write_table(tables / "imgA2_results.csv", rows_a2)
    write_table(tables / "imgA3_results.csv", rows_a3)
    out = root / "out"
    # The synthetic images are 1501 px wide, so a clipped box never reaches the
    # T80Cam setting (3000 px); lower it for this run.
    saved = cutouts.CUTOUT_MAX_SIDE_PX
    cutouts.CUTOUT_MAX_SIDE_PX = TEST_MAX_SIDE_PX
    try:
        index, mosaics, skipped = cutouts.run(tables, images, out, 0.0, None, True, True)
    finally:
        cutouts.CUTOUT_MAX_SIDE_PX = saved
    return {"index": index.set_index(["Name", "image"]), "mosaics": mosaics, "skipped": skipped,
            "tables": tables, "images": images,
            "out": out, "wcs_a": wcs_a, "header_a": header_a, "centre": centre,
            "in_a": in_a, "in_b": in_b}


def test_minimum_size_and_source_position(run):
    entry = run["index"].loc[("CENTRE", "imgA.fits")]
    assert entry["width [px]"] == entry["height [px]"] == CUTOUT_MIN_SIDE_PX + 1
    assert entry["covered_fraction"] == 1.0
    assert entry["stretch"] == cutouts.PNG_STRETCH_DEFAULT
    png = np.asarray(Image.open(run["out"] / entry["png"]))
    assert png.shape == (entry["height [px]"], entry["width [px]"], 2)   # grey + alpha, 1:1
    with fits.open(run["out"] / entry["fits"]) as hdul:
        data = hdul[0].data
    shown = cutouts.to_display(data, entry["mirror_x"], entry["n_rot90"])
    x0 = entry["x_start [px]"] - entry["x_origin [px]"]
    y0 = entry["y_start [px]"] - entry["y_origin [px]"]
    predicted = cutouts.points_to_display(x0, y0, data.shape, entry["mirror_x"], entry["n_rot90"])
    found = brightest(shown, predicted, 4)
    assert np.hypot(found[0] - predicted[0], found[1] - predicted[1]) <= 1.0
    # The PNG holds exactly these pixels, stretched with the recorded levels.
    grey, alpha = cutouts.grey_alpha(shown, entry["black_level"], entry["white_level"])
    assert (png[..., 0] == grey).all() and (png[..., 1] == alpha).all()


def test_north_up_east_left(run):
    entry = run["index"].loc[("CENTRE", "imgA.fits")]
    with fits.open(run["out"] / entry["fits"]) as hdul:
        cut_wcs = WCS(hdul[0].header)
        shape = hdul[0].data.shape
        png = cutouts.to_display(hdul[0].data, entry["mirror_x"], entry["n_rot90"])
    def shown(coord):
        x, y = cut_wcs.world_to_pixel(coord)
        return cutouts.points_to_display(x, y, shape, entry["mirror_x"], entry["n_rot90"])
    centre = run["centre"]
    c_col, c_row = brightest(png, shown(centre), 4)
    n_col, n_row = brightest(png, shown(centre.directional_offset_by(0 * u.deg, 30 * u.arcsec)), 4)
    e_col, e_row = brightest(png, shown(centre.directional_offset_by(90 * u.deg, 30 * u.arcsec)), 4)
    assert n_row < c_row - 45 and abs(n_col - c_col) <= 3      # 30" = 54 px above
    assert e_col < c_col - 45 and abs(e_row - c_row) <= 3      # 54 px to the left
    assert abs(entry["north_residual [deg]"]) < 1.0


def test_partial_cutout_at_edge(run):
    entry = run["index"].loc[("EDGE", "imgA.fits")]
    assert entry["x_origin [px]"] < 0 and entry["covered_fraction"] < 1.0
    with fits.open(run["out"] / entry["fits"]) as hdul:
        data = hdul[0].data
    n_off = -entry["x_origin [px]"]
    assert np.isnan(data[:, :n_off]).all() and np.isfinite(data[:, n_off:]).all()
    png = np.asarray(Image.open(run["out"] / entry["png"]))
    assert (png[..., 1] == 0).sum() == np.isnan(data).sum()
    # The off-image columns are on the display's right: East is left, and the
    # image's -x side is West.
    assert (png[:, -1, 1] == 0).all() and (png[:, 0, 1] == 255).all()


def test_box_holds_motion_and_ellipse(run):
    pad = CUTOUT_PADDING_ARCSEC / 0.5563
    mover = run["index"].loc[("MOVER", "imgA.fits")]
    assert mover["width [px]"] >= 800 + 2 * pad and mover["height [px]"] == CUTOUT_MIN_SIDE_PX + 1
    long_ = run["index"].loc[("LONG", "imgA.fits")]
    assert abs(long_["width [px]"] - (1000 + 2 * pad)) <= 6       # along x: 2 x 500 px semi-axis
    assert long_["height [px]"] == CUTOUT_MIN_SIDE_PX + 1


def test_oversized_box_is_skipped(run):
    skipped = run["skipped"].set_index("Name")
    assert "HUGE" in skipped.index and "CUTOUT_MAX_SIDE_PX" in skipped.loc["HUGE", "reason"]
    assert skipped.loc["HUGE", "width [px]"] > TEST_MAX_SIDE_PX
    assert ("HUGE", "imgA.fits") not in run["index"].index


def test_ellipse_spanning_two_images(run):
    a = run["index"].loc[("SPLIT", "imgA.fits")]
    b = run["index"].loc[("SPLIT", "imgB.fits")]
    assert a["P_pos"] == 0.6 and b["P_pos"] == 0.3
    assert 0 < a["covered_fraction"] < 1 and 0 < b["covered_fraction"] < 1
    # The same sky position, seen from both cutouts, is that object's start.
    for entry in (a, b):
        with fits.open(run["out"] / entry["fits"]) as hdul:
            assert hdul[0].header["OBJECT"] == "SPLIT"
            assert hdul[0].header["SRCIMAGE"] == entry.name[1]


def test_fits_wcs_matches_image(run):
    entry = run["index"].loc[("LONG", "imgA.fits")]
    with fits.open(run["out"] / entry["fits"]) as hdul:
        header = hdul[0].header
    cut_wcs = WCS(header)
    assert "TPV" in header["CTYPE1"]
    rng = np.random.default_rng(5)
    x = rng.uniform(0, entry["width [px]"] - 1, 50)
    y = rng.uniform(0, entry["height [px]"] - 1, 50)
    sky_cut = cut_wcs.pixel_to_world(x, y)
    sky_img = run["wcs_a"].pixel_to_world(x + entry["x_origin [px]"], y + entry["y_origin [px]"])
    assert sky_cut.separation(sky_img).to_value(u.mas).max() < 0.1
    assert header["XORIGIN"] == entry["x_origin [px]"] and header["FILTER"] == "rSDSS"


def test_index_and_run_info(run):
    out = run["out"]
    assert (out / "run_info.json").is_file()
    index = pd.read_csv(out / "cutouts_index.csv")
    assert len(index) == 10  # CENTRE, EDGE, MOVER, LONG, SPLIT x 2, REVISIT x 2, SLIVER x 2 (HUGE skipped)
    mosaics = pd.read_csv(out / "mosaics_index.csv")
    for table in (index, mosaics):
        for column in ("fits", "png", "annotated_png", "plot_png"):
            assert all((out / p).is_file() for p in table[column])


def test_night_label():
    lon = 358.98372   # Javalambre (Z32)
    assert cutouts.night_of(Time("2017-05-27T22:04:14"), lon) == "2017-05-27"
    assert cutouts.night_of(Time("2017-05-28T04:30:00"), lon) == "2017-05-27"
    assert cutouts.night_of(Time("2017-05-28T12:30:00"), lon) == "2017-05-28"


def test_mosaic_layers():
    # images 0 (field A), 1 (field B), 2 (field A again), 3 (field B again)
    same = [[False, False, True, False], [False, False, False, True],
            [True, False, False, False], [False, True, False, False]]
    assert cutouts.mosaic_layers(same, [True] * 4) == [[0, 1], [2, 3]]
    assert cutouts.mosaic_layers(same, [True, False, True, True]) == [[0, 3], [2]]


def test_footprint_overlap(run):
    images = {p.image.name: p.image for p in cutouts.read_pairs(
        cutouts.read_result_tables(run["tables"], 0.0, None),
        cutouts.image_files_by_prefix(run["images"]))}
    a, a3, b = images["imgA.fits"], images["imgA3.fits"], images["imgB.fits"]
    assert cutouts.footprint_overlap(a3, a) > 0.95          # 45 px offset of a 1401 px field
    assert cutouts.footprint_overlap(b, a) < 0.05           # abutting field


def test_no_mosaic_for_sliver_of_one_field(run):
    assert "SLIVER" not in set(run["mosaics"]["Name"])
    assert ("SLIVER", "imgA.fits") in run["index"].index and ("SLIVER", "imgA3.fits") in run["index"].index


def test_mosaic_of_two_images(run):
    mosaics = run["mosaics"]
    assert list(mosaics["Name"]) == ["SPLIT"]               # REVISIT: same field, no mosaic
    entry = mosaics.iloc[0]
    assert entry["images"] == "imgA.fits;imgB.fits" and entry["night"] == "2017-05-27"
    assert not entry["mirror_x"] and entry["n_rot90"] == 0 and abs(entry["north_residual [deg]"]) < 1e-6
    single = run["index"]
    covered_a = single.loc[("SPLIT", "imgA.fits"), "covered_fraction"]
    assert entry["covered_fraction"] > covered_a
    with fits.open(run["out"] / entry["fits"]) as hdul:
        data, wcs, source = hdul[0].data, WCS(hdul[0].header), hdul["SOURCE"].data
        assert hdul[0].header["IMAGE1"] == "imgA.fits" and hdul[0].header["IMAGE2"] == "imgB.fits"
    assert set(np.unique(source)) <= {-1, 0, 1} and (source == 0).any() and (source == 1).any()
    assert ((source == -1) == np.isnan(data)).all()
    # Each image's sky was removed: no step between the two (image B has +500 ADU of sky).
    skies = [float(v) for v in entry["sky"].split(";")]
    assert abs(skies[0] - SKY) < 3 and abs(skies[1] - (SKY + 500)) < 3
    assert abs(np.median(data[source == 0])) < 3 and abs(np.median(data[source == 1])) < 3
    # Sources from both images appear at their sky positions (within 1 px).
    for coord, image_index in ((run["in_a"], 0), (run["in_b"], 1)):
        x, y = wcs.world_to_pixel(coord)
        r, c = int(round(float(y))), int(round(float(x)))
        box = data[r - 4: r + 5, c - 4: c + 5]
        dr, dc = np.unravel_index(np.nanargmax(box), box.shape)
        assert np.hypot(c - 4 + dc - x, r - 4 + dr - y) <= 1.0
        assert source[r, c] == image_index
    png = np.asarray(Image.open(run["out"] / entry["png"]))
    assert png.shape[:2] == data.shape and ((png[..., 1] == 0) == np.isnan(data[::-1])).all()


def test_type_selection(run, tmp_path):
    """--type: only the files asked for are written; the index says which."""
    index, mosaics, _ = cutouts.run(run["tables"], run["images"], tmp_path / "png_only", 0.0,
                                    ["CENTRE", "SPLIT"], True, True, types=["png"])
    files = sorted(p.name for p in (tmp_path / "png_only").rglob("*") if p.is_file())
    assert not [f for f in files if f.endswith((".fits", "_annotated.png", "_plot.png"))]
    for column in ("fits", "annotated_png", "plot_png"):
        assert (index[column].fillna("") == "").all()
    assert len(mosaics) == 1 and all((tmp_path / "png_only" / p).is_file() for p in index["png"])
    index, _, _ = cutouts.run(run["tables"], run["images"], tmp_path / "fits_only", 0.0,
                              ["CENTRE"], False, False, types=["fits"])
    assert np.isnan(index["black_level"]).all() and (tmp_path / "fits_only" / index["fits"].iloc[0]).is_file()
    with pytest.raises(ValueError):
        cutouts.run(run["tables"], run["images"], tmp_path / "bad", 0.0, ["CENTRE"], False, False,
                    types=["jpg"])


@pytest.mark.parametrize("angle_deg", [0.0, 37.0, 90.0, 200.0, 271.0])
def test_motion_arrow_clear_of_reticle(angle_deg):
    """The arrow is parallel to the trail, as long, and farther from the trail
    than the reticle ticks reach (gap + tick); none below the threshold."""
    gap, tick = 9.0, 18.0
    sx, sy = 300.0, 300.0
    for length in (10.5, 40.0, 200.0):     # threshold 10 px
        ex = sx + length * np.cos(np.radians(angle_deg))
        ey = sy + length * np.sin(np.radians(angle_deg))
        (ax0, ay0), (ax1, ay1) = cutouts.motion_arrow(sx, sy, ex, ey, gap, tick, 10.0)
        assert np.isclose(np.hypot(ax1 - ax0, ay1 - ay0), length)
        assert np.isclose((ax1 - ax0) * (ey - sy) - (ay1 - ay0) * (ex - sx), 0.0, atol=1e-9)
        distance = abs((ax0 - sx) * (ey - sy) - (ay0 - sy) * (ex - sx)) / length
        assert distance > gap + tick
    assert cutouts.motion_arrow(sx, sy, sx + 9.99, sy, gap, tick, 10.0) is None


def test_runs_append_to_one_folder(run, tmp_path):
    """Runs sharing --out: index rows are appended with their run_id, each run is
    a node of run_info.json, and a pair already cut there is refused untouched."""
    out = tmp_path / "shared"
    first, _, _ = cutouts.run(run["tables"], run["images"], out, 0.0, ["CENTRE"], False, False,
                              types=["png"])
    second, mosaics, _ = cutouts.run(run["tables"], run["images"], out, 0.0, ["SPLIT"], True, True,
                                     types=["png"])
    assert list(first["Name"]) == ["CENTRE"] and set(second["Name"]) == {"SPLIT"}
    runs = json.loads((out / "run_info.json").read_text())
    assert list(runs) == [first["run_id"].iloc[0], second["run_id"].iloc[0]]
    assert [node["names"] for node in runs.values()] == [["CENTRE"], ["SPLIT"]]
    index = pd.read_csv(out / "cutouts_index.csv")
    assert list(index["Name"]) == ["CENTRE", "SPLIT", "SPLIT"]
    assert list(index["run_id"]) == list(first["run_id"]) + list(second["run_id"])
    assert len(pd.read_csv(out / "mosaics_index.csv")) == 1 == len(mosaics)

    before = {name: (out / name).read_bytes()
              for name in ("cutouts_index.csv", "mosaics_index.csv", "cutouts_skipped.csv", "run_info.json")}
    with pytest.raises(ValueError, match="CENTRE in imgA.fits"):
        cutouts.run(run["tables"], run["images"], out, 0.0, ["CENTRE", "MOVER"], False, False,
                    types=["png"])
    assert before == {name: (out / name).read_bytes() for name in before}


def test_folder_from_before_run_ids(run, tmp_path):
    """A folder written before run ids (one run node, no run_id column) is kept:
    its rows get that run's id, and the new run is added beside it."""
    out = tmp_path / "legacy"
    cutouts.run(run["tables"], run["images"], out, 0.0, ["CENTRE"], False, False, types=["png"])
    runs = json.loads((out / "run_info.json").read_text())
    (old_id, node), = runs.items()
    del node["run_id"]
    (out / "run_info.json").write_text(json.dumps(node))
    for name in ("cutouts_index.csv", "mosaics_index.csv", "cutouts_skipped.csv"):
        table = pd.read_csv(out / name, dtype=str, keep_default_na=False)
        table.drop(columns="run_id").to_csv(out / name, index=False)
    new, _, _ = cutouts.run(run["tables"], run["images"], out, 0.0, ["MOVER"], False, False,
                            types=["png"])
    runs = json.loads((out / "run_info.json").read_text())
    assert list(runs) == [old_id, new["run_id"].iloc[0]]
    index = pd.read_csv(out / "cutouts_index.csv")
    assert list(zip(index["Name"], index["run_id"])) == [("CENTRE", old_id), ("MOVER", new["run_id"].iloc[0])]


def test_annotated_png_without_overlays(tmp_path):
    grey = np.zeros((50, 60), np.uint8)
    alpha = np.full((50, 60), 255, np.uint8)
    cutouts.write_annotated_png(tmp_path / "a.png", grey, alpha, [], False, 0,
                                {"N": (0.0, 1.0), "E": (-1.0, 0.0)}, "title", 0.55)
    assert (tmp_path / "a.png").is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------------------
# Image conditions in the titles (exposure time, seeing, m50 as V)
# ---------------------------------------------------------------------------
MEAN_V_MINUS_R = 0.66 * 0.265 + 0.23 * 0.19 + 0.11 * 0.21     # config V_MINUS_FILTER x TAXON_FRACTIONS


def test_m50_in_v():
    assert cutouts.m50_in_v(20.70, "header", "rSDSS") == pytest.approx(20.70 + MEAN_V_MINUS_R)
    assert cutouts.m50_in_v(20.70, "calculated", "rSDSS") == pytest.approx(20.70 + MEAN_V_MINUS_R)
    assert cutouts.m50_in_v(21.5, "V", "rSDSS") == 21.5          # already V
    assert np.isnan(cutouts.m50_in_v(np.nan, "", "rSDSS"))
    with pytest.raises(ValueError, match="m_lim_source"):
        cutouts.m50_in_v(20.7, "MAG3ARC", "rSDSS")


def test_m50_in_v_is_the_mixture_50_percent_point():
    """The V at which j-pod's mixture P_mag is 0.5 is m50 + mean colour, to < 0.01 mag."""
    from scipy.optimize import brentq
    from jpod import config
    from jpod.detection import filter_colours, mixture_magnitude_probability
    colours, fractions = filter_colours("rSDSS", config.V_MINUS_FILTER, config.TAXON_FRACTIONS)
    for sigma in (0.3, 0.5):
        v50 = brentq(lambda v: mixture_magnitude_probability(np.array([v]), 20.7, np.array([sigma]),
                                                             colours, fractions)[0] - 0.5, 18, 24)
        assert abs(v50 - cutouts.m50_in_v(20.7, "header", "rSDSS")) < 0.01


def test_conditions_text():
    pair = SimpleNamespace(exptime=40.0, fwhm=1.234, m50_v=20.9417)
    assert cutouts.conditions_text(pair) == 'exp 40 s   seeing 1.23"   m50(V) = 20.94'
    unknown = SimpleNamespace(exptime=np.nan, fwhm=np.nan, m50_v=np.nan)
    assert cutouts.conditions_text(unknown) == "exp n/a   seeing n/a   m50(V) = n/a"


def test_trailing_text():
    pair = SimpleNamespace(v=19.004, trailing_loss=0.1234)
    assert cutouts.trailing_text(pair) == "V + trailing loss = 19.00 + 0.12 = 19.13"
    assert cutouts.trailing_text(SimpleNamespace(v=19.0, trailing_loss=np.nan)) == \
        "V + trailing loss = 19.00 + n/a"


def test_conditions_in_index_and_fits(run):
    index = run["index"]
    centre = index.loc[("CENTRE", "imgA.fits")]
    assert centre["exptime [s]"] == 40.0 and centre["FWHM [arcsec]"] == pytest.approx(1.23)
    assert centre["m_lim_source"] == "header"
    assert centre["m50_V [mag]"] == pytest.approx(20.70 + MEAN_V_MINUS_R)
    header = fits.getheader(run["out"] / centre["fits"])
    assert header["EXPT"] == 40.0 and header["M50"] == pytest.approx(20.70)
    assert header["M50V"] == pytest.approx(20.70 + MEAN_V_MINUS_R)
    assert centre["trailing_loss [mag]"] == pytest.approx(0.12) and header["TRLOSS"] == pytest.approx(0.12)
    old = index.loc[("REVISIT", "imgA2.fits")]                    # table without the columns
    assert np.isnan(old["m50_V [mag]"]) and np.isnan(old["exptime [s]"])
    assert "M50V" not in fits.getheader(run["out"] / old["fits"])
    assert np.isnan(old["trailing_loss [mag]"])
    mosaic = run["mosaics"].iloc[0]                               # SPLIT: imgA then imgB
    assert mosaic["exptime [s]"] == "40;10" and mosaic["m_lim_source"] == "header;calculated"
    assert mosaic["trailing_loss [mag]"] == "0.1200;0.0500"
    m50v = [float(v) for v in mosaic["m50_V [mag]"].split(";")]
    assert m50v == pytest.approx([20.70 + MEAN_V_MINUS_R, 20.10 + MEAN_V_MINUS_R], abs=1e-4)
