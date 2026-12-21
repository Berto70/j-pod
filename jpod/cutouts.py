"""Image cutouts, mosaics and PNGs for the visual inspection of predicted NEA positions.

    j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts \\
        --draw-ellipse --draw-nominal
    j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts \\
        --pmin 0.1 --names 2020UL3 2001QY177
    j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts \\
        --draw-ellipse --draw-nominal --type annotated fits

For every object-image pair of a j-pod run (one row of an <image>_results.csv),
cut from the image the region where the object can be during the exposure,
and render it for inspection. The method follows the Rubin EDP2 cutouts
(Chow et al. 2026, arXiv:2612.15651, Sect. 2.1; arXiv:2609.30361, Sect. 2.4):

* Size. Rubin cuts 600 x 600 pixels around the predicted position. Here the
  cutout holds the 3-sigma ellipse (SMAA_3sigma, SMIA_3sigma, LOV_PA, given at
  the exposure start) swept from the start to the end position, plus a padding,
  and is never smaller than CUTOUT_MIN_SIDE_PX (config.py).
* Edges. Rubin rejects cutouts with uncovered pixels. Here the ellipse may run
  past the image edge, so those pixels are kept as NaN (transparent in the PNG).
* Several images. Rubin mosaics the detectors a cutout falls on. Here, when the
  ellipse regions of one object fall on several images of the same night, those
  images are mosaicked: resampled (bilinear) onto one north-up, east-left TAN
  grid, the earliest exposure shown where they overlap, each image's ellipse
  drawn at its own epoch. Repeated exposures of the same field go to separate
  mosaics (MOSAIC_MAX_SHARED_FRACTION). Every pair also keeps its own cutout.
* Single-image cutouts are not resampled: the native pixels are mirrored and/or
  turned by multiples of 90 deg, chosen to bring North closest to up and East to
  left (T80Cam: a mirror of x); the remaining rotation (about 0.5 deg for T80Cam)
  is in the index, and the annotated PNG has a compass.
* PNG (Sect. 2.4). Pixels 1:1, mapped linearly to 8-bit grey; exact vertical
  row reversal; NaN transparent. Black and white levels (--stretch): Rubin's
  ("rubin": central ~75% of the image after iterative +-5 sigma rejection, up to
  5 iterations), or, by default, a narrower range closer to what a FITS viewer
  shows: "zscale" (IRAF/DS9) or "percentile" (99.5%).

types, in --out (--type chooses any of png, annotated, plot, fits; default all):

* <Name>/<image>.fits             cutout in the image's native orientation, with
                                  its WCS and provenance cards (NaN off the image)
* <Name>/<image>.png              8-bit grey + alpha, pixels 1:1, north up, east left
* <Name>/<image>_annotated.png    the same pixels with a compass and, with
                                  --draw-ellipse / --draw-nominal, the 3-sigma
                                  ellipses and the ephemeris positions
* <Name>/<image>_plot.png         the same pixels on RA/Dec axes (decimal degrees),
                                  same title, nothing drawn over the image
* <Name>/mosaic_<night>_<n>.fits/.png/_annotated.png/_plot.png
                                  mosaics; the FITS has a SOURCE extension giving
                                  the source image of each pixel
* cutouts_index.csv, mosaics_index.csv   one row per cutout / mosaic
* cutouts_skipped.csv             cutouts and mosaics not made, with the reason
* run_info.json                   one node per run (key: run_id): settings,
                                  software versions, command line

Several runs can share one --out folder (e.g. one object at a time): each run
appends its rows to the three CSV files, with its run_id, and adds its node to
run_info.json. An object-image pair, or an object-night mosaic, already in the
folder is refused before anything is written.
"""

import argparse
import json
import os
import platform
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import astropy
import astropy.units as u
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
import scipy
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.stats import sigma_clip
from astropy.table import QTable
from astropy.time import Time
from astropy.visualization import PercentileInterval
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text
from scipy.ndimage import map_coordinates

from . import __version__
from .config import (
    CUTOUT_HEADER_CARDS,
    CUTOUT_MAX_OUTSIDE_PX,
    CUTOUT_MAX_SIDE_PX,
    CUTOUT_MIN_SIDE_PX,
    CUTOUT_PADDING_ARCSEC,
    DATE_OBS,
    ELLIPSE_NSIGMA,
    MOSAIC_BACKGROUND,
    MOSAIC_MAX_SHARED_FRACTION,
    MOSAIC_SKY_MAXITERS,
    MOSAIC_SKY_MIN_PIXELS,
    MOSAIC_SKY_SIGMA,
    MOTION_ARROW_MIN_PX,
    OBSCODES_JSON,
    OBSERVATORY_FALLBACK,
    PNG_STRETCH_CENTRAL_FRACTION,
    PNG_STRETCH_DEFAULT,
    PNG_STRETCH_MAXITERS,
    PNG_STRETCH_MIN_SAMPLES,
    PNG_STRETCH_PERCENTILE,
    PNG_STRETCH_SIGMA,
    PNG_STRETCHES,
    PNG_ZSCALE_CONTRAST,
    PNG_ZSCALE_LINE,
    PNG_ZSCALE_SAMPLE,
    TIME_REFERENCE,
    TAXON_FRACTIONS,
    V_MINUS_FILTER,
)
from .detection import filter_colours
from .image_geometry import add_ellipse_image_angle, filter_in_image, image_orientation, load_image
from .propagator.image_index import find_fits_files

SUFFIX = "_results.csv"

# Result-table columns used here: CSV header name -> (table column, unit).
REQUIRED_COLUMNS = {
    "Name": ("Name", None),
    "RA [deg]": ("RA", u.deg),
    "DEC [deg]": ("DEC", u.deg),
    "RA_end [deg]": ("RA_end", u.deg),
    "DEC_end [deg]": ("DEC_end", u.deg),
    "SMAA_3sigma [arcsec]": ("SMAA_3sigma", u.arcsec),
    "SMIA_3sigma [arcsec]": ("SMIA_3sigma", u.arcsec),
    "LOV_PA [deg]": ("LOV_PA", u.deg),
    "V [mag]": ("V", u.mag),
    "P_pos": ("P_pos", None),
    "P_mag": ("P_mag", None),
    "P_det": ("P_det", None),
}

# Image conditions written by j-pod since 0.7.4 (main.add_image_conditions), the
# same on every row of an image: CSV header name -> Pair field. Shown in the
# titles; tables from older j-pod runs lack them ("n/a", with a note).
CONDITION_COLUMNS = {
    "exptime [s]": "exptime",
    "FWHM [arcsec]": "fwhm",
    "m50 [mag]": "m50",
    "m_lim_source": "m_lim_source",
    "trailing_loss [mag]": "trailing_loss",
}

# Pixel-vector matrices (dx, dy), y up, of the two array operations used for the
# display orientation: a mirror of x (array[:, ::-1]) and np.rot90, which in a
# y-up frame turns the image by 90 deg clockwise: (dx, dy) -> (dy, -dx).
_FLIP_X = np.array([[-1, 0], [0, 1]])
_ROT90 = np.array([[0, 1], [-1, 0]])


# ---------------------------------------------------------------------------
# Reading the j-pod result tables
# ---------------------------------------------------------------------------
def read_result_tables(tables_dir, pmin, names):
    """Rows of every <image>_results.csv, grouped by image (the table prefix).

    Keeps rows with P_det >= pmin and, if names is given, those objects only.
    Returns {image_prefix: DataFrame}.
    """
    files = sorted(Path(tables_dir).glob(f"*{SUFFIX}"))
    if not files:
        raise FileNotFoundError(f"No *{SUFFIX} files in {tables_dir}")
    selected = {}
    for path in files:
        # Names as text: a table of numbered objects would otherwise read 66391 as an integer.
        table = pd.read_csv(path, dtype={"Name": str})
        missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
        if missing:
            raise KeyError(f"{path}: columns {missing} missing (needed for the cutouts)")
        if table["P_det"].isna().any():
            raise ValueError(f"{path}: {int(table['P_det'].isna().sum())} rows have no P_det")
        absent = [column for column in CONDITION_COLUMNS if column not in table.columns]
        if absent:
            print(f"Note: {path.name} has no {', '.join(absent)} (written by j-pod before 0.7.4): "
                  "the titles show n/a for them; rerun j-pod to get them.")
        keep = table["P_det"] >= pmin
        if names:
            keep &= table["Name"].isin(names)
        if keep.any():
            selected[path.name[: -len(SUFFIX)]] = table[keep].reset_index(drop=True)
    return selected


def image_files_by_prefix(images_dir):
    """{Path(file).stem: file} for the FITS files of images_dir; j-pod names its
    result tables <stem>_results.csv. Two files with the same stem are an error."""
    by_prefix = {}
    for path in find_fits_files(images_dir):
        if path.stem in by_prefix:
            raise ValueError(f"{path} and {by_prefix[path.stem]} give the same table name {path.stem!r}")
        by_prefix[path.stem] = path
    return by_prefix


def _geometry_table(rows):
    """QTable with the units the image_geometry functions expect."""
    table = QTable()
    for csv_name, (name, unit) in REQUIRED_COLUMNS.items():
        values = rows[csv_name].to_numpy()
        table[name] = values.astype(str) if name == "Name" else values.astype(float) * (unit or 1)
    return table


# ---------------------------------------------------------------------------
# Geometry of the cutout
# ---------------------------------------------------------------------------
def ellipse_half_extents(a, b, angle_deg):
    """Half-widths along x and y of an ellipse with semi-axes a, b whose major axis
    is at angle_deg (CCW from +x): the exact bounding box of the ellipse."""
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    return np.hypot(a * c, b * s), np.hypot(a * s, b * c)


def ellipse_outline(x, y, a, b, angle_deg, n_points=361):
    """Points of the ellipse outline (same parametrization as
    image_geometry.ellipse_overlaps_image)."""
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    t = np.linspace(0.0, 2.0 * np.pi, n_points)
    return (x + a * np.cos(t) * c - b * np.sin(t) * s,
            y + a * np.cos(t) * s + b * np.sin(t) * c)


def cutout_box(x0, y0, x1, y1, a, b, angle_deg, pad, nx, ny, min_side, max_outside):
    """Pixel box of the cutout, in 0-based pixel indices of the image.

    (x0, y0), (x1, y1): predicted positions at the start and end of the exposure;
    a, b, angle_deg: 3-sigma ellipse in pixels. The ellipse translated from the
    start to the end position sweeps a region whose bounding box is that of the
    two ellipses; it is padded by `pad` pixels, widened about its centre to at
    least `min_side`, and clipped to the image extended by `max_outside` pixels.

    Returns (ix0, ix1, iy0, iy1), inclusive, with odd sides, so that the box
    centre is a pixel centre.
    """
    hx, hy = ellipse_half_extents(a, b, angle_deg)
    bounds = []
    for lo_pos, hi_pos, half, n in ((min(x0, x1), max(x0, x1), hx, nx),
                                    (min(y0, y1), max(y0, y1), hy, ny)):
        lo, hi = lo_pos - half - pad, hi_pos + half + pad
        if hi - lo < min_side:
            centre = (lo + hi) / 2.0
            lo, hi = centre - min_side / 2.0, centre + min_side / 2.0
        # Pixel i spans [i - 0.5, i + 0.5]; the image spans [-0.5, n - 0.5].
        lo = max(lo, -0.5 - max_outside)
        hi = min(hi, n - 0.5 + max_outside)
        i0, i1 = int(np.floor(lo + 0.5)), int(np.floor(hi + 0.5))
        if (i1 - i0 + 1) % 2 == 0:
            i1 += 1
        bounds += [i0, i1]
    ix0, ix1, iy0, iy1 = bounds
    assert (ix1 - ix0) % 2 == 0 and (iy1 - iy0) % 2 == 0
    return ix0, ix1, iy0, iy1


def extract_cutout(data, wcs, box):
    """Cutout2D of the box (ix0, ix1, iy0, iy1), NaN outside the image."""
    ix0, ix1, iy0, iy1 = box
    shape = (iy1 - iy0 + 1, ix1 - ix0 + 1)
    centre = ((ix0 + ix1) // 2, (iy0 + iy1) // 2)  # pixel centre: sides are odd
    cutout = Cutout2D(data, centre, shape, wcs=wcs, mode="partial", fill_value=np.nan, copy=True)
    assert cutout.shape == shape, (cutout.shape, shape)
    return cutout


# ---------------------------------------------------------------------------
# Display orientation: exact flips and 90-degree turns, no resampling
# ---------------------------------------------------------------------------
def display_orientation(wcs, x, y):
    """Mirror and number of np.rot90 turns that bring North closest to up and
    East closest to left, at pixel (x, y) of `wcs`.

    Returns (flip_x, n_rot90, residual_deg): residual_deg is the angle from up
    to North after the operation (positive = counterclockwise on the display).
    """
    centre = wcs.pixel_to_world(x, y)
    angle_north, angle_east, _ = image_orientation(wcs, centre)
    north = np.array([np.cos(np.radians(angle_north)), np.sin(np.radians(angle_north))])
    east = np.array([np.cos(np.radians(angle_east)), np.sin(np.radians(angle_east))])
    best = None
    for flip_x in (False, True):
        for n_rot in range(4):
            m = np.linalg.matrix_power(_ROT90, n_rot) @ (_FLIP_X if flip_x else np.eye(2))
            n_disp, e_disp = m @ north, m @ east
            score = n_disp[1] - e_disp[0]   # North along +y (up), East along -x (left)
            if best is None or score > best[0]:
                best = (score, flip_x, n_rot, n_disp, e_disp)
    _, flip_x, n_rot, n_disp, e_disp = best
    if not (n_disp[1] > 0 and e_disp[0] < 0):
        raise ValueError(f"no flip/rotation puts North up and East left (North {n_disp}, East {e_disp})")
    residual_deg = np.degrees(np.arctan2(n_disp[1], n_disp[0])) - 90.0
    return flip_x, n_rot, float(residual_deg)


def to_display(array, flip_x, n_rot):
    """FITS-ordered array (row 0 = bottom, y up) -> display array (row 0 = top):
    the mirror and turns of display_orientation, then the exact vertical row
    reversal of arXiv:2609.30361 Sect. 2.4."""
    out = array[:, ::-1] if flip_x else array
    out = np.rot90(out, n_rot)
    return np.flipud(out)


def points_to_display(x, y, shape, flip_x, n_rot):
    """Cutout pixel coordinates (x, y; y up) -> display (column, row; row 0 at top),
    with the same operations as to_display on an array of this shape."""
    height, width = shape
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if flip_x:
        x = width - 1 - x
    for _ in range(n_rot):
        # np.rot90: B[i, j] = A[j, W - 1 - i], B has shape (W, H)
        x, y = y, width - 1 - x
        height, width = width, height
    return x, height - 1 - y


def display_vector(dx, dy, flip_x, n_rot):
    """A pixel vector (y up) on the display, as (column, row) increments."""
    m = np.linalg.matrix_power(_ROT90, n_rot) @ (_FLIP_X if flip_x else np.eye(2))
    vx, vy = m @ np.array([dx, dy], dtype=float)
    return vx, -vy


# ---------------------------------------------------------------------------
# Stretch and PNG (arXiv:2609.30361, Sect. 2.4)
# ---------------------------------------------------------------------------
class UnusableCutout(Exception):
    """A cutout no stretch can display: too few pixels on the image, or flat."""


def stretch_limits(display, central_fraction, sigma, maxiters, min_samples):
    """Black and white levels: sample the central part of the image (the central
    box with central_fraction of each side), reject values beyond +-sigma about
    the median, iteratively (up to maxiters), and take the range of the values
    left. When the central box holds fewer than min_samples finite pixels (a
    cutout mostly off the image), all finite pixels are sampled.

    Returns (vmin, vmax, n_sampled, sample) with sample "central" or "all".
    """
    height, width = display.shape
    row0 = int(round(height * (1.0 - central_fraction) / 2.0))
    col0 = int(round(width * (1.0 - central_fraction) / 2.0))
    central = display[row0: height - row0, col0: width - col0]
    values = central[np.isfinite(central)]
    sample = "central"
    if values.size < min_samples:
        values = display[np.isfinite(display)]
        sample = "all"
    if values.size < min_samples:
        raise UnusableCutout(f"only {values.size} finite pixels in the cutout (need {min_samples})")
    kept = sigma_clip(values, sigma=sigma, maxiters=maxiters, cenfunc="median",
                      stdfunc="std", masked=False, axis=None)
    vmin, vmax = float(np.min(kept)), float(np.max(kept))
    if not vmax > vmin:
        raise UnusableCutout(f"flat cutout: black level {vmin} = white level {vmax}")
    return vmin, vmax, int(values.size), sample


def zscale_sample(data, sample_size, line_size):
    """DS9's zscale pixel sample (SAOImageDS9 tksao/frame/fitsdata.C, zSampleImage
    and zSubSample) of a 2-D array in FITS order (row 0 = FITS line 1), the whole
    array as the bound: every col_step-th pixel of every line_step-th row, about
    sample_size pixels with line_size per row; non-finite pixels are skipped (not
    replaced). Integer arithmetic as in the C code."""
    height, width = data.shape
    opt_npix_per_line = max(1, min(width, line_size))
    col_step = max(2, (width + opt_npix_per_line - 1) // opt_npix_per_line)
    npix_per_line = max(1, (width + col_step - 1) // col_step)
    min_nlines = max(1, sample_size // line_size)
    opt_nlines = max(min_nlines, min(height, (sample_size + npix_per_line - 1) // npix_per_line))
    line_step = max(2, height // opt_nlines)
    max_nlines = (height + line_step - 1) // line_step
    maxpix = npix_per_line * max_nlines
    sample = []
    n_taken = 0
    # DS9 loops "line" from (line_step + 1) / 2 while line < height and reads row line - 1.
    for line in range((line_step + 1) // 2, height, line_step):
        row = np.asarray(data[line - 1], dtype=np.float32)[0:npix_per_line * col_step:col_step]
        row = row[np.isfinite(row)]
        sample.append(row)
        n_taken += row.size
        if n_taken >= maxpix:
            break
    return np.concatenate(sample) if sample else np.empty(0, dtype=np.float32)


_GOOD, _BAD, _REJECT = 0, 1, 2   # DS9 PixelType


def _zscale_fit_line(sample, krej, ngrow, max_iterations, min_npixels, max_reject):
    """DS9/IRAF zFitLine on the sorted sample: iterative straight-line fit with
    krej-sigma rejection, growing each rejection by ngrow neighbours (forward
    neighbours only flagged until thresholded, as in zRejectPixels). Returns
    (number of pixels kept, slope per sample index)."""
    npix = sample.size
    xscale = np.float32(2.0 / (npix - 1))
    normx = (np.arange(npix) * xscale - 1.0).astype(np.float32)
    badpix = np.zeros(npix, dtype=np.int8)
    sumxsqr = float(np.sum(normx.astype(np.float64) ** 2))
    sumxz = float(np.sum(sample.astype(np.float64) * normx))
    sumx = 0.0
    sumz = float(np.sum(sample.astype(np.float64)))
    z0 = np.float32(sumz / npix)
    dz = np.float32(sumxz / sumxsqr)
    ngood = npix
    minpix = max(min_npixels, int(npix * max_reject))
    for _ in range(max_iterations):
        last_ngood = ngood
        flat = sample - (normx * dz + z0)
        good = badpix == _GOOD
        n = int(good.sum())
        sigma = 0.0
        if n >= 2:
            values = flat[good].astype(np.float64)
            variance = values.dot(values) / (n - 1) - values.sum() ** 2 / (n * (n - 1))
            sigma = float(np.sqrt(variance)) if variance > 0 else 0.0
        threshold = np.float32(sigma * krej)
        ngood = npix
        for i in range(npix):
            if badpix[i] == _BAD:
                ngood -= 1
            elif flat[i] < -threshold or flat[i] > threshold:
                for j in range(max(0, i - ngrow), min(npix, i + ngrow)):
                    if badpix[j] != _BAD:
                        if j <= i:
                            x, z = float(normx[j]), float(sample[j])
                            sumxsqr -= x * x
                            sumxz -= z * x
                            sumx -= x
                            sumz -= z
                            badpix[j] = _BAD
                            ngood -= 1
                        else:
                            badpix[j] = _REJECT
        if ngood > 0:
            rowrat = sumx / sumxsqr
            z0 = np.float32((sumz - rowrat * sumxz) / (ngood - rowrat * sumx))
            dz = np.float32((sumxz - z0 * sumx) / sumxsqr)
        if ngood >= last_ngood or ngood < minpix:
            break
    return ngood, float(dz * xscale)


def zscale_levels(data, contrast, sample_size, line_size):
    """DS9 "scale zscale" limits of a 2-D array in FITS order (fitsdata.C zscale,
    with DS9's constants: 2.5-sigma rejection, at most 5 iterations, at least 5
    pixels, give up and use min/max if more than half are rejected).

    Returns (black, white, number of pixels sampled)."""
    sample = np.sort(zscale_sample(data, sample_size, line_size))
    npix = sample.size
    if npix < 5:
        raise UnusableCutout(f"only {npix} finite pixels in the zscale sample")
    center = max(1, (npix + 1) // 2)
    zmin, zmax = float(sample[0]), float(sample[-1])
    if npix % 2 == 1 or center >= npix:
        median = float(sample[center - 1])
    else:
        median = float((sample[center - 1] + sample[center]) / np.float32(2))
    minpix = max(5, int(npix * 0.5))
    ngrow = max(1, int(npix * 0.01 + 0.5))
    ngood, slope = _zscale_fit_line(sample, 2.5, ngrow, 5, 5, 0.5)
    if ngood < minpix:
        return zmin, zmax, npix
    if contrast > 0:
        slope = slope / contrast
    return (max(zmin, median - (center - 1) * slope), min(zmax, median + (npix - center) * slope), npix)


def display_levels(data, method):
    """Black and white levels of the PNGs by the chosen method (config
    PNG_STRETCHES): "rubin" (stretch_limits, arXiv:2609.30361 Sect. 2.4), "zscale"
    (DS9's zscale, zscale_levels) or "percentile" (astropy PercentileInterval on
    all finite pixels). `data` is in FITS order, as written to the FITS file: DS9's
    zscale samples FITS rows, so the levels equal DS9's for that file (the other
    two methods do not depend on the orientation).

    Returns (vmin, vmax, n_sampled, sample)."""
    if method == "rubin":
        return stretch_limits(data, PNG_STRETCH_CENTRAL_FRACTION, PNG_STRETCH_SIGMA,
                              PNG_STRETCH_MAXITERS, PNG_STRETCH_MIN_SAMPLES)
    values = data[np.isfinite(data)]
    if values.size < PNG_STRETCH_MIN_SAMPLES:
        raise UnusableCutout(f"only {values.size} finite pixels in the cutout "
                             f"(need {PNG_STRETCH_MIN_SAMPLES})")
    if method == "zscale":
        vmin, vmax, n_sampled = zscale_levels(data, PNG_ZSCALE_CONTRAST, PNG_ZSCALE_SAMPLE, PNG_ZSCALE_LINE)
        sample = "ds9 grid"
    elif method == "percentile":
        vmin, vmax = (float(v) for v in PercentileInterval(PNG_STRETCH_PERCENTILE).get_limits(values))
        n_sampled, sample = int(values.size), "all"
    else:
        raise ValueError(f"unknown stretch {method!r}; choose one of {PNG_STRETCHES}")
    if not vmax > vmin:
        raise UnusableCutout(f"flat cutout: black level {vmin} = white level {vmax}")
    return vmin, vmax, n_sampled, sample


def grey_alpha(display, vmin, vmax):
    """Linear map of [vmin, vmax] onto 0-255 grey; alpha 0 on non-finite pixels."""
    finite = np.isfinite(display)
    scaled = np.where(finite, (display - vmin) / (vmax - vmin), 0.0)
    grey = np.round(np.clip(scaled, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha = np.where(finite, 255, 0).astype(np.uint8)
    return grey, alpha


def write_png(path, grey, alpha, text):
    """8-bit grey + alpha PNG, one image pixel per PNG pixel; `text` goes into
    PNG text chunks."""
    info = PngInfo()
    for key, value in text.items():
        info.add_text(key, str(value))
    Image.fromarray(np.dstack([grey, alpha])).save(path, pnginfo=info)


def write_annotated_png(path, grey, alpha, overlays, flip_x, n_rot, compass, title, pixel_scale):
    """The PNG's pixels with overlays, a compass and a legend. Pixels off the
    image(s) are transparent and show the white background.

    overlays: list of dicts with "kind" ("ellipse_start", "ellipse_end",
    "nominal", "footprint"), coordinates in cutout pixels (y up) and "colour",
    "label". compass: {"N": (dx, dy), "E": (dx, dy)} pixel vectors at the centre.
    The legend and the compass are outside the image, at a fixed size in points,
    so that they look the same whatever the shape of the cutout.
    """
    height, width = grey.shape
    rgba = np.dstack([grey, grey, grey, alpha])
    fig, ax = plt.subplots(figsize=_figure_size(height, width))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.imshow(rgba, origin="upper", interpolation="nearest")
    # Reticle ticks with a gap, so that the markers do not hide the object itself.
    gap, tick = max(6.0, 0.015 * min(width, height)), max(10.0, 0.03 * min(width, height))

    for item in overlays:
        kind, colour, label = item["kind"], item["colour"], item.get("label")
        if kind in ("ellipse_start", "ellipse_end", "footprint"):
            px, py = points_to_display(item["x"], item["y"], grey.shape, flip_x, n_rot)
            style = {"ellipse_start": dict(lw=1.0, ls="-"), "ellipse_end": dict(lw=1.0, ls="--"),
                     "footprint": dict(lw=0.8, ls=":")}[kind]
            ax.plot(px, py, color=colour, label=label, **style)
        elif kind == "nominal":
            (sx, ex), (sy, ey) = points_to_display(item["x"], item["y"], grey.shape, flip_x, n_rot)
            # start: ticks left and below the position; end: right and above, lighter.
            for (px, py), sign, part in (((sx, sy), 1.0, "start"), ((ex, ey), -1.0, "end")):
                ax.plot([px - sign * (gap + tick), px - sign * gap], [py, py], color=colour, lw=1.4,
                        label=f"{label}, {part}" if label else None, alpha=1.0 if sign > 0 else 0.6)
                ax.plot([px, px], [py + sign * gap, py + sign * (gap + tick)], color=colour, lw=1.4,
                        alpha=1.0 if sign > 0 else 0.6)
            motion = float(np.hypot(ex - sx, ey - sy))          # [display px]
            motion_text = f"motion {motion * pixel_scale:.1f}\""
            prefix = f"{label}, " if label else ""
            arrow = motion_arrow(sx, sy, ex, ey, gap, tick, MOTION_ARROW_MIN_PX)
            if arrow is not None:
                (ax0, ay0), (ax1, ay1) = arrow
                ax.annotate("", xy=(ax1, ay1), xytext=(ax0, ay0),
                            arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.0, shrinkA=0, shrinkB=0))
                ax.plot([], [], color=colour, lw=1.0, marker=">", markersize=4,
                        label=f"{prefix}{motion_text}")
            else:
                ax.plot([], [], " ", label=f"{prefix}{motion_text}")
        else:
            raise ValueError(f"unknown overlay kind {kind!r}")

    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_xlabel(f"display column [px, {pixel_scale:.3f}\"/px]")
    ax.set_ylabel("display row [px]")
    ax.set_title(title, fontsize=8)
    if ax.get_legend_handles_labels()[0]:
        # Outside the image, so that it does not cover the data.
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, framealpha=0.9,
                  borderaxespad=0.0)
    ax.add_artist(_compass_box(ax, compass, flip_x, n_rot))
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def motion_arrow(sx, sy, ex, ey, gap, tick, min_length):
    """Tail and head (display px) of the motion arrow from start (sx, sy) to end
    (ex, ey), or None when the motion is shorter than min_length px.

    The arrow is parallel to the trail and as long, offset sideways by
    2 gap + tick: the reticle ticks reach gap + tick from each position, so the
    arrow keeps one more gap clear of both the trail and the ticks."""
    motion = np.hypot(ex - sx, ey - sy)
    if motion < min_length:
        return None
    offset = 2 * gap + tick
    ox, oy = -(ey - sy) / motion * offset, (ex - sx) / motion * offset
    return (sx + ox, sy + oy), (ex + ox, ey + oy)


def _figure_size(height, width, long_side=8.0):
    """Figure size [in] whose image area has its longer side `long_side` inches,
    with room for the axis labels and the title."""
    image_w, image_h = ((long_side, long_side * height / width) if width >= height
                        else (long_side * width / height, long_side))
    return image_w + 0.9, max(image_h, 1.6) + 1.2


def display_wcs(wcs, shape, flip_x, n_rot):
    """WCS of the display image (the array of to_display before its final row
    reversal: row 0 at the bottom, y up), for RA/Dec axes.

    The display operations are a linear map of pixel coordinates, p' = M p + t.
    They act before the linear (CD/PC) step of the WCS, so CD' = CD M^-1 and
    CRPIX' = M CRPIX + t keep the WCS exact, TPV distortion included (TPV acts
    on intermediate world coordinates). SIP acts on pixel offsets and is refused.
    The result is checked against the input WCS at the corners and the centre.
    """
    if wcs.sip is not None or wcs.cpdis1 is not None or wcs.det2im1 is not None:
        raise ValueError("display_wcs: pixel-plane distortions (SIP/lookup tables) are not supported")
    height, width = shape
    to_disp = lambda x, y: _display_y_up(x, y, shape, flip_x, n_rot)
    probe_x = np.array([0.0, width - 1.0, 0.0, width - 1.0, (width - 1) / 2])
    probe_y = np.array([0.0, 0.0, height - 1.0, height - 1.0, (height - 1) / 2])
    dx, dy = to_disp(probe_x, probe_y)
    t = np.array(to_disp(0.0, 0.0), dtype=float)
    m = np.column_stack([np.array(to_disp(1.0, 0.0)) - t, np.array(to_disp(0.0, 1.0)) - t])
    assert np.allclose(m @ np.vstack([probe_x, probe_y]) + t[:, None], np.vstack([dx, dy]))
    m_inv = np.linalg.inv(m)

    out = wcs.deepcopy()
    if out.wcs.has_cd():
        out.wcs.cd = out.wcs.cd @ m_inv
    else:
        out.wcs.pc = out.wcs.get_pc() @ m_inv
    out.wcs.crpix = m @ (np.asarray(wcs.wcs.crpix) - 1.0) + t + 1.0   # FITS CRPIX is 1-based
    n_cols = width if n_rot % 2 == 0 else height
    n_rows = height if n_rot % 2 == 0 else width
    out.pixel_shape = (n_cols, n_rows)
    out.wcs.set()

    before = wcs.pixel_to_world(probe_x, probe_y)
    after = out.pixel_to_world(dx, dy)
    scale = np.mean(proj_plane_pixel_scales(wcs.celestial)) * 3600.0   # [arcsec/px]
    worst = np.max(before.separation(after).to_value(u.arcsec)) / scale
    if worst > 1e-6:
        raise AssertionError(f"display_wcs differs from the cutout WCS by {worst:.3g} px")
    return out


def _display_y_up(x, y, shape, flip_x, n_rot):
    """Cutout pixel (x, y; y up) -> display (column, y up; row 0 at the bottom)."""
    col, row = points_to_display(x, y, shape, flip_x, n_rot)
    n_rows = shape[0] if n_rot % 2 == 0 else shape[1]
    return col, n_rows - 1 - row


def write_plot_png(path, grey, alpha, wcs_display, title):
    """The PNG's pixels on RA/Dec axes (decimal degrees, from the WCS), with the
    title of the annotated PNG and nothing drawn over the image. `grey`/`alpha`
    are display arrays (row 0 at the top); `wcs_display` is from display_wcs."""
    height, width = grey.shape
    assert wcs_display.pixel_shape == (width, height), (wcs_display.pixel_shape, grey.shape)
    rgba = np.dstack([grey, grey, grey, alpha])
    fig = plt.figure(figsize=_figure_size(height, width))
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(projection=wcs_display)
    ax.set_facecolor("white")
    ax.imshow(np.flipud(rgba), origin="lower", interpolation="nearest")
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(-0.5, height - 0.5)
    ra, dec = ax.coords[0], ax.coords[1]
    ra.set_format_unit(u.deg, decimal=True)
    dec.set_format_unit(u.deg, decimal=True)
    ra.set_major_formatter("d.ddd")
    dec.set_major_formatter("d.ddd")
    ra.set_axislabel("RA (ICRS) [deg]")
    dec.set_axislabel("Dec (ICRS) [deg]")
    ax.set_title(title, fontsize=8)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _compass_box(ax, compass, flip_x, n_rot, size_pt=64.0, arrow_pt=24.0):
    """North and East arrows of fixed length in points (not in image pixels, so
    they are never stretched), in a box at the lower right, outside the image."""
    area = DrawingArea(size_pt, size_pt, 0.0, 0.0)
    centre = size_pt / 2.0
    for label in ("N", "E"):
        col, row = display_vector(*compass[label], flip_x, n_rot)
        dx, dy = col, -row                  # display rows grow downward; points grow upward
        norm = np.hypot(dx, dy)
        dx, dy = dx / norm * arrow_pt, dy / norm * arrow_pt
        area.add_artist(FancyArrowPatch((centre, centre), (centre + dx, centre + dy),
                                        arrowstyle="-|>", mutation_scale=9, color="black",
                                        lw=1.2, shrinkA=0, shrinkB=0))
        area.add_artist(Text(centre + 1.3 * dx, centre + 1.3 * dy, label, color="black",
                             ha="center", va="center", fontsize=9, fontweight="bold"))
    return AnchoredOffsetbox(loc="lower left", child=area, pad=0.0, frameon=False,
                             bbox_to_anchor=(1.01, 0.0), bbox_transform=ax.transAxes, borderpad=0.0)


def render(base, data, wcs, overlays, title, png_text, types, stretch, annotated_note=""):
    """Orientation, stretch (display_levels method `stretch`), and the PNGs in `types` ("png":
    <base>.png, "annotated": <base>_annotated.png, "plot": <base>_plot.png) of
    a cutout or mosaic (data in FITS order, with its WCS). Raises UnusableCutout
    when no stretch can show it. `annotated_note` is added to the title of the
    annotated PNG only (it describes its overlays). Without any PNG no stretch
    is computed (its columns are NaN). Returns the rendering record for the index."""
    height, width = data.shape
    xc, yc = (width - 1) / 2, (height - 1) / 2
    flip_x, n_rot, residual = display_orientation(wcs, xc, yc)
    record = {
        "covered_fraction": float(np.isfinite(data).mean()),
        "mirror_x": flip_x, "n_rot90": n_rot, "north_residual [deg]": residual,
        "stretch": "", "black_level": np.nan, "white_level": np.nan, "stretch_sample": "",
        "n_stretch_pixels": 0,
        "png": None, "annotated_png": None, "plot_png": None,
    }
    if not {"png", "annotated", "plot"} & types:
        return record
    display = to_display(data, flip_x, n_rot)
    vmin, vmax, n_sampled, sample = display_levels(data, stretch)   # FITS order, as DS9 reads it
    record.update({"stretch": stretch, "black_level": vmin, "white_level": vmax, "stretch_sample": sample,
                   "n_stretch_pixels": n_sampled})
    grey, alpha = grey_alpha(display, vmin, vmax)
    if "png" in types:
        record["png"] = base.with_name(base.name + ".png")
        write_png(record["png"], grey, alpha, {**png_text, "Stretch": stretch, "Black level": vmin, "White level": vmax,
                                               "Mirror x": flip_x, "rot90 turns": n_rot,
                                               "Software": f"j-pod {__version__}"})
    # title = f"{title}\nlinear stretch [{vmin:.4g}, {vmax:.4g}]   North {residual:+.2f}° from up"
    if "annotated" in types:
        record["annotated_png"] = base.with_name(base.name + "_annotated.png")
        compass = {"N": _unit_pixel_vector(wcs, xc, yc, 0.0), "E": _unit_pixel_vector(wcs, xc, yc, 90.0)}
        pixel_scale = float(np.mean(proj_plane_pixel_scales(wcs.celestial)) * 3600.0)
        note = f"\n{annotated_note}" if annotated_note else ""
        write_annotated_png(record["annotated_png"], grey, alpha, overlays, flip_x, n_rot, compass,
                            title + note, pixel_scale)
    if "plot" in types:
        record["plot_png"] = base.with_name(base.name + "_plot.png")
        write_plot_png(record["plot_png"], grey, alpha, display_wcs(wcs, data.shape, flip_x, n_rot), title)
    return record


def _output_paths(record, fits_path, out_dir):
    """Index columns of the files written ('' for those not asked for)."""
    as_text = lambda path: str(path.relative_to(out_dir)) if path is not None else ""
    return {"fits": as_text(fits_path), "png": as_text(record["png"]),
            "annotated_png": as_text(record["annotated_png"]),
            "plot_png": as_text(record["plot_png"])}


def _unit_pixel_vector(wcs, x, y, position_angle_deg, step=10 * u.arcsec):
    """Pixel vector (y up) of a sky direction (PA North through East) at (x, y)."""
    centre = wcs.pixel_to_world(x, y)
    shifted = centre.directional_offset_by(position_angle_deg * u.deg, step)
    x1, y1 = wcs.world_to_pixel(shifted)
    return float(x1 - x), float(y1 - y)


# ---------------------------------------------------------------------------
# FITS output
# ---------------------------------------------------------------------------
def write_fits(path, data, wcs, cards, extra_hdus=()):
    """FITS file with the data, its WCS and the given cards {key: (value, comment)}."""
    header = fits.Header()
    for key, (value, comment) in cards.items():
        header[key] = (value, comment)
    header.update(wcs.to_header(relax=True))
    hdus = [fits.PrimaryHDU(data=data, header=header), *extra_hdus]
    fits.HDUList(hdus).writeto(path, overwrite=False)


def _source_cards(header):
    """Cards of the source image kept in a single-image cutout (CUTOUT_HEADER_CARDS)."""
    return {card: (header[card], header.comments[card]) for card in CUTOUT_HEADER_CARDS if card in header}


def _safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", str(name))


# ---------------------------------------------------------------------------
# Object-image pairs
# ---------------------------------------------------------------------------
@dataclass
class ImageHeader:
    """What the cutouts need from one image, read from its header only."""
    path: Path
    name: str
    wcs: WCS
    nx: int
    ny: int
    pixel_scale: float        # arcsec / px
    start: Time
    end: Time
    night: str
    header: fits.Header
    filter_name: str


@dataclass
class Pair:
    """One row of a result table, with its geometry in the image's pixels."""
    name: str
    image: ImageHeader
    x0: float                 # predicted position at the exposure start [px]
    y0: float
    x1: float                 # ... at the exposure end [px]
    y1: float
    a: float                  # 3-sigma semi-major axis [px]
    b: float                  # 3-sigma semi-minor axis [px]
    angle: float              # major axis, CCW from +x [deg]
    ra0: float                # [deg]
    dec0: float
    ra1: float
    dec1: float
    smaa: float               # [arcsec]
    smia: float               # [arcsec]
    lov_pa: float             # [deg]
    v: float                  # [mag]
    p_pos: float
    p_mag: float
    p_det: float
    exptime: float = np.nan   # [s] header exposure time (j-pod's exptime column)
    fwhm: float = np.nan      # [arcsec] FWHM j-pod used for the image (seeing)
    m50: float = np.nan       # [mag] 50% completeness limit P_mag used, in the limit's band
    m_lim_source: str = ""    # "header" / "calculated" (image filter), "V", or "" (unknown)
    m50_v: float = np.nan     # [mag] m50 as a V magnitude (m50_in_v)
    trailing_loss: float = np.nan   # [mag] j-pod trailing loss (NaN without an FWHM)


def night_of(start, longitude_east_deg):
    """Night label (date of the evening, YYYY-MM-DD): the local-mean-time date at
    the observatory, changing at local noon."""
    lon = (longitude_east_deg + 180.0) % 360.0 - 180.0
    local_noon_shifted = start.utc + (lon / 15.0 - 12.0) * u.hour
    return local_noon_shifted.datetime.date().isoformat()


def _observatory_longitude(code):
    """East longitude [deg] of an MPC code, from the j-pod observatory list."""
    with open(OBSCODES_JSON, encoding="utf-8") as handle:
        entry = json.load(handle).get(str(code))
    if entry is None or "Longitude" not in entry:
        raise ValueError(f"no longitude for observatory code {code!r} in {OBSCODES_JSON}: "
                         "the night of an image cannot be defined")
    return float(entry["Longitude"])


def m50_in_v(m50, m_lim_source, filter_name):
    """The 50% completeness limit as a predicted V magnitude, comparable with V.

    j-pod's m50 is in the band of its limit: the image's filter for a MAGLIM or a
    calculated native-filter limit ("header", "calculated"), V for "V". In a filter,
    P_mag averages over the taxonomic complexes (V - m colours c_k, fractions f_k,
    config V_MINUS_FILTER and TAXON_FRACTIONS), so an object is at its 50% point
    when V ~ m50 + sum_k f_k c_k (exact for equal colours; the colour spread of
    +-0.04 mag moves it by < 0.01 mag for sigma >= 0.3). NaN when unknown."""
    if m_lim_source == "" or not np.isfinite(m50):
        return np.nan
    if m_lim_source == "V":
        return float(m50)
    if m_lim_source in ("header", "calculated"):
        colours, fractions = filter_colours(filter_name, V_MINUS_FILTER, TAXON_FRACTIONS)
        return float(m50 + np.sum(fractions * colours))
    raise ValueError(f"unknown m_lim_source {m_lim_source!r} (j-pod writes header, calculated or V)")


def _condition_values(row):
    """(exptime, fwhm, m50, m_lim_source, trailing_loss) of a result-table row; NaN / "" if absent."""
    def number(column):
        return float(row[column]) if column in row.index and pd.notna(row[column]) else np.nan
    source = row["m_lim_source"] if "m_lim_source" in row.index and pd.notna(row["m_lim_source"]) else ""
    return (number("exptime [s]"), number("FWHM [arcsec]"), number("m50 [mag]"), str(source),
            number("trailing_loss [mag]"))


def conditions_text(pair):
    """Exposure time, seeing and m50 (as V) of the pair's image, for the titles."""
    exptime = f"{pair.exptime:g} s" if np.isfinite(pair.exptime) else "n/a"
    seeing = f"{pair.fwhm:.2f}\"" if np.isfinite(pair.fwhm) else "n/a"
    m50 = f"{pair.m50_v:.2f}" if np.isfinite(pair.m50_v) else "n/a"
    return f"exp {exptime}   seeing {seeing}   m50(V) = {m50}"


def trailing_text(pair):
    """V and j-pod's trailing loss, V + loss = the magnitude P_mag compares with
    m50 (V_trailing), for the titles."""
    if not np.isfinite(pair.trailing_loss):
        return f"V + trailing loss = {pair.v:.2f} + n/a"
    return f"V + trailing loss = {pair.v:.2f} + {pair.trailing_loss:.2f} = {pair.v + pair.trailing_loss:.2f}"


def read_pairs(selected, files):
    """Pairs of the selected result-table rows, from the image headers only.

    The pixel positions and ellipse angles are computed exactly as j-pod does
    (add_ellipse_image_angle, filter_in_image); every row passed j-pod's overlap
    filter, so none may drop here."""
    pairs = []
    for prefix, rows in sorted(selected.items()):
        path = files[prefix]
        info = load_image(str(path), OBSERVATORY_FALLBACK, TIME_REFERENCE, DATE_OBS,
                          OBSCODES_JSON, read_data=False)
        image = ImageHeader(path=path, name=path.name, wcs=info.wcs, nx=info.nx, ny=info.ny,
                            pixel_scale=info.pixel_scale, start=info.start_obs, end=info.end_obs,
                            night=night_of(info.start_obs, _observatory_longitude(info.observatory_code)),
                            header=info.header, filter_name=info.filter_name)
        table = _geometry_table(rows)
        add_ellipse_image_angle(table, info)
        table = filter_in_image(table, info)
        if len(table) != len(rows):
            raise ValueError(f"{path.name}: {len(rows) - len(table)} result-table rows no longer "
                             "overlap the image; the table does not belong to this image")
        scale = info.pixel_scale
        for row, (_, csv_row) in zip(table, rows.iterrows()):
            if str(row["Name"]) != str(csv_row["Name"]):
                raise AssertionError(f"{path.name}: rows out of order ({row['Name']} vs {csv_row['Name']})")
            exptime, fwhm, m50, source, trailing_loss = _condition_values(csv_row)
            pairs.append(Pair(
                name=str(row["Name"]), image=image,
                x0=float(row["x_pix"]), y0=float(row["y_pix"]),
                x1=float(row["x_pix_end"]), y1=float(row["y_pix_end"]),
                a=row["SMAA_3sigma"].to_value(u.arcsec) / scale,
                b=row["SMIA_3sigma"].to_value(u.arcsec) / scale,
                angle=row["ellipse_angle"].to_value(u.deg),
                ra0=row["RA"].to_value(u.deg), dec0=row["DEC"].to_value(u.deg),
                ra1=row["RA_end"].to_value(u.deg), dec1=row["DEC_end"].to_value(u.deg),
                smaa=row["SMAA_3sigma"].to_value(u.arcsec), smia=row["SMIA_3sigma"].to_value(u.arcsec),
                lov_pa=row["LOV_PA"].to_value(u.deg), v=row["V"].to_value(u.mag),
                p_pos=float(row["P_pos"]), p_mag=float(row["P_mag"]), p_det=float(row["P_det"]),
                exptime=exptime, fwhm=fwhm, m50=m50, m_lim_source=source,
                m50_v=m50_in_v(m50, source, info.filter_name), trailing_loss=trailing_loss,
            ))
    return pairs


def pair_overlays(pair, to_target, colours, label, draw_ellipse, draw_nominal):
    """Overlays of a pair, mapped by to_target from the image's pixels to the
    cutout's (y up). colours: (ellipse colour, ephemeris-position colour)."""
    ellipse_colour, nominal_colour = colours
    overlays = []
    if draw_ellipse:
        for kind, (x, y) in (("ellipse_start", (pair.x0, pair.y0)), ("ellipse_end", (pair.x1, pair.y1))):
            ex, ey = to_target(*ellipse_outline(x, y, pair.a, pair.b, pair.angle))
            part = "start" if kind == "ellipse_start" else "end"
            overlays.append({"kind": kind, "x": ex, "y": ey, "colour": ellipse_colour,
                             "label": f"{label}{ELLIPSE_NSIGMA:g}σ ellipse, {part}"})
    if draw_nominal:
        nx_, ny_ = to_target(np.array([pair.x0, pair.x1]), np.array([pair.y0, pair.y1]))
        overlays.append({"kind": "nominal", "x": nx_, "y": ny_, "colour": nominal_colour,
                         "label": f"{label}ephemeris"})
    return overlays


class _ImageData:
    """The last few images read, as float arrays (a T80Cam image is ~340 MB)."""

    def __init__(self, size):
        self.size = size
        self.cache = OrderedDict()

    def get(self, image):
        if image.path not in self.cache:
            info = load_image(str(image.path), OBSERVATORY_FALLBACK, TIME_REFERENCE, DATE_OBS,
                              OBSCODES_JSON, read_data=True)
            self.cache[image.path] = np.asarray(info.data, dtype=np.result_type(info.data.dtype, np.float32))
            while len(self.cache) > self.size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(image.path)
        return self.cache[image.path]


# ---------------------------------------------------------------------------
# Single-image cutouts (native pixels)
# ---------------------------------------------------------------------------
def _condition_cards(pair, suffix):
    """FITS cards of the image conditions (suffix "" or the image number); NaN
    values are left out (FITS cannot hold NaN)."""
    cards = {}
    for key, value, comment in (
            (f"EXPT{suffix}", pair.exptime, "[s] exposure time (j-pod exptime)"),
            (f"FWHM{suffix}", pair.fwhm, "[arcsec] FWHM j-pod used (seeing)"),
            (f"M50_{suffix}" if suffix else "M50", pair.m50, f"[mag] j-pod m50 ({pair.m_lim_source or 'n/a'} band)"),
            (f"M50V{suffix}", pair.m50_v, "[mag] m50 as a predicted V (m50_in_v)"),
            (f"TRLOSS{suffix}", pair.trailing_loss, "[mag] j-pod trailing loss")):
        if np.isfinite(value):
            cards[key] = (float(value), comment)
    return cards


def single_cutout(pair, data, out_dir, draw_ellipse, draw_nominal, types, stretch):
    """Cutout of one image around one pair. Returns (index_row, None) or
    (None, skipped_row)."""
    image = pair.image
    base = {"Name": pair.name, "image": image.name, "night": image.night,
            "P_pos": pair.p_pos, "P_mag": pair.p_mag, "P_det": pair.p_det, "SMAA_3sigma [arcsec]": pair.smaa}
    pad = CUTOUT_PADDING_ARCSEC / image.pixel_scale
    box = cutout_box(pair.x0, pair.y0, pair.x1, pair.y1, pair.a, pair.b, pair.angle, pad,
                     image.nx, image.ny, CUTOUT_MIN_SIDE_PX, CUTOUT_MAX_OUTSIDE_PX)
    ix0, ix1, iy0, iy1 = box
    width, height = ix1 - ix0 + 1, iy1 - iy0 + 1
    if max(width, height) > CUTOUT_MAX_SIDE_PX:
        return None, {**base, "width [px]": width, "height [px]": height,
                      "reason": f"cutout wider than CUTOUT_MAX_SIDE_PX = {CUTOUT_MAX_SIDE_PX}"}
    cutout = extract_cutout(data, image.wcs, box)

    # The cutout WCS must put the predicted position where the image WCS does.
    cx, cy = cutout.wcs.world_to_pixel(SkyCoord(pair.ra0 * u.deg, pair.dec0 * u.deg, frame="icrs"))
    if not (abs(cx - (pair.x0 - ix0)) < 1e-6 and abs(cy - (pair.y0 - iy0)) < 1e-6):
        raise AssertionError(f"{pair.name} in {image.name}: cutout WCS offset "
                             f"({cx - (pair.x0 - ix0)}, {cy - (pair.y0 - iy0)}) px")

    folder = out_dir / _safe_name(pair.name)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / image.path.stem
    overlays = pair_overlays(pair, lambda x, y: (np.asarray(x) - ix0, np.asarray(y) - iy0),
                             OVERLAY_COLOURS[0], "", draw_ellipse, draw_nominal)
    title = (f"{pair.name}   {image.name}\nV = {pair.v:.2f}   "
             f"P_pos = {pair.p_pos:.3g}   P_mag = {pair.p_mag:.3g}   P_det = {pair.p_det:.3g}\n"
             f"{conditions_text(pair)}\n{trailing_text(pair)}")
    # The ellipse size goes on the annotated PNG only (the plot PNG has no ellipse).
    note = f"{ELLIPSE_NSIGMA:g}σ ellipse {pair.smaa:.1f}\" x {pair.smia:.1f}\""
    try:
        rendering = render(stem, cutout.data, cutout.wcs, overlays, title, {
            "Object": pair.name, "Source image": image.name,
            "Exposure start (UTC)": image.start.utc.isot}, types, stretch, annotated_note=note)
    except UnusableCutout as error:
        return None, {**base, "width [px]": width, "height [px]": height, "reason": str(error)}

    fits_path = stem.with_name(stem.name + ".fits") if "fits" in types else None
    if fits_path is not None:
        write_fits(fits_path, cutout.data, cutout.wcs, {
            **_source_cards(image.header),
            "OBJECT": (pair.name, "NEA designation (j-pod catalog)"),
            "SRCIMAGE": (image.name, "source image"),
            "DATE-BEG": (image.start.utc.isot, "exposure start (UTC)"),
            "DATE-END": (image.end.utc.isot, "exposure end (UTC)"),
            "NIGHT": (image.night, "night (local date of the evening)"),
            "XORIGIN": (ix0, "0-based x of cutout pixel 0 in the source image"),
            "YORIGIN": (iy0, "0-based y of cutout pixel 0 in the source image"),
            "RA_BEG": (pair.ra0, "[deg] predicted RA at exposure start"),
            "DEC_BEG": (pair.dec0, "[deg] predicted Dec at exposure start"),
            "RA_END": (pair.ra1, "[deg] predicted RA at exposure end"),
            "DEC_END": (pair.dec1, "[deg] predicted Dec at exposure end"),
            "SMAA3SIG": (pair.smaa, "[arcsec] 3-sigma semi-major axis"),
            "SMIA3SIG": (pair.smia, "[arcsec] 3-sigma semi-minor axis"),
            "LOV_PA": (pair.lov_pa, "[deg] major-axis PA, North through East"),
            "VPRED": (pair.v, "[mag] predicted V"),
            "P_POS": (pair.p_pos, "j-pod P_pos in this image"),
            "P_MAG": (pair.p_mag, "j-pod P_mag in this image"),
            "P_DET": (pair.p_det, "j-pod P_det in this image"),
            **_condition_cards(pair, ""),
            "JPODVER": (__version__, "j-pod version"),
        })
    return {
        **base,
        "start_utc": image.start.utc.isot, "end_utc": image.end.utc.isot, "V [mag]": pair.v,
        "exptime [s]": pair.exptime, "FWHM [arcsec]": pair.fwhm, "m50 [mag]": pair.m50,
        "m_lim_source": pair.m_lim_source, "m50_V [mag]": pair.m50_v,
        "trailing_loss [mag]": pair.trailing_loss,
        "x_start [px]": pair.x0, "y_start [px]": pair.y0, "x_end [px]": pair.x1, "y_end [px]": pair.y1,
        "x_origin [px]": ix0, "y_origin [px]": iy0, "width [px]": width, "height [px]": height,
        **{k: v for k, v in rendering.items() if k not in ("png", "annotated_png", "plot_png")},
        **_output_paths(rendering, fits_path, out_dir),
    }, None


# ---------------------------------------------------------------------------
# Mosaics of the images of one night
# ---------------------------------------------------------------------------
def mosaic_grid(pairs):
    """North-up, east-left TAN grid holding the swept 3-sigma ellipse regions of
    all pairs (each in its own image), at the median pixel scale of the images.

    Same sizing rules as a single cutout: padding, minimum side, and clipping to
    the images' footprints extended by CUTOUT_MAX_OUTSIDE_PX. Returns (wcs, shape)."""
    starts = SkyCoord([p.ra0 for p in pairs] + [p.ra1 for p in pairs],
                      [p.dec0 for p in pairs] + [p.dec1 for p in pairs], unit="deg", frame="icrs")
    xyz = starts.cartesian.xyz.value.mean(axis=1)
    centre = SkyCoord(x=xyz[0], y=xyz[1], z=xyz[2], representation_type="cartesian",
                      frame="icrs").spherical
    scale_deg = float(np.median([p.image.pixel_scale for p in pairs])) / 3600.0
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.radesys = "ICRS"
    wcs.wcs.crval = [centre.lon.deg, centre.lat.deg]
    wcs.wcs.crpix = [1.0, 1.0]          # pixel 0 at the tangent point, moved below
    wcs.wcs.cd = [[-scale_deg, 0.0], [0.0, scale_deg]]

    region_x, region_y, foot_x, foot_y = [], [], [], []
    for p in pairs:
        for x, y in ((p.x0, p.y0), (p.x1, p.y1)):
            ex, ey = ellipse_outline(x, y, p.a, p.b, p.angle, n_points=73)
            gx, gy = wcs.world_to_pixel(p.image.wcs.pixel_to_world(ex, ey))
            region_x.append(gx)
            region_y.append(gy)
        bx, by = _image_border(p.image)
        gx, gy = wcs.world_to_pixel(p.image.wcs.pixel_to_world(bx, by))
        foot_x.append(gx)
        foot_y.append(gy)
    region_x, region_y = np.concatenate(region_x), np.concatenate(region_y)
    foot_x, foot_y = np.concatenate(foot_x), np.concatenate(foot_y)
    pad = CUTOUT_PADDING_ARCSEC / (scale_deg * 3600.0)
    bounds = []
    for values, footprint in ((region_x, foot_x), (region_y, foot_y)):
        lo, hi = values.min() - pad, values.max() + pad
        if hi - lo < CUTOUT_MIN_SIDE_PX:
            mid = (lo + hi) / 2.0
            lo, hi = mid - CUTOUT_MIN_SIDE_PX / 2.0, mid + CUTOUT_MIN_SIDE_PX / 2.0
        lo = max(lo, footprint.min() - CUTOUT_MAX_OUTSIDE_PX)
        hi = min(hi, footprint.max() + CUTOUT_MAX_OUTSIDE_PX)
        i0, i1 = int(np.floor(lo + 0.5)), int(np.floor(hi + 0.5))
        if (i1 - i0 + 1) % 2 == 0:
            i1 += 1
        bounds += [i0, i1]
    ix0, ix1, iy0, iy1 = bounds
    wcs.wcs.crpix = [1.0 - ix0, 1.0 - iy0]
    return wcs, (iy1 - iy0 + 1, ix1 - ix0 + 1)


def _image_border(image, n_per_side=50):
    """Points along the edge of an image ([-0.5, n - 0.5] in pixels), closed."""
    t = np.linspace(0.0, 1.0, n_per_side, endpoint=False)
    x_lo, x_hi, y_lo, y_hi = -0.5, image.nx - 0.5, -0.5, image.ny - 0.5
    x = np.concatenate([x_lo + t * (x_hi - x_lo), np.full(n_per_side, x_hi),
                        x_hi - t * (x_hi - x_lo), np.full(n_per_side, x_lo), [x_lo]])
    y = np.concatenate([np.full(n_per_side, y_lo), y_lo + t * (y_hi - y_lo),
                        np.full(n_per_side, y_hi), y_hi - t * (y_hi - y_lo), [y_lo]])
    return x, y


def grid_in_image(grid_wcs, shape, image):
    """Pixel coordinates in the image of every grid pixel centre, and the mask of
    grid pixels inside the image."""
    yy, xx = np.mgrid[0: shape[0], 0: shape[1]]
    x, y = image.wcs.world_to_pixel(grid_wcs.pixel_to_world(xx, yy))
    inside = (x >= -0.5) & (x <= image.nx - 0.5) & (y >= -0.5) & (y <= image.ny - 0.5)
    return x, y, inside


def resample_bilinear(data, x, y, inside):
    """Bilinear interpolation of data at pixel positions (x, y), NaN outside the
    image. A NaN pixel spreads NaN to its interpolation neighbours."""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    # mode="nearest" only serves the half pixel between the outer pixel centres and the edge.
    out[inside] = map_coordinates(data, [y[inside], x[inside]], order=1, mode="nearest")
    return out


def footprint_overlap(image, other, n_side=41):
    """Fraction of the whole footprint of `image` that lies on `other`, from an
    n_side x n_side grid of points over `image` mapped through both WCSs. Points
    whose position in `other` cannot be computed (far outside it: NaN) count as
    outside."""
    xs = np.linspace(0.0, image.nx - 1.0, n_side)
    ys = np.linspace(0.0, image.ny - 1.0, n_side)
    xx, yy = np.meshgrid(xs, ys)
    x, y = other.wcs.world_to_pixel(image.wcs.pixel_to_world(xx.ravel(), yy.ravel()))
    with np.errstate(invalid="ignore"):
        inside = (x >= -0.5) & (x <= other.nx - 0.5) & (y >= -0.5) & (y <= other.ny - 0.5)
    return float(inside.mean())


def mosaic_layers(same_field, covers_grid):
    """Split one night's images (in time order) into mosaics: an image joins the
    first mosaic that holds no image of the same field; otherwise it starts a new
    one (a repeated exposure of a field). Images with no pixel on the grid are
    left out.

    same_field: boolean matrix [k, j]; covers_grid: booleans. Returns lists of indices."""
    layers = []
    for k in range(len(covers_grid)):
        if not covers_grid[k]:
            continue
        for members in layers:
            if not any(same_field[k][j] for j in members):
                members.append(k)
                break
        else:
            layers.append([k])
    return layers


def mosaic_sky(values, data, method):
    """Sky level removed from one image before it is stitched into a mosaic.

    method "none": 0. method "sky": sigma-clipped median (MOSAIC_SKY_SIGMA,
    MOSAIC_SKY_MAXITERS) of the image's resampled pixels on the mosaic grid, the
    local sky; when fewer than MOSAIC_SKY_MIN_PIXELS of them are finite (a thin
    sliver of the image), of a regular subsample of the whole image instead.
    Returns (sky, where it was measured)."""
    if method == "none":
        return 0.0, "none"
    if method != "sky":
        raise ValueError(f"unknown MOSAIC_BACKGROUND {method!r} (expected 'none' or 'sky')")
    local = values[np.isfinite(values)]
    if local.size >= MOSAIC_SKY_MIN_PIXELS:
        sample, where = local, "mosaic area"
    else:
        step = max(1, int(np.sqrt(data.size / 1e6)))   # ~1e6 pixels of the whole image
        whole = data[::step, ::step]
        sample, where = whole[np.isfinite(whole)], "whole image"
    if sample.size < MOSAIC_SKY_MIN_PIXELS:
        raise UnusableCutout(f"only {sample.size} finite pixels to measure the sky")
    kept = sigma_clip(sample, sigma=MOSAIC_SKY_SIGMA, maxiters=MOSAIC_SKY_MAXITERS,
                      cenfunc="median", stdfunc="std", masked=False, axis=None)
    return float(np.median(kept)), where


def night_mosaics(pairs, cache, out_dir, draw_ellipse, draw_nominal, types, stretch):
    """Mosaics of the pairs of one object and one night (several images).
    Returns (index_rows, skipped_rows)."""
    pairs = sorted(pairs, key=lambda p: p.image.start.utc.jd)
    name, night = pairs[0].name, pairs[0].image.night
    grid_wcs, shape = mosaic_grid(pairs)
    base = {"Name": name, "night": night, "images": ";".join(p.image.name for p in pairs)}
    if max(shape) > CUTOUT_MAX_SIDE_PX:
        return [], [{**base, "width [px]": shape[1], "height [px]": shape[0],
                     "reason": f"mosaic wider than CUTOUT_MAX_SIDE_PX = {CUTOUT_MAX_SIDE_PX}"}]
    positions = [grid_in_image(grid_wcs, shape, p.image) for p in pairs]
    # Same field: whole footprints (not only the parts on the grid, which can be
    # thin slivers) share more than MOSAIC_MAX_SHARED_FRACTION of either image.
    n = len(pairs)
    same_field = [[False] * n for _ in range(n)]
    for k in range(n):
        for j in range(k):
            shared = max(footprint_overlap(pairs[k].image, pairs[j].image),
                         footprint_overlap(pairs[j].image, pairs[k].image))
            same_field[k][j] = same_field[j][k] = shared > MOSAIC_MAX_SHARED_FRACTION
    layers = [layer for layer in mosaic_layers(same_field, [bool(inside.any()) for _, _, inside in positions])
              if len(layer) > 1]
    index_rows, skipped_rows = [], []
    for n_layer, layer in enumerate(layers, start=1):
        mosaic = np.full(shape, np.nan)
        source = np.full(shape, -1, dtype=np.int16)    # which image each pixel comes from
        skies = []
        for k in layer:   # time order: the earliest exposure fills a pixel first
            x, y, inside = positions[k]
            data = cache.get(pairs[k].image)
            values = resample_bilinear(data, x, y, inside)
            sky, sky_source = mosaic_sky(values, data, MOSAIC_BACKGROUND)
            skies.append((sky, sky_source))
            values = values - sky
            fill = np.isnan(mosaic) & np.isfinite(values)
            mosaic[fill] = values[fill]
            source[fill] = layer.index(k)
        members = [pairs[k] for k in layer]
        folder = out_dir / _safe_name(name)
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / f"mosaic_{night}_{n_layer}"
        overlays = []
        for j, p in enumerate(members):
            colours = OVERLAY_COLOURS[j % len(OVERLAY_COLOURS)]
            to_grid = (lambda image: lambda x, y: grid_wcs.world_to_pixel(
                image.wcs.pixel_to_world(np.asarray(x, dtype=float), np.asarray(y, dtype=float))))(p.image)
            label = f"{j + 1}: {p.image.start.utc.isot[11:19]} "
            overlays += pair_overlays(p, to_grid, colours, label, draw_ellipse, draw_nominal)
            fx, fy = to_grid(*_image_border(p.image))
            overlays.append({"kind": "footprint", "x": fx, "y": fy, "colour": colours[0],
                             "label": f"{j + 1}: {p.image.name}"})
        # One line per image, numbered as in the legend. The P_pos of different
        # exposures are not summed: they refer to different epochs (and fields), so
        # their sum is the expected number of these exposures holding the object,
        # not a probability.
        title = "\n".join(
            [f"{name}   night {night}   mosaic {n_layer} of {len(layers)}: {len(members)} images, "
             "resampled (bilinear)"]
            + [f"{j + 1}: {p.image.start.utc.isot[11:19]} UTC   P_pos = {p.p_pos:.3g}   "
               f"P_mag = {p.p_mag:.3g}   P_det = {p.p_det:.3g}   {conditions_text(p)}   "
               f"{trailing_text(p)}"
               for j, p in enumerate(members)])
        # Only the annotated PNG has overlays, and only with --draw-ellipse.
        note = f"{ELLIPSE_NSIGMA:g}σ ellipses drawn at each image's own epoch" if draw_ellipse else ""
        record = {**base, "mosaic": n_layer, "images": ";".join(p.image.name for p in members),
                  "start_utc": ";".join(p.image.start.utc.isot for p in members),
                  "P_pos": ";".join(f"{p.p_pos:.6g}" for p in members),
                  "P_mag": ";".join(f"{p.p_mag:.6g}" for p in members),
                  "P_det": ";".join(f"{p.p_det:.6g}" for p in members),
                  "exptime [s]": ";".join(f"{p.exptime:g}" for p in members),
                  "FWHM [arcsec]": ";".join(f"{p.fwhm:.4g}" for p in members),
                  "m50 [mag]": ";".join(f"{p.m50:.4f}" for p in members),
                  "m_lim_source": ";".join(p.m_lim_source for p in members),
                  "m50_V [mag]": ";".join(f"{p.m50_v:.4f}" for p in members),
                  "V [mag]": ";".join(f"{p.v:.4f}" for p in members),
                  "trailing_loss [mag]": ";".join(f"{p.trailing_loss:.4f}" for p in members),
                  "background": MOSAIC_BACKGROUND,
                  "sky": ";".join(f"{sky:.6g}" for sky, _ in skies),
                  "sky_from": ";".join(source for _, source in skies),
                  "width [px]": shape[1], "height [px]": shape[0]}
        try:
            rendering = render(stem, mosaic, grid_wcs, overlays, title, {
                "Object": name, "Night": night, "Source images": record["images"]}, types,
                stretch, annotated_note=note)
        except UnusableCutout as error:
            skipped_rows.append({**record, "reason": str(error)})
            continue
        cards = {
            "OBJECT": (name, "NEA designation (j-pod catalog)"),
            "NIGHT": (night, "night (local date of the evening)"),
            "MOSAIC": (n_layer, "mosaic number within the night"),
            "NIMAGES": (len(members), "number of source images"),
            "RESAMPLE": ("bilinear", "resampling onto this grid"),
            "OVERLAP": ("earliest", "image shown where images overlap"),
            "JPODVER": (__version__, "j-pod version"),
        }
        cards["BACKGRND"] = (MOSAIC_BACKGROUND, "per-image background removed before stitching")
        for j, p in enumerate(members, start=1):
            cards[f"IMAGE{j}"] = (p.image.name, f"source image {j} (SOURCE = {j - 1})")
            cards[f"SKY{j}"] = (skies[j - 1][0], f"sky subtracted from image {j} ({skies[j - 1][1]})")
            cards[f"TBEG{j}"] = (p.image.start.utc.isot, f"exposure start of image {j} (UTC)")
            cards[f"P_POS{j}"] = (p.p_pos, f"j-pod P_pos in image {j}")
            cards[f"P_MAG{j}"] = (p.p_mag, f"j-pod P_mag in image {j}")
            cards[f"P_DET{j}"] = (p.p_det, f"j-pod P_det in image {j}")
            cards.update(_condition_cards(p, str(j)))
        fits_path = stem.with_name(stem.name + ".fits") if "fits" in types else None
        if fits_path is not None:
            source_hdu = fits.ImageHDU(data=source, name="SOURCE")
            source_hdu.header["COMMENT"] = "index of the source image of each pixel (IMAGEn: n - 1), -1: none"
            write_fits(fits_path, mosaic, grid_wcs, cards, extra_hdus=(source_hdu,))
        index_rows.append({
            **record,
            **{k: v for k, v in rendering.items() if k not in ("png", "annotated_png", "plot_png")},
            **_output_paths(rendering, fits_path, out_dir),
        })
    return index_rows, skipped_rows


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
# (3-sigma ellipse, ephemeris position) colours: image 1 of a mosaic and single
# cutouts, then the other images of a mosaic. Warm for ellipses, cool for positions.
OVERLAY_COLOURS = (("darkorange", "limegreen"), ("magenta", "cyan"),
                   ("gold", "mediumpurple"), ("red", "dodgerblue"), ("saddlebrown", "teal"))
TYPES = ("png", "annotated", "plot", "fits")


def settings():
    """Every setting that shapes the cutouts and PNGs, for run_info.json."""
    return {
        "CUTOUT_MIN_SIDE_PX": CUTOUT_MIN_SIDE_PX,
        "CUTOUT_PADDING_ARCSEC": CUTOUT_PADDING_ARCSEC,
        "CUTOUT_MAX_OUTSIDE_PX": CUTOUT_MAX_OUTSIDE_PX,
        "CUTOUT_MAX_SIDE_PX": CUTOUT_MAX_SIDE_PX,
        "MOSAIC_MAX_SHARED_FRACTION": MOSAIC_MAX_SHARED_FRACTION,
        "MOSAIC_BACKGROUND": MOSAIC_BACKGROUND,
        "MOSAIC_SKY_SIGMA": MOSAIC_SKY_SIGMA,
        "MOSAIC_SKY_MAXITERS": MOSAIC_SKY_MAXITERS,
        "MOSAIC_SKY_MIN_PIXELS": MOSAIC_SKY_MIN_PIXELS,
        "ELLIPSE_NSIGMA": ELLIPSE_NSIGMA,
        "PNG_STRETCH_CENTRAL_FRACTION": PNG_STRETCH_CENTRAL_FRACTION,
        "PNG_STRETCH_SIGMA": PNG_STRETCH_SIGMA,
        "PNG_STRETCH_MAXITERS": PNG_STRETCH_MAXITERS,
        "PNG_STRETCH_MIN_SAMPLES": PNG_STRETCH_MIN_SAMPLES,
        "PNG_ZSCALE_CONTRAST": PNG_ZSCALE_CONTRAST,
        "PNG_ZSCALE_SAMPLE": PNG_ZSCALE_SAMPLE,
        "PNG_ZSCALE_LINE": PNG_ZSCALE_LINE,
        "PNG_STRETCH_PERCENTILE": PNG_STRETCH_PERCENTILE,
        "MOTION_ARROW_MIN_PX": MOTION_ARROW_MIN_PX,
        "DATE_OBS": str(DATE_OBS),
        "TIME_REFERENCE": str(TIME_REFERENCE),
    }


SKIPPED_COLUMNS = ["Name", "image", "night", "images", "P_pos", "P_mag", "P_det", "SMAA_3sigma [arcsec]",
                   "width [px]", "height [px]", "reason"]


INDEX_FILES = {"cutouts": "cutouts_index.csv", "mosaics": "mosaics_index.csv",
               "skipped": "cutouts_skipped.csv"}
RUN_INFO_FILE = "run_info.json"


def make_run_id(started):
    """Run identifier: the UTC start time to the microsecond."""
    return started.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_run_info(path):
    """run_info.json as {run_id: run node}. A file from before run ids (a single
    run node, with created_utc at the top level) becomes one node keyed by its
    start time. Returns {} when there is no file."""
    if not path.exists():
        return {}
    content = json.loads(path.read_text())
    if not isinstance(content, dict):
        raise ValueError(f"{path}: expected a JSON object, found {type(content).__name__}")
    if "created_utc" in content:                       # single-run file, before run ids
        return {make_run_id(datetime.fromisoformat(content["created_utc"])): content}
    for run_id, node in content.items():
        if not isinstance(node, dict) or "created_utc" not in node:
            raise ValueError(f"{path}: node {run_id!r} is not a j-pod-cutouts run")
    return content


def read_index(path, legacy_run_id):
    """An index CSV of earlier runs, every value as text (written back unchanged).
    Rows from before run ids get legacy_run_id. Empty DataFrame when absent."""
    if not path.exists():
        return pd.DataFrame()
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:                   # an earlier run with no rows
        return pd.DataFrame()
    if "run_id" not in table.columns:
        if legacy_run_id is None:
            raise ValueError(f"{path} has rows without run_id, and run_info.json has no run "
                             "to attribute them to")
        table.insert(0, "run_id", legacy_run_id)
    return table


def _write_atomic(path, write):
    """Write through a temporary file in the same folder, then rename it over
    `path`, so that an interrupted run never leaves a half-written file."""
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


def already_done(earlier, pairs, mosaic_nights):
    """Pairs (Name, image) and mosaics (Name, night) of this run that earlier
    runs in the same folder already made or skipped."""
    done_pairs, done_nights = set(), set()
    for key in ("cutouts", "skipped"):
        table = earlier[key]
        if len(table) and "image" in table.columns:
            done_pairs |= {(n, i) for n, i in zip(table["Name"], table["image"]) if i}
    for key in ("mosaics", "skipped"):
        table = earlier[key]
        if len(table) and "images" in table.columns:
            done_nights |= {(n, night) for n, night, images
                            in zip(table["Name"], table["night"], table["images"]) if images}
    clash_pairs = sorted({(p.name, p.image.name) for p in pairs} & done_pairs)
    clash_nights = sorted(set(mosaic_nights) & done_nights)
    return clash_pairs, clash_nights


def run(tables_dir, images_dir, out_dir, pmin, names, draw_ellipse, draw_nominal, types=TYPES,
        cache_size=4, stretch=PNG_STRETCH_DEFAULT):
    if stretch not in PNG_STRETCHES:
        raise ValueError(f"stretch must be one of {PNG_STRETCHES}, not {stretch!r}")
    types = set(types)
    if not types or types - set(TYPES):
        raise ValueError(f"types must be a non-empty subset of {TYPES}, not {sorted(types)}")
    selected = read_result_tables(tables_dir, pmin, names)
    if not selected:
        raise ValueError(f"no row of {tables_dir} has P_det >= {pmin}"
                         + (f" among {names}" if names else ""))
    files = image_files_by_prefix(images_dir)
    absent = sorted(set(selected) - set(files))
    if absent:
        raise FileNotFoundError(f"{len(absent)} images of the result tables are not in "
                                f"{images_dir}: {', '.join(absent[:20])}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    run_id = make_run_id(started)

    # Earlier runs in this folder: their rows are kept, and what they made is not redone.
    earlier_runs = read_run_info(out_dir / RUN_INFO_FILE)
    if run_id in earlier_runs:
        raise ValueError(f"run_id {run_id} is already in {out_dir / RUN_INFO_FILE}")
    legacy_run_id = next(iter(earlier_runs)) if len(earlier_runs) == 1 else None
    earlier = {key: read_index(out_dir / name, legacy_run_id) for key, name in INDEX_FILES.items()}

    print(f"Reading the headers of {len(selected)} images...")
    pairs = read_pairs(selected, files)
    groups = {}
    for pair in pairs:
        groups.setdefault((pair.name, pair.image.night), []).append(pair)
    groups = {key: group for key, group in groups.items() if len(group) > 1}
    clash_pairs, clash_nights = already_done(earlier, pairs, groups)
    if clash_pairs or clash_nights:
        listed = [f"{n} in {i}" for n, i in clash_pairs] + [f"{n}, night {d} (mosaic)"
                                                          for n, d in clash_nights]
        raise ValueError(f"{len(listed)} cutouts or mosaics of this run are already in {out_dir} "
                         f"(from an earlier run): {'; '.join(listed[:20])}. Choose another --out, "
                         "or narrow --names/--pmin to what is not there yet.")
    cache = _ImageData(cache_size)

    # 1. One native-pixel cutout per pair, image by image (each image read once).
    index_rows, skipped_rows = [], []
    by_image = {}
    for pair in pairs:
        by_image.setdefault(pair.image.path, []).append(pair)
    for k, (path, image_pairs) in enumerate(sorted(by_image.items()), start=1):
        print(f"[{k}/{len(by_image)}] {path.name}: {len(image_pairs)} objects")
        data = cache.get(image_pairs[0].image)
        for pair in image_pairs:
            made, skipped = single_cutout(pair, data, out_dir, draw_ellipse, draw_nominal, types, stretch)
            if made:
                index_rows.append(made)
            else:
                skipped_rows.append(skipped)

    # 2. Mosaics: one object, one night, several images.
    mosaic_rows = []
    for (name, night), group in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        print(f"Mosaic candidates: {name}, night {night}, {len(group)} images")
        made, skipped = night_mosaics(group, cache, out_dir, draw_ellipse, draw_nominal, types, stretch)
        print(f"  -> {len(made)} mosaics" + ("" if made else
              " (the images are repeated exposures of one field: each keeps its own cutout)"))
        mosaic_rows += made
        skipped_rows += skipped

    index = pd.DataFrame(index_rows)
    if len(index):
        index = index.sort_values(["Name", "start_utc"])
    mosaics = pd.DataFrame(mosaic_rows)
    if len(mosaics):
        mosaics = mosaics.sort_values(["Name", "night", "mosaic"])
    skipped = pd.DataFrame(skipped_rows, columns=SKIPPED_COLUMNS)
    # Append this run's rows, tagged with its run_id, after those of earlier runs.
    for key, table in (("cutouts", index), ("mosaics", mosaics), ("skipped", skipped)):
        table.insert(0, "run_id", run_id)
        combined = pd.concat([earlier[key], table], ignore_index=True) if len(earlier[key]) else table
        _write_atomic(out_dir / INDEX_FILES[key], lambda path: combined.to_csv(path, index=False))
    run_info = {
        "run_id": run_id,
        "created_utc": started.isoformat(),
        "command": " ".join(sys.argv),
        "tables": str(Path(tables_dir).resolve()),
        "images": str(Path(images_dir).resolve()),
        "pmin": pmin,
        "names": names,
        "draw_ellipse": draw_ellipse,
        "draw_nominal": draw_nominal,
        "types": sorted(types),
        "stretch": stretch,
        "n_images": len(selected),
        "n_cutouts": len(index_rows),
        "n_mosaics": len(mosaic_rows),
        "n_skipped": len(skipped_rows),
        "settings": settings(),
        "versions": {
            "j-pod": __version__, "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "astropy": astropy.__version__,
            "matplotlib": matplotlib.__version__, "pandas": pd.__version__, "pillow": PIL.__version__,
        },
    }
    all_runs = {**earlier_runs, run_id: run_info}
    _write_atomic(out_dir / RUN_INFO_FILE, lambda path: path.write_text(json.dumps(all_runs, indent=2)))
    print(f"\nRun {run_id}: {len(index_rows)} cutouts and {len(mosaic_rows)} mosaics in {out_dir}; "
          f"{len(skipped_rows)} skipped (cutouts_skipped.csv). Runs in this folder: {len(all_runs)}.")
    return index, mosaics, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--tables", type=Path, required=True, help="Folder of <image>_results.csv (j-pod output)")
    parser.add_argument("-d", "--dir", type=Path, required=True, help="Folder of the FITS images of that run")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the cutouts. It may hold earlier runs: their index rows\n"
                        + "and run_info.json nodes are kept, and this run's are added")
    parser.add_argument("--pmin", type=float, default=0.0,
                        help="Cut only pairs with P_det >= PMIN (default 0: every pair)")
    parser.add_argument("--names", nargs="+", default=None,
                        help="Cut only these objects (designations as in the result tables)")
    parser.add_argument("--draw-ellipse", action="store_true",
                        help="Draw the 3-sigma ellipses at the start and end of the exposure\n"
                        + "on the annotated PNGs (on mosaics, each image's at its own epoch)")
    parser.add_argument("--draw-nominal", action="store_true",
                        help="Mark the ephemeris (nominal) positions at the start and end of the\n"
                        + "exposure, and the motion, on the annotated PNGs")
    parser.add_argument("--type", nargs="+", choices=TYPES, default=list(TYPES),
                        help="File type to write for each cutout and mosaic: any of png (1:1 PNG),\n"
                        + "annotated (annotated PNG), plot (PNG on RA/Dec axes, no overlays),\n"
                        + "fits (FITS cutout). Default: all four")
    parser.add_argument("--stretch", choices=PNG_STRETCHES, default=PNG_STRETCH_DEFAULT,
                        help="Black/white levels of the PNGs (linear): zscale (as DS9 'scale zscale'),\n"
                        + f"percentile ({PNG_STRETCH_PERCENTILE:g}%% of the pixels, as DS9 'scale "
                        + f"{PNG_STRETCH_PERCENTILE:g}'), rubin (+-5 sigma\n"
                        + f"clip, arXiv:2609.30361 Sect. 2.4). Default: {PNG_STRETCH_DEFAULT}")
    args = parser.parse_args(argv)
    if not 0.0 <= args.pmin <= 1.0:
        parser.error("--pmin must be in [0, 1]")
    run(args.tables, args.dir, args.out, args.pmin, args.names, args.draw_ellipse, args.draw_nominal,
        args.type, stretch=args.stretch)


if __name__ == "__main__":
    main()
