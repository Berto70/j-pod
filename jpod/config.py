"""Settings that rarely change between runs.

Everything that affects the propagated ephemerides is recorded in the
metadata of the ephemeris dataset (see propagator/assist_propagation.py), so a
dataset always states the settings that produced it.
"""

from pathlib import Path
import astropy.units as u

# The coarse cut of the propagation stage keeps an object for an image when its
# start or end position is within (image radius + MARGIN + 3-sigma semi-major axis)
# of the image center. MARGIN must exceed the light-time displacement that the cut
# ignores (|v_perp|/c < 1 arcmin) and the motion during an exposure. The exact
# overlap test (image_geometry.filter_in_image) is applied later, per image.
MARGIN = 5 * u.arcmin

# Columns of the results table, in this order
OUTPUT_COLUMNS = [
    "Name", "class", "sub-class", "source",
    "RA", "DEC", "RA_end", "DEC_end", "V", "V_trailing", "H", "G",
    "r_helio", "delta", "phase_angle",
    "RA_cosdec_rate", "DEC_rate", "sky_speed",
    "trail_length", "trail_length [px]", "trail_length / FWHM",
    "trailing_loss",
    "SMAA_3sigma", "SMIA_3sigma", "LOV_PA", "ellipse_angle",
    "sigma_V", "P_pos", "P_mag", "P_det", "detectable",
]

# Figures
ZOOM_HALF_SIZE = 60
# Designations shown in the zoom plot (--savefig), as written in the catalog
# (packed, no spaces: "2020UL3"; numbered objects by number: "1916").
ZOOM_OBJECTS = ["2002LE46", "2001QY177", "2020UL3"]

# Observation time. Shared by the image index of the propagation stage and by
# the per-image pipeline, so that both stages use the same epochs.
DATE_OBS = None         # None: read it from the header, or force it (UTC string)
TIME_REFERENCE = None   # what DATE-OBS (or similar keywords) means: "start", "mid" or "end"

# Observatory code used when a header has neither a valid MPC code nor a site
# (longitude/latitude or name) found in the MPC list. T80Cam headers give the
# OAJ coordinates, which resolve to Z32 by themselves. Shared by j-pod,
# j-pod-index and j-pod-propagate (-obs overrides it).
OBSERVATORY_FALLBACK = "Z32"

# MPC list used to infer an observatory code when no valid code is in the header.
PROJECT_DIR = Path(__file__).resolve().parent
OBSCODES_JSON = PROJECT_DIR / "fits_header" / "obscodes_extended.json"
V50_CATALOG_DIR = PROJECT_DIR.parent / "astap"

# ---------------------------------------------------------------------------
# Propagation (ASSIST)
# ---------------------------------------------------------------------------
# JPL ephemeris files (see README). Both are downloaded manually into
# jpod/propagator/ (ignored by git), or passed to j-pod-propagate with
# --planets / --asteroids. DE440: de440.bsp (NAIF) or linux_p1550p2650.440.
# If de440.bsp is not there but the optional `naif-de440` package is
# installed, its copy is used.
def _default_planet_ephemeris() -> Path:
    local = PROJECT_DIR / "propagator" / "de440.bsp"
    if local.is_file():
        return local
    try:
        import naif_de440
    except ImportError:
        return local  # make_ephem() reports the missing file with instructions
    return Path(naif_de440.__file__).with_name("de440.bsp")


PLANET_EPHEMERIS = _default_planet_ephemeris()
ASTEROID_EPHEMERIS = PROJECT_DIR / "propagator" / "sb441-n16.bsp"

# ASSIST force model (names of assist.extras.ASSIST_FORCES). This is the ASSIST
# default set: Sun, planets and Moon (DE440), 16 asteroids (SB441-N16),
# non-gravitational terms, Earth J2/J3/J4, solar J2, and GR (EIH).
ASSIST_FORCES = (
    "SUN", "PLANETS", "ASTEROIDS", "NON_GRAVITATIONAL",
    "EARTH_HARMONICS", "SUN_HARMONICS", "GR_EIH",
)
# Number of bodies with GR (EIH) terms; 1 = Sun only (ASSIST default). The
# ASSIST Apophis reference test uses 11 (Sun, planets, Moon, Pluto).
ASSIST_GR_EIH_SOURCES = 11

# IAS15 timestep control. assist.Extras() resets REBOUND to the original IAS15
# criterion (adaptive_mode 1), which during Earth encounters at 1e5-3e5 km
# collapses to ~0.1 s steps (~1e6 steps per day: the slow and timed-out objects
# of the first full run, e.g. 2020 CD3, 2023 BU, 2018 SD2). Mode 2 (Pham, Rein &
# Spiegel 2024; REBOUND's default since v4) completes those objects in ~2 s.
# Against a reference with a 1000x tighter tolerance, mode 2 is accurate to
# 0.12 km (Ganymed, 9.6 yr) and 0.006 km (synthetic 90,000 km encounter).
IAS15_ADAPTIVE_MODE = 2

# Non-gravitational transverse acceleration A2 * g(r), with
# g(r) = alpha (r/r0)^-nm (1 + (r/r0)^nn)^-nk. These values give g = (1 au / r)^2,
# the OrbFit Yarkovsky model with yark_exp = 2 (yark_pert.f90).
NONGRAV_G_PARAMS = {"alpha": 1.0, "nk": 0.0, "nm": 2.0, "nn": 5.093, "r0": 1.0}

# Linear (state-transition-matrix) covariance propagation; the ellipse is
# projected at the exposure start. The dataset and result columns are named
# SMAA_3sigma/SMIA_3sigma, so this is the scale of those columns, not a free
# setting: propagation, the overlap test and P_pos all read it from here.
ELLIPSE_NSIGMA = 3.0

# Object-image pairs whose 3-sigma semi-major axis exceeds this [deg] are left
# out of the dataset and listed in <out>.unconstrained.csv: there the linear
# ellipse no longer describes where the object is (lost objects). None keeps all.
# 30 deg leaves the expected detections unchanged to 0.2% against 10 deg (runs of
# 2026-12-05); smaller ellipses are kept.
MAX_SMAA_3SIGMA_DEG = 30.0

# Wall-clock limit per object for j-pod-propagate [s] (a normal object takes
# about 1 s): an object still integrating after it (e.g. through an Earth
# impact) is stopped and listed in <out>.failed.csv. Objects slower than
# SLOW_OBJECT_S are named in the log.
OBJECT_TIMEOUT_S = 600.0
SLOW_OBJECT_S = 60.0


# ---------------------------------------------------------------------------
# Detection probability
# ---------------------------------------------------------------------------
# V - m colour per filter (keys: header FILTER values), used to compare the
# predicted V with a header MAGLIM, which is a depth in the image's own filter:
# m = V - V_MINUS_FILTER[filter]. One mean NEA colour per filter for all
# objects. rSDSS: 0.23 (Hoffmann et al. 2024). An image with MAGLIM in a filter
# not listed here stops with an error (or, with --header-only, is skipped and
# listed); add the other T80Cam filters when they are used. Not applied when
# the limit is a V-band value (--vlim or the V50 calibration).
V_MINUS_FILTER = {
    "rSDSS": 0.23,
}

# Uncertainty of the predicted magnitude, per object-image pair (used by P_mag
# with --sigmav model; a number given to --sigmav is used for every pair instead):
#   sigma_V^2 = SIGMA_H_MAG^2 + sigma_G^2 + sigma_lc^2 (+ SIGMA_V_MINUS_FILTER^2 with MAGLIM)
# sigma_G  = |V(G + SIGMA_G) - V(G - SIGMA_G)| / 2 at the pair's phase angle, with
#            the same H,G function as the ephemerides (propagator/magnitude.py):
#            the error of the phase function, which grows with phase angle.
# sigma_lc = A(alpha) / (2 sqrt 2): standard deviation of a sinusoidal lightcurve
#            of peak-to-peak amplitude A seen at a random rotational phase, with
#            A(alpha) = LIGHTCURVE_AMPLITUDE_MAG * (1 + LIGHTCURVE_PHASE_SLOPE_PER_DEG * alpha)
#            (amplitude-phase relation, Zappala et al. 1990).
# The terms are independent and added in quadrature. The orbit's distance
# uncertainty is left out: 5 log10(Delta) changes by < 0.02 mag for a 1 % error
# in Delta. Starting values from the literature, to be calibrated on observed
# minus predicted magnitudes (e.g. Morate's J-VAR detections):
# - SIGMA_H_MAG: scatter of catalogue H, 0.24-0.33 mag at H = 12-20 (Pravec et
#   al. 2012, Icarus 221, 365); NEOCC .ke1 files give H without an error.
# - SIGMA_G: spread of G among asteroid types (~0.1); most NEAs use G = 0.15.
# - LIGHTCURVE_AMPLITUDE_MAG: typical zero-phase amplitude of small NEAs, 0.2-0.3 mag.
# - LIGHTCURVE_PHASE_SLOPE_PER_DEG: 0.03 per deg for S types (Zappala et al. 1990).
# - SIGMA_V_MINUS_FILTER: spread of the V - m colour; S and C types differ by
#   ~0.08 mag in V - r. Only used when P_mag compares with a header MAGLIM.
SIGMA_H_MAG = 0.3
SIGMA_G = 0.1
LIGHTCURVE_AMPLITUDE_MAG = 0.25
LIGHTCURVE_PHASE_SLOPE_PER_DEG = 0.03
SIGMA_V_MINUS_FILTER = {
    "rSDSS": 0.05,
}

# Trailing loss dm = 1.25 log10(1 + a x^2 / (1 + b x)), x = trail length / FWHM
# (Jones et al. 2018): (0.42, 0.0) is the detection loss of a PSF-like
# detection filter; (0.67, 1.16) would be the SNR loss.
TRAILING_LOSS_A = 0.42
TRAILING_LOSS_B = 0.0


def resolve_v50_catalog_dir(workdir: Path) -> Path:
    """Find the local catalog beside the checkout or in the selected workdir."""
    if V50_CATALOG_DIR.is_dir():
        return V50_CATALOG_DIR

    workdir_catalog = workdir / "astap"
    if workdir_catalog.is_dir():
        return workdir_catalog

    return V50_CATALOG_DIR


# ---------------------------------------------------------------------------
# Cutouts for visual inspection (j-pod-cutouts)
# ---------------------------------------------------------------------------
# The cutout follows the Rubin EDP2 cutouts (Chow et al. 2026, arXiv:2612.15651;
# arXiv:2609.30361, Sect. 2.4): 600 x 600 pixels around the predicted position.
# Here the box must also hold the region where the object can be during the
# exposure: the 3-sigma ellipse (SMAA_3sigma, SMIA_3sigma, LOV_PA, given at the
# exposure start) swept from the start to the end position. Its pixel bounding
# box, plus CUTOUT_PADDING_ARCSEC on each side, is the cutout, but never less than
# CUTOUT_MIN_SIDE_PX on a side (T80Cam, 0.55"/px: 600 px = 330").
CUTOUT_MIN_SIDE_PX = 600
CUTOUT_PADDING_ARCSEC = 10.0
# Pixels beyond the image edge are NaN (transparent in the PNG). The box is clipped
# to the image extended by half the minimum side, so a position near the edge stays
# at the centre of a minimum-size cutout, and a huge ellipse does not make a huge,
# mostly empty array.
CUTOUT_MAX_OUTSIDE_PX = CUTOUT_MIN_SIDE_PX // 2
# A box centred off the image therefore loses the part beyond that margin.
# A pair whose clipped box is wider or taller than this gets no cutout and is listed
# in cutouts_skipped.csv (very poorly constrained orbits). Also applies to mosaics.
CUTOUT_MAX_SIDE_PX = 3000
# Mosaics. The images of one night whose overlap with an object's ellipse region
# made j-pod list the pair are combined, as Rubin mosaics the detectors of one
# visit: each image is resampled (bilinear, as arXiv:2609.30361 Sect. 2.4) onto a
# common north-up, east-left TAN grid at the images' pixel scale. Where images
# overlap, the earliest exposure is shown (no averaging of different epochs). Two
# images whose whole footprints share more than MOSAIC_MAX_SHARED_FRACTION of
# either one are the same field (a repeated exposure, not a neighbouring field):
# they never go into the same mosaic. Every image keeps its own 1:1 cutout as well.
# The night is the local-mean-time date at the observatory, changing at local noon.
MOSAIC_MAX_SHARED_FRACTION = 0.5
# Background removed from each image before stitching, so that images with
# different sky (twilight, exposure time) join without a step: "sky" subtracts the
# sigma-clipped median of the image's pixels on the mosaic grid (of the whole
# image when fewer than MOSAIC_SKY_MIN_PIXELS fall there); "none" keeps raw values.
# Fluxes are not put on a common scale. Single-image cutouts are never changed.
MOSAIC_BACKGROUND = "sky"
MOSAIC_SKY_SIGMA = 3.0
MOSAIC_SKY_MAXITERS = 5
MOSAIC_SKY_MIN_PIXELS = 10000
# Header cards of the source image copied into each FITS cutout (when present).
CUTOUT_HEADER_CARDS = (
    "FILTER", "EXPTIME", "TEXPTIME", "DATE-OBS", "BUNIT", "GAIN", "SATURATE",
    "MAGLIM", "ZP", "TELESCOP", "INSTRUME",
)

# PNG display stretch, after arXiv:2609.30361 Sect. 2.4: sample the central part of
# the image, iteratively reject values beyond +-PNG_STRETCH_SIGMA (up to
# PNG_STRETCH_MAXITERS iterations), and map the range of the retained values
# linearly onto 8-bit grey. "Central ~75%" is not defined further in the paper; here
# it is the central box with PNG_STRETCH_CENTRAL_FRACTION of each side. Clipping is
# about the median with the standard deviation (astropy sigma_clip).
PNG_STRETCH_CENTRAL_FRACTION = 0.75
PNG_STRETCH_SIGMA = 5.0
PNG_STRETCH_MAXITERS = 5
# A partial cutout can have (almost) no data in its central part: then all its finite
# pixels are sampled instead, and the index says so (stretch_sample = "all").
PNG_STRETCH_MIN_SAMPLES = 100
# Annotated PNG: the predicted motion during the exposure (start -> end ephemeris
# position) is drawn as an arrow only when it is at least MOTION_ARROW_MIN_PX
# cutout/mosaic pixels long (10 px = 5.6" on T80Cam); shorter motions would give
# an arrow that is mostly its head. The legend gives the motion in arcsec either way.
MOTION_ARROW_MIN_PX = 10.0
