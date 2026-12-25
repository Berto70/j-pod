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
    "Name", "class", "sub-class",
    "RA", "DEC", "RA_end", "DEC_end", "V", "V_trailing", "H", "G",
    "r_helio", "delta", "phase_angle",
    "RA_cosdec_rate", "DEC_rate", "sky_speed",
    "trail_length", "trail_length [px]", "trail_length / FWHM",
    "trailing_loss",
    # Image conditions, the same on every row of an image (for analysis in
    # j-pod-summary's all_pairs.csv): the FWHM used for the trailing loss, the
    # header exposure time, the duration used for the trail length, and the
    # limiting magnitude before and after the completeness calibration (m50,
    # what P_mag uses). See main.add_image_conditions.
    "FWHM", "FWHM [px]", "exptime", "trail_duration",
    "m_lim", "m50", "m_lim_source",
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
IAS15_EPSILON = 1e-10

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
# V - m colour per filter (keys: header FILTER values) and taxonomic complex,
# used to compare the predicted V with a header MAGLIM, which is a depth in the
# image's own filter: m = V - V_MINUS_FILTER[filter][complex]. The spectral type
# of a predicted object is unknown, so P_mag is the average over the complexes,
# weighted by TAXON_FRACTIONS (exact expectation, no random draw):
#   P_mag = sum_k f_k * P_mag(m = V - c_k).
# Each filter must list every complex of TAXON_FRACTIONS. An image with MAGLIM
# in a filter not listed here stops with an error (or, with --header-only, is
# skipped and listed); add the other T80Cam filters when they are used. Not
# applied when the limit is a V-band value (--vlim or the V50 calibration).
# rSDSS: from Morate's J-PLUS/J-VAR catalogue, g - r of the same night turned
# into V - r with Lupton (2005), V - r = 0.4216 (g - r) - 0.0038, split by the
# catalogue's albedo: pV < 0.1 (C-like) 0.19, pV > 0.15 (S-like) 0.265,
# 0.10-0.15 0.21 (used for "other"); about 4,000 main-belt rows, 14 Dec 2026.
# gSDSS, iSDSS: same catalogue, albedo split and Lupton (2005) V, from g, r and i
# of the same night (25 Dec 2026):
#   V - g = -0.5784 (g - r) - 0.0038,   V - i = (V - r) + (r - i).
# Values are medians of the J-VAR rows with g, r and i errors <= 0.05 mag (214 C,
# 288 S, 51 other). Statistical errors: V - g 0.003-0.004 (other 0.011), V - i
# 0.009 C, 0.004 S, 0.023 other; the J-PLUS rows agree within 0.005 for C and S.
# V - g < 0: an asteroid is fainter in g than in V. Synthetic LSST colours of
# Veres & Chesley (2017, arXiv:1706.09398, Table 4): V - g -0.302 C, -0.395 S;
# V - i 0.291 C, 0.455 S. Main-belt colours, no phase reddening.
V_MINUS_FILTER = {
    "gSDSS": {"S": -0.37, "C": -0.27, "other": -0.30},
    "rSDSS": {"S": 0.265, "C": 0.19, "other": 0.21},
    "iSDSS": {"S": 0.445, "C": 0.30, "other": 0.34},
    # V-band images go through the same native-filter limit as the other filters;
    # V - V = 0 for every complex. MAGLIM_CALIBRATION["2FWHM"] (m50 offset and
    # width) was calibrated on rSDSS (J-VAR) and is NOT validated for V.
    "V": {"S": 0.0, "C": 0.0, "other": 0.0},
}
# Fractions of the taxonomic complexes among KNOWN NEOs (observed, not debiased:
# j-pod predicts catalogued objects). MITHNEOS, Marsset et al. (2022, PSJ 3,
# 157; arXiv:2202.13796): S + Q 66 %, carbonaceous B + C + P + D 23 %, the rest
# (X, V, A, ...) 11 %. Must sum to 1.
TAXON_FRACTIONS = {"S": 0.66, "C": 0.23, "other": 0.11}
# TODO (Gabriele, 14 Dec 2026): catalogue H is too bright on average. Morate's
# detections are fainter than predicted by +0.02 mag (H ~ 14) to +0.11 mag
# (H ~ 15-16) once the measured V - r is used, and by ~ +0.1 mag for NEAs.
# Not corrected for now; if it is, add it to the predicted magnitude.

# Detection efficiency relative to a header MAGLIM, by MAGLIM's aperture (the
# MAGLIMAP card): P_mag = Phi((MAGLIM + m50_offset_mag - m) / s), with
# s = sqrt((LOGISTIC_TO_PROBIT * width_mag)^2 + sigma_V^2). This is the logistic
# fading function eps(m) = 1 / (1 + exp((m - m50) / width_mag)) (Veres & Chesley
# 2017; Sorcha) averaged over the Gaussian error sigma_V of the predicted
# magnitude, with the probit approximation (logistic of scale w ~ normal CDF of
# sigma 1.702 w).
# "2FWHM" (MAGLIM = the frame's dept2fwhm, the 5-sigma sky-noise depth in a
# 2xFWHM aperture), calibrated for SINGLE rSDSS frames (Dec 2026):
# - CEFCA's injection completeness exists only for coadds. On 2,563 J-PLUS DR4
#   rSDSS coadds (jplus.TileImage) M50S - DEPTH2FWHM5S = -0.16 +- 0.08 mag, flat
#   in seeing over FWHM 0.86-2.7"; width 1/KS = 0.184 (0.17-0.20), also flat.
# - The coadd depths are too optimistic: combining each tile's frames (J-PLUS
#   frame calibration CSV, optimal weights) predicts a 3" coadd depth 0.337 mag
#   shallower than DEPTH3ARC5S, with a scatter of 0.007 mag, at every seeing and
#   number of frames: a noise underestimate by a factor 1.36 in the resampled
#   coadds (correlated noise; inference). Single frames are not resampled.
# - So for frames m50 = dept2fwhm - 0.16 + 0.34 = dept2fwhm + 0.18. A second
#   route (M50S against the frames' combined depth, corrected for the coadd's
#   broader PSF) gives +0.22 +- 0.02; the systematic range is +0.18 to +0.23.
#   +0.18 equals the point-source (matched-filter) 5-sigma depth of a Gaussian
#   PSF, dept2fwhm + 0.18.
# - The width does not change with a constant noise factor: 0.18 mag.
# - gSDSS and iSDSS: the same query on the 2,563 coadds of each filter (25 Dec
#   2026) gives M50S - DEPTH2FWHM5S = -0.13 (g) and -0.22 (i), robust sigma 0.07,
#   within 0.02 mag of the median in every seeing bin up to 2.4"; 1/KS = 0.189
#   and 0.181, so the width stays 0.18. The coadd-minus-frames step above, repeated
#   for 40 random tiles per filter with frame depths rebuilt from the CEFCA archive
#   (25 Dec 2026), gives +0.359 (g), +0.339 (r) and +0.337 (i), robust sigma 0.007:
#   offsets +0.23 (g) and +0.12 (i). At equal seeing, M50S - DEPTH3ARC5S in i is
#   only ~0.03 mag below r (not 0.06), so the i offset is uncertain by ~0.03 mag.
# m50_offset_mag is the rSDSS value, used for every filter that is not in
# m50_offset_by_filter_mag (V included, where it is not validated).
# Still to be confirmed with injections in J-VAR frames. A MAGLIM whose aperture
# is not listed here stops the image with an error (with --header-only it is
# skipped and listed). Not used for V-band limits (--vlim or the V50 calibration).
MAGLIM_CALIBRATION = {
    "2FWHM": {"m50_offset_mag": 0.18, "width_mag": 0.18,
              "m50_offset_by_filter_mag": {"gSDSS": 0.23, "iSDSS": 0.12}},
}
# Images without MAGLIM, in a filter of V_MINUS_FILTER, in full runs (not
# --header-only): photometric_calibration.calculate_native_limiting_magnitude
# computes the same depth as dept2fwhm from the image's pixel noise, its zero
# point and the HEADER FWHM (5 sigma in a 2xFWHM-diameter aperture), and P_mag
# applies MAGLIM_CALIBRATION["2FWHM"] to it as to a header MAGLIM. Checked on
# 60 J-VAR rSDSS frames that have MAGLIM (FWHM 0.81-4.04", 16 Dec 2026,
# validation/check_native_limit.py): computed - MAGLIM = -0.038 mag, robust
# sigma 0.008, slope -0.003 mag/arcsec. A 3" aperture (commit 65c38bf) drifts
# instead by +0.58 mag/arcsec, like MAG3ARC. The -0.038 (j-pod's MAD pixel
# noise is ~3.5 % above CEFCA's sky noise) is not corrected: small next to the
# width 0.18 and measured on J-VAR frames only.
# NATIVE_LIMIT_SNR is the SNR of the depth that MAGLIM_CALIBRATION["2FWHM"] was
# calibrated on (dept2fwhm is 5 sigma); --snr does not change it.
NATIVE_LIMIT_SNR = 5.0
LOGISTIC_TO_PROBIT = 1.702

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
# in Delta. Calibrated (Dec 2026) on Morate's J-VAR and J-PLUS rSDSS detections
# predicted >= 1.5 mag brighter than the frame's dept2fwhm (residual
# r_obs - (MAG_V - V_r), phase angles from JPL Horizons; pmag-near-limit/
# sigma_m_calibration/calibrate_sigma_m.py and fit_sigma_terms.py):
# - main belt (~11,700 detections): robust sigma 0.15-0.19 below 30 deg; tails
#   heavier than Gaussian, Gaussian-equivalent over 5-95 % 0.20-0.23. Within one
#   object at similar phase 0.10, which confirms the lightcurve term. No need for
#   a G term below 30 deg (sigma_G = 0.02 [0, 0.05]). No dependence on H.
# - NEAs (42 detections of 33 objects, phase 2-76 deg): best SIGMA_H_MAG = 0.17
#   [0.13, 0.22] with SIGMA_G = 0.05 (chi2/N = 1.06; 0.24/0.10 gives 0.64). These
#   are bright, well-observed NEAs (H 14-22); faint new NEAs may have worse H.
#   For comparison, Pravec et al. (2012, Icarus 221, 365) found catalogue-H
#   scatters of 0.20-0.24 (MPCORB, 2011) at H = 12-20, mostly main-belt.
# - SIGMA_H_MAG = 0.17: H error plus the remaining between-object scatter.
#   NEOCC .ke1 files give H without an error.
# - SIGMA_G = 0.05: kept non-zero for NEAs seen far from the phase angles at
#   which their H was fitted (Pravec's type priors: G = 0.24 +- 0.11 S, 0.12 +- 0.08 C).
# - LIGHTCURVE_AMPLITUDE_MAG = 0.25, measured 0.26 [0.21, 0.28].
# - LIGHTCURVE_PHASE_SLOPE_PER_DEG: 0.03 per deg for S types (Zappala et al. 1990).
# - SIGMA_V_MINUS_FILTER: spread of the V - m colour WITHIN one taxonomic
#   complex (the spread between complexes is in the V_MINUS_FILTER mixture).
#   rSDSS: 0.023 (C-like) and 0.027 (S-like) in Morate's g - r, which also holds
#   measurement noise, so an upper limit. gSDSS: the same g - r spread through
#   V - g (0.025 * 0.5784 / 0.4216). iSDSS: 0.045 (C-like) and 0.041 (S-like),
#   J-VAR rows as in V_MINUS_FILTER, measurement errors subtracted. Only used
#   when P_mag compares with a native-filter limit.
SIGMA_H_MAG = 0.17
SIGMA_G = 0.05
LIGHTCURVE_AMPLITUDE_MAG = 0.25
LIGHTCURVE_PHASE_SLOPE_PER_DEG = 0.03
SIGMA_V_MINUS_FILTER = {
    "gSDSS": 0.035,
    "rSDSS": 0.025,
    "iSDSS": 0.045,
    "V": 0.0,   # no colour conversion in V
}

# Trailing loss dm = 1.25 log10(1 + a x^2 / (1 + b x)), x = trail length / FWHM
# (Jones et al. 2018): (0.42, 0.0) is the detection loss of a PSF-like
# detection filter; (0.67, 1.16) would be the SNR loss.
TRAILING_LOSS_A = 0.42
TRAILING_LOSS_B = 0.0

# The new detection model is P_det = P_pos^(1/w) * P_mag^(1/(1-w)). 
# The weight was calibrated on high P_det objects, for which the actual P_det was too high.
# The optimal value is around 0.7
WEIGHT = 0.7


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
    "MAGLIM", "MAGLIMAP", "MAG3ARC", "ZP", "TELESCOP", "INSTRUME",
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
# Choice of PNG stretch (j-pod-cutouts --stretch; the default is PNG_STRETCH_DEFAULT).
# Each maps [black, white] linearly onto 8-bit grey; they differ in the levels:
#   "rubin":      the arXiv:2609.30361 Sect. 2.4 recipe above. The levels span the
#                 retained values, about +-5 sigma, so the sky is mid-grey and faint
#                 sources have little contrast.
#   "zscale":     DS9's zscale on the FITS cutout (see PNG_ZSCALE_*): a narrow
#                 range around the sky, the levels DS9 shows with "scale zscale".
#   "percentile": the central PNG_STRETCH_PERCENTILE % of the finite pixels, as DS9's
#                 "scale 99.5" (minmax with clipping).
PNG_STRETCHES = ("rubin", "zscale", "percentile")
PNG_STRETCH_DEFAULT = "zscale"
# zscale as DS9 computes it (cutouts.zscale_levels, a port of SAOImageDS9
# tksao/frame/fitsdata.C zscale/zSampleImage/zFitLine): about PNG_ZSCALE_SAMPLE
# pixels on an even grid of FITS rows, PNG_ZSCALE_LINE per row, NaN skipped. These
# are DS9's defaults (ds9/library/scale.tcl: contrast .25, sample 600, line 120),
# so the PNG levels equal the "scale zscale" limits DS9 shows for the FITS cutout
# (to 1e-4 on the test images of validation/check_cutouts.py, DS9 8.5).
PNG_ZSCALE_CONTRAST = 0.25
PNG_ZSCALE_SAMPLE = 600
PNG_ZSCALE_LINE = 120
PNG_STRETCH_PERCENTILE = 99.5
# Annotated PNG: the predicted motion during the exposure (start -> end ephemeris
# position) is drawn as an arrow only when it is at least MOTION_ARROW_MIN_PX
# cutout/mosaic pixels long (10 px = 5.6" on T80Cam); shorter motions would give
# an arrow that is mostly its head. The legend gives the motion in arcsec either way.
MOTION_ARROW_MIN_PX = 10.0
