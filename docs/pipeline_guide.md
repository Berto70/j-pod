# J-POD pipeline guide

This guide describes how one FITS image is processed by
[`jpod.main.pipeline()`](../jpod/main.py#L149), in the order in which the
code executes. When a directory is selected, [`main()`](../jpod/main.py#L396)
calls `pipeline()` once per image. Appendix A gives a more detailed account
of the header-interpretation, image-analysis and calibration helpers, and
Section 8 lists the known limitations of the current implementation.

The description corresponds to J-POD version 0.5.0 (commit `5d9c9a3`,
1 December 2026). Line anchors in the links refer to that commit.

## Overview

```text
main()
  -> pipeline(fits_file, args, output_dir)
       1. load_image(...)                      FITS data, WCS, header metadata
          image_orientation(...)               North/East directions, parity
       2. measure_image(info)                  background, FWHM, stellar fluxes
          limiting magnitude:
            header MAGLIM present  -> m_lim = MAGLIM
            otherwise              -> determine_zero_point(...)
                                      calculate_limiting_magnitude(...)  [V band only]
                                      or the --vlim fallback
       3. query_skybot(...) | query_mpc_identification(...)
       4. enrich_with_horizons(...)            positions, rates, H, 3-sigma ellipse
       5. add_ellipse_image_angle(...)
          filter_in_image(...)                 objects overlapping the image
          compute_trail_length(...)
          add_trailing_loss(...)
       6. add_detection_probability(...)       P_pos, P_mag, P_det
       7. plot_field(...), plot_cutouts(...)   only with --savefig
          save_table_csv(...)
```

## 1. Load the image and resolve its metadata

### 1.1 Image selection and `load_image()`

`main()` selects either the file given with `-f/--file` (relative to the
input directory) or every `*.fits` and `*.fz` file in the input directory,
in sorted order.

[`load_image()`](../jpod/image_geometry.py#L59) opens the file once and
selects the science image HDU:

1. the primary HDU, if it has `NAXIS ≥ 2`;
2. otherwise the image extension with `EXTNAME = 'IMAGE'`;
3. otherwise the first image extension with `NAXIS ≥ 2`.

This makes tile-compressed (`.fz`) products, whose image is stored in an
extension, readable without decompression by the user. A `ValueError` is
raised if no image HDU or no data are found.

The header is passed to
[`resolve_header_metadata()`](../jpod/fits_header/metadata.py#L118), which
returns normalized values together with the cards they came from. The
returned `ImageInfo` contains:

- the pixel array and its dimensions;
- the WCS, the sky coordinates of the image centre and four corners, and
  the pixel scale in arcsec/pixel (from the first celestial axis; square
  pixels are assumed);
- the observation timestamp, start and end times, the photometric exposure
  time, the profile-specific total exposure time, the observation interval
  and the duration adopted for trail lengths;
- the MPC observatory code and its source;
- the header FWHM (converted to pixels), limiting magnitude (`MAGLIM`),
  zero points (`ZP`, `MAGZERO`, `PHOTZP`), saturation level, gain and
  filter name; and
- the classification of the pixel units and the evidence for it.

Pixel values are copied but neither rescaled nor calibrated.

### 1.2 Header profiles

[`select_header_profile()`](../jpod/fits_header/metadata.py#L110) chooses
the **OAJ** profile (Observatorio Astrofísico de Javalambre; J-PLUS and
J-VAR T80Cam products) when the header contains `OAJ TEL GEOLON` or
`OAJ PRO FWHMSEXT`; otherwise the **generic** profile is used. A profile maps
survey-specific card names and units to normalized fields; it does not alter
any algorithm.

| Field | Generic profile | OAJ profile (in addition / instead) |
|---|---|---|
| Site longitude, latitude, altitude | `SITELON`/`OBSLON`/`LONGITUD`, `SITELAT`/`OBSLAT`/`LATITUDE`, `OBSALT`/`ALTITUDE` | also `OAJ TEL GEOLON`, `OAJ TEL GEOLAT`, `OAJ TEL GEOELEV` |
| Header FWHM | `FWHM` (pixels) | `OAJ PRO FWHMSEXT` (arcsec) first, then `FWHM` (pixels) |
| Total exposure time | none | `TEXPTIME` |
| Trail-duration preference | observation interval, then `EXPTIME` | `TEXPTIME`, then observation interval, then `EXPTIME` |

New aliases should be added to a profile only once the survey convention
has been verified.

### 1.3 Observation time

[`get_header_time()`](../jpod/fits_header/metadata.py#L218) reads the first
parsable keyword in `TIME_KEYWORDS`:

| Keyword | Format | Position within the exposure |
|---|---|---|
| `DATE-AVG`, `MJD-AVG` | ISO, MJD | mid |
| `DATE-BEG`, `MJD-BEG` | ISO, MJD | start |
| `DATE-OBS` | ISO (combined with `TIME-OBS` if the date has no time) | from comment |
| `OBSJD`, `OBSMJD`, `MJD-OBS` | JD, MJD | from comment |
| `SHUTOPEN` | ISO | start |

The position within the exposure is resolved with this precedence: the
`TIME_REFERENCE` constant in `main.py`; the keyword definition; a single
unambiguous "start", "mid" or "end" word in the card comment; otherwise the
start of the exposure (the FITS convention for `DATE-OBS`). The `DATE_OBS`
constant in `main.py` overrides the header time altogether. Times are
treated as UTC; a `TIMESYS` other than UTC produces a warning but no
conversion.

The photometric exposure time is read from `EXPTIME`, `EXPOSURE` or `EXPTIM`
(first positive value). The exposure start and end are computed from the
timestamp, its position and this exposure time, unless an explicit
`DATE-END` or `MJD-END` card gives the end (ignored when `DATE_OBS` is set).
The observation interval is left undefined, rather than guessed, when there
is no exposure time and the interval cannot be fixed by a start timestamp
and an explicit end card. An end time earlier than the start raises an error.

[`_select_trail_duration()`](../jpod/fits_header/metadata.py#L268) chooses
the duration used for trail lengths according to the profile preference
(Section 1.2). This choice does not affect photometry, which always uses the
photometric exposure time. `describe_time()` prints the timestamp, the
exposure values, the interval and the adopted trail duration.

### 1.4 Observatory code

[`_get_observatory_code()`](../jpod/fits_header/metadata.py#L410) applies a
fixed priority:

1. `OBSCODE`, `MPCCODE` or `OBS-CODE`, if the value has the form of an MPC
   code (three digits, or a letter followed by two digits);
2. a match in the bundled MPC list (`fits_header/obscodes_extended.json`) by
   [`find_code()`](../jpod/fits_header/obscodes.py#L127): first by site
   coordinates (within 0.005 Earth radii, about 32 km), then by the
   significant words of `TELESCOP`/`OBSERVAT`. Codes within 0.002 Earth radii
   (about 13 km) of each other are treated as the same site; a name that
   matches codes at different sites is not resolved;
3. the `--observatory` argument;
4. the geocentric code `500`, with a warning.

The observatory code is used for the ephemeris queries only.

### 1.5 Photometric metadata and pixel units

The following cards are read as numbers and retained only if finite (and,
where stated, positive):

- zero points `ZP`, `MAGZERO`, `PHOTZP`, in that order of precedence;
- saturation: first positive value of `SATURATE`, `SATLEVEL`;
- gain (e⁻/ADU): first positive value of `EGAIN`, `GAIN`;
- `FILTER` (string).

`MAGLIM` is stored as found in the header, without numerical validation
(Section 8).

[`_classify_image_units()`](../jpod/fits_header/metadata.py#L494) classifies
the pixel values as integrated ADU/DN, integrated electrons, ADU/DN per
second, electrons per second, or unknown. It considers `BUNIT` and its
comment, the cards `BTYPE`, `DATATYPE`, `IMAGEUNIT`, `UNITS` and `BUNIT*`,
and `COMMENT`/`HISTORY` text or card comments that explicitly describe image,
pixel or data units. A plain ADU/DN or electron label denotes integrated
values; a rate requires an explicit `/s`, `/sec`, `per second` or `s^-1`.
Generic "counts", conflicting labels, or a conflict about whether values are
rates yield "unknown". If no explicit unit is present, comments on
`PEDESTAL`, `CBLACK` or `CWHITE` that name ADU/DN support an inference of
integrated ADU/DN; a gain comment of the form "e-/ADU" corroborates, but
cannot by itself establish, that inference. `describe_units()` prints the
result and the evidence.

## 2. Measure the image and determine the limiting magnitude

### 2.1 `measure_image()`

[`measure_image()`](../jpod/image_analysis.py#L46) performs a single
image-analysis pass whose results are shared by the FWHM report, the
trailing-loss correction, the catalog calibration and the sky-noise limit.
It returns `ImageMeasurements` with the adopted FWHM (`fwhm_pixels`), the
image-measured FWHM (`measured_fwhm_pixels`), the background map, the
robust residual scatter (`noise`) and up to 50 vetted stars with aperture
fluxes and sky coordinates. The procedure is detailed in Appendix A.3; in
summary:

1. a Photutils `Background2D` map (50 × 50-pixel boxes, 3 × 3 median filter,
   `MedianBackground`) is subtracted;
2. local maxima above five times the scaled MAD of the residual are found,
   and the 200 brightest are examined;
3. candidates that are saturated, too elongated (axis ratio > 1.3), of low
   profile SNR (< 20), flat-topped or blended are rejected;
4. the FWHM is the robust median of the remaining profile widths, unless a
   header FWHM agrees with it to within a factor of two, in which case the
   header value is adopted;
5. aperture fluxes are measured with radius equal to the adopted FWHM.

If no usable stars are found, a valid header FWHM is still adopted; if
there is none, `fwhm_pixels` is `None`. The pipeline then continues without
trailing-loss correction and without catalog calibration.

### 2.2 Selection of the limiting magnitude

`pipeline()` selects the limiting magnitude in this order:

1. **Header `MAGLIM`.** If present, it is used directly as `m_lim` and
   neither the zero point nor the automatic limit is computed. It is
   compared with a colour-shifted asteroid magnitude (Section 6). For J-VAR
   images prepared with `edit_jvar_header.py`, `MAGLIM` is the catalog
   5σ point-source depth in a 3″ aperture (`depth3arc5s`) in rSDSS.
2. **Automatic V-band limit.** Otherwise a zero point is determined
   (Section 2.3). If one is available **and** `FILTER` is recognized as V,
   `calculate_limiting_magnitude()` is evaluated (Section 2.4).
3. **Fallback.** If any condition fails, the `--vlim` value (default 21.5)
   is used. The terminal output states the reason.

### 2.3 `determine_zero_point()`

[`determine_zero_point()`](../jpod/photometric_calibration.py#L46) returns a
`ZeroPointResult` in the convention

\[
m = ZP - 2.5\log_{10} F_{\rm rate},
\]

where \(F_{\rm rate}\) is the background-subtracted aperture flux per second
in the native pixel unit.

1. A header `ZP` is returned if present; a differing `MAGZERO` or `PHOTZP`
   raises a `RuntimeWarning`. Otherwise `MAGZERO` is returned (warning if
   `PHOTZP` differs), and otherwise `PHOTZP`. The catalog is not read in
   these cases.
2. Without a header zero point, catalog calibration against ASTAP V50 is
   attempted only if `FILTER` is recognized by
   [`is_v_filter()`](../jpod/photometric_calibration.py#L307) (`V`,
   `JOHNSON V`, `JOHNSON-V`, `BESSELL V`, `V BAND`, case-insensitive), the
   exposure time is positive, the WCS is celestial, the pixel units are
   known, the catalog directory exists, at least five measured stars and an
   FWHM are available.
3. Catalog stars are matched to measured stars (Appendix A.4); each pair
   gives \(ZP_i = V_i + 2.5\log_{10}F_{i,\rm rate}\), with
   \(F_{i,\rm rate} = F_i/t_{\rm exp}\) for integrated images and
   \(F_i\) for rate images.
4. Values more than three scaled MADs from the median are rejected (if the
   MAD is nonzero). At least five values must remain. The result is their
   median, reported with their scaled MAD as `scatter`; the scatter is not a
   standard error.

The catalog directory is resolved by
[`resolve_v50_catalog_dir()`](../jpod/config.py#L30): `astap/` beside the
`jpod/` package, otherwise `astap/` in the working directory.

### 2.4 `calculate_limiting_magnitude()`

[`calculate_limiting_magnitude()`](../jpod/photometric_calibration.py#L212)
computes a sky-Poisson-limited point-source magnitude in a circular aperture
of **3″ diameter**:

\[
A_{\rm pix} = \pi\left(\frac{1.5''}{s}\right)^{2},\qquad
\sigma_{\rm sky,rate} = \sqrt{\frac{A_{\rm pix}\,b}{q\,t_{\rm exp}}},\qquad
V_{\rm lim} = ZP - 2.5\log_{10}\!\left(\mathrm{SNR}\,\sigma_{\rm sky,rate}\right),
\]

where \(s\) is the pixel scale (arcsec/pixel), \(B\) the median of the
background map, \(b = B/t_{\rm exp}\) for integrated images and \(b = B\)
for rate images, \(q\) the gain (e⁻/ADU) for ADU/DN data and 1 for electron
data, and SNR the `--snr` threshold (CLI default 5; the function's own
default is 3). The calculation requires a positive exposure time, a finite
zero point, a positive finite median background, known pixel units and,
for ADU/DN data, a positive `EGAIN` or `GAIN`. It does not require an FWHM.
The aperture and threshold match the 5σ, 3″-aperture convention of the
J-PLUS/J-VAR depth values.

The model contains sky Poisson noise only (no read noise, dark current,
source noise or background-estimation error) and yields one image-wide
value. The zero point refers to the FWHM-radius aperture of Section 2.1,
whereas the noise refers to the 3″ aperture; no aperture correction is
applied between them (Section 8). The
[limiting-magnitude guide](./limiting_magnitude_guide.md) discusses the
model in detail.

## 3. Query a small-body provider

The search radius is the largest centre-to-corner separation of the image
plus `MARGIN` (5′, `config.py`), so that objects just outside the field whose
uncertainty region reaches the image are retained. The `--provider` option
selects the service; both receive the same field centre, radius and
observatory code.

### 3.1 SkyBoT (`--provider skybot`, default)

[`query_skybot()`](../jpod/providers/skybot.py#L142) sends an IMCCE SkyBoT
cone search through Astroquery for asteroids and comets (not planets) at the
exact UTC exposure start, with `position_error = 0″`, which disables SkyBoT's
default 120″ positional-error cut. Poorly constrained objects are therefore
retained; their `posunc` can be very large.
[`_read_skybot_response()`](../jpod/providers/skybot.py#L18) checks the HTTP
status, XML well-formedness, `QUERY_STATUS` and the presence of a VOTable
before parsing. SkyBoT types of the form `Class>Subclass` are split into
`class` and `sub-class`; `Trojan`, `Mars-Crosser` (`MC`), `Hungaria`
(`MB`/`Hungaria`) and `Comet` are mapped explicitly, and other unmapped types
are listed in the terminal.

### 3.2 MPC MPChecker (`--provider mpc`)

[`query_mpc_identification()`](../jpod/providers/mpchecker.py#L169) submits
the MPChecker web form. Its constraints are:

- the observatory code must have three characters, and the radius must not
  exceed 300′; it is rounded up to an integer number of arcminutes;
- a magnitude limit is mandatory; J-POD sends `V ≤ 30`. This is a query
  limit, not the detection limit;
- the epoch is the exposure start rounded to 0.01 day (14.4 min); the
  rounded epoch is stored as `provider_epoch`;
- requests are retried up to three times on HTTP 429/5xx with exponential
  back-off;
- rates are reported in arcsec/h with lower precision than SkyBoT, and no
  positional uncertainty or dynamical class is returned (`posunc` is NaN,
  `class` is empty).

### 3.3 Common schema

Both adapters return a table built by
[`make_provider_table()`](../jpod/providers/schema.py#L29):

| Column | Content |
|---|---|
| `Name`, `Number` | Designation and number (empty if unnumbered) |
| `RA`, `DEC` | Position at `provider_epoch` (deg) |
| `RA_cosdec_rate`, `DEC_rate` | Eastward (including cos δ) and northward tangent-plane rates (arcsec/h) |
| `sky_speed` | \(\sqrt{\dot\alpha_*^2 + \dot\delta^2}\) (arcsec/h); no further cos δ factor |
| `V` | Predicted apparent V magnitude |
| `posunc` | Provider positional uncertainty (arcsec; NaN for MPChecker) |
| `class`, `sub-class` | Dynamical class (empty for MPChecker) |
| `provider`, `provider_epoch` | Source and epoch of the values |

### 3.4 Provider failures

Exceptions listed in `PROVIDER_ERRORS`
([`providers/errors.py`](../jpod/providers/errors.py#L26): `requests`
exceptions, Astroquery timeouts, `ValueError`, `KeyError`,
`ProviderResponseError`) raised during the provider call are converted to a
`ProviderQueryError`. `main()` records the image in
`output/failed_images_<UTC>.txt` ([`ErrorsLog`](../jpod/errors_log.py#L14)),
continues with the next image and exits with status 1 at the end of the run.
Nothing is written for the failed image. The same exception types raised
elsewhere in the pipeline are not caught.

### 3.5 Example: epoch difference between providers

For `data/J75_01_20110720204510.fits` (code `J75`, exposure
20:45:10–20:46:40 UTC on 2011-07-20) both queries use a radius of about
1.067°. SkyBoT is queried at 20:45:10 UTC; the MPChecker epoch, rounded to
0.01 day, is 20:38:24 UTC, 6 min 46 s earlier. Provider values must
therefore not be compared as if they referred to the same instant; Horizons
is queried at each provider's own epoch for that comparison (Section 4).

## 4. Enrich candidates with JPL Horizons

[`enrich_with_horizons()`](../jpod/horizons.py#L341) first copies the
provider values to `*_provider` columns and initializes the end position by
propagating the provider rates over the observation interval. For each
object, [`jpl_identifiers()`](../jpod/horizons.py#L172) builds candidate
identifiers (the number, a number in parentheses in the name, an unwrapped
provisional designation, then the name), which are tried in turn.

[`query_jpl_horizons()`](../jpod/horizons.py#L221) requests ephemerides at
three epochs (deduplicated within 10⁻⁵ s): the provider epoch, the exposure
start and the exposure end. It returns:

- at the exposure start: `RA`, `DEC`, `RA_cosdec_rate`, `DEC_rate`,
  `sky_speed`, `H`, `SMAA_3sigma`, `SMIA_3sigma`, `THETA_3sigma`, and
  `LOV_PA = (90° − THETA_3sigma) mod 180°` (the conversion assumes that
  Horizons measures Θ from the +RA direction toward north);
- at the exposure end: `RA_end`, `DEC_end`;
- at the provider epoch: `RA_horizons`, `DEC_horizons` and the
  corresponding rates, for provider-versus-Horizons comparison.

If Horizons supplies the complete track (start and end positions and both
rate components), these replace the working columns and `source` is set to
`JPL Horizons`; otherwise the provider values are kept and `source` names
the provider. In that case the working "start" position refers to
`provider_epoch`, which for MPChecker can differ from the exposure start by
up to 7.2 min.

**Caching.** Results are cached in memory for the run and in an SQLite file
(`<workdir>/database/jpl_horizons_cache.db` by default, `--cache-dir` to
change it) keyed by identifier, epoch list (JD) and observatory code.
`--no-cache` bypasses the file cache. Cached entries are not invalidated
when Horizons orbit solutions change.

**Missing uncertainty ellipse.** When Horizons provides no `SMAA_3sigma` or
`SMIA_3sigma`, the observed arc is parsed from the Horizons response header
([`_parse_horizons_header_arc()`](../jpod/horizons.py#L196); minimum 0.5 d
for arcs given in days, at least 365.25 d for arcs given as years), and a
circular 3σ radius is estimated with
[`estimate_r_3sigma_desmars()`](../jpod/horizons.py#L303):

\[
r_{3\sigma} = 3 \times 10^{\,a\log_{10}(L/{\rm d}) + b}\ \text{arcsec},
\]

with \((a, b) = (-1.448, 5.804)\) for \(L < 10\) d, \((-2.460, 6.774)\)
for \(10 \le L < 250\) d, \((-2.036, 6.528)\) for \(250 \le L < 8000\) d and
\((-0.254, -0.270)\) otherwise, after Desmars et al. (2013). `SMAA_3sigma`
and `SMIA_3sigma` are set to \(r_{3\sigma}\) and the angles to 0.

**Failures.** Any exception raised by a Horizons query is caught for that
identifier; if all identifiers fail, the error is printed and the object
keeps its provider values without an ellipse.

Differences between providers arise not only from the epoch, but also from
MPChecker's magnitude limit, the disabled SkyBoT uncertainty cut, and differences in designation formatting and
catalog coverage. Comparisons should match normalized designations and keep
provider-only objects visible.

## 5. Project onto the image and compute trails

[`add_ellipse_image_angle()`](../jpod/image_geometry.py#L228) converts
`LOV_PA` (from north through east) into `ellipse_angle`, the orientation of
the major axis in pixel coordinates (counter-clockwise from +x, from 0° up
to, but excluding, 180°).

[`filter_in_image()`](../jpod/image_geometry.py#L277) projects the start and
end positions through the WCS (`x_pix`, `y_pix`, `x_pix_end`, `y_pix_end`)
and retains an object if, at either epoch, its 3σ ellipse (or, without an
ellipse, a circle of radius `posunc`) overlaps the image rectangle
\([-0.5, n_x - 0.5] \times [-0.5, n_y - 0.5]\).

[`compute_trail_length()`](../jpod/image_geometry.py#L315) computes
`trail_length = sky_speed × t_trail` (arcsec) and `trail_length [px]`, where
\(t_{\rm trail}\) is the adopted trail duration (Section 1.3), falling back
to the observation interval and then the photometric exposure time.

[`add_trailing_loss()`](../jpod/trailing_loss.py#L16) applies the
trailing-loss relation of Jones et al. (2018),

\[
\Delta m = 1.25\log_{10}\!\left(1 + \frac{a\,x^{2}}{1 + b\,x}\right),\qquad
x = \frac{\text{trail length}}{\mathrm{FWHM}},
\]

with \((a, b) = (0.42, 0)\), the detection loss for a PSF-like detection
filter (the SNR loss would use \((0.67, 1.16)\)). It adds
`trail_length / FWHM`, `trailing_loss` and `V_trailing = V + Δm`. Without an
FWHM these columns are NaN and the unadjusted `V` is used downstream.

## 6. Compute detection probabilities

[`add_detection_probability()`](../jpod/detection.py#L68) adds three
columns.

**Positional probability `P_pos`.** The true start position is modelled as
a bivariate normal distribution centred on (`x_pix`, `y_pix`). Its 1σ
semi-axes are `SMAA_3sigma/3` and `SMIA_3sigma/3` (converted to pixels) at
`ellipse_angle`; without an ellipse, an isotropic σ equal to `posunc`
(interpreted as 1σ) is used, or zero if `posunc` is unavailable. A variance
of 10⁻⁶ px² is added on the diagonal for numerical stability. With
\((\Delta x, \Delta y)\) the predicted motion during the exposure,
[`bounds_inside_both_ends()`](../jpod/detection.py#L25) gives the rectangle
of start positions for which the object lies inside the image at both the
start and the end of the exposure:

\[
x \in [\max(x_{\min}, x_{\min} - \Delta x),\ \min(x_{\max}, x_{\max} - \Delta x)],
\]

and likewise in \(y\). `P_pos` is the probability mass in this rectangle,
evaluated with the bivariate normal CDF
([`position_probability()`](../jpod/detection.py#L36)). Because the image is
convex and the motion is linear, this is also the probability that the
object remains in the image throughout the exposure. An object that enters
or leaves the field during the exposure therefore contributes zero, even if
part of its trail is recorded. The uncertainty of the motion vector is not
modelled.

**Magnitude probability `P_mag`.** With \(m\) equal to `V_trailing` where
finite and `V` otherwise,

\[
P_{\rm mag} = \Phi\!\left(\frac{m_{\rm lim} - m'}{\sigma_V}\right),
\]

where \(\Phi\) is the standard normal CDF and \(\sigma_V\) is `--sigmav`.

- With a header `MAGLIM`: \(m_{\rm lim} = \) `MAGLIM` and \(m' = m - 0.23\),
  a fixed \(r - V = -0.23\) mag offset (Hoffmann et al. 2024). The offset is
  applied regardless of `FILTER`, i.e. `MAGLIM` is assumed to be an r-band
  depth.
- Otherwise: \(m_{\rm lim}\) is the automatic \(V_{\rm lim}\) or `--vlim`,
  and \(m' = m\).

The limit itself is treated as exact. Objects with no magnitude obtain NaN.

**Detection probability.** \(P_{\rm det} = P_{\rm pos}\,P_{\rm mag}\).
`detectable` is true where \(P_{\rm det} \ge\) `--pmin`. The terminal reports
the number of detectable objects and the expected number of detections,
\(\sum P_{\rm det}\) (NaN values ignored). The table is then sorted by
decreasing `P_det`.

## 7. Plots and output table

With `--savefig`, three PNG files are written to `output/plots/` at 300 dpi:

- `<image>_candidates.png`: objects of class `NEA` with their (magnified)
  uncertainty ellipses; all objects if none is an NEA (e.g. with MPChecker);
- `<image>_survivors.png`: all objects, with detectable objects in green and
  annotated with `P_det`;
- `<image>_zoom.png`: cut-outs around the objects listed in `ZOOM_OBJECTS`
  (`main.py`), showing the start position and, for trails longer than
  5 pixels, the motion during the exposure.

The CSV file `output/tables/<image>_results.csv` contains the columns of
`OUTPUT_COLUMNS` ([`config.py`](../jpod/config.py#L11)), in this order, with
units appended to the column names (e.g. `RA [deg]`):

| Group | Columns |
|---|---|
| Identification | `Name`, `class`, `sub-class`, `source` |
| Positions and magnitudes | `RA`, `DEC`, `RA_end`, `DEC_end`, `V`, `V_trailing`, `H` |
| Motion | `RA_cosdec_rate`, `DEC_rate`, `sky_speed` |
| Trailing | `trail_length`, `trail_length [px]`, `trail_length / FWHM`, `trailing_loss` |
| Uncertainty ellipse | `SMAA_3sigma`, `SMIA_3sigma`, `LOV_PA`, `ellipse_angle` |
| Probabilities | `P_pos`, `P_mag`, `P_det`, `detectable` |

Provider identifiers, epochs, pixel positions and provider-versus-Horizons
comparison columns remain in the in-memory table but are not saved. The
limiting magnitude and its provenance are printed in the terminal but are
not stored in the CSV.

## 8. Known limitations

The following properties of the current code affect the interpretation of
the results and are not yet resolved:

1. **Aperture consistency.** The catalog zero point refers to an aperture of
   radius equal to the FWHM, while the automatic limit uses a 3″-diameter
   aperture; no aperture correction links the two. The two coincide only
   when FWHM ≈ 1.5″. For header zero points, the aperture convention of the
   provider of the zero point is not checked.
2. **`MAGLIM` path.** `MAGLIM` is used without numerical validation and
   without checking `FILTER`; the fixed −0.23 mag offset assumes an r-band
   depth and a single representative asteroid colour.
3. **Uncertainty propagation.** The limiting magnitude is treated as exact;
   uncertainties in the zero point, FWHM and background are not propagated
   into `P_mag`. Positional uncertainty is evaluated at the exposure start
   only.
4. **Noise model.** The automatic limit includes sky Poisson noise only and
   is image-wide.
5. **Desmars fallback.** The statistical radius does not use the object's
   own covariance, and for arcs shorter than a few days it exceeds 10⁴″,
   which makes `P_pos` effectively uninformative.
6. **Error handling.**
   - SkyBoT HTTP errors (status ≥ 400) and non-XML responses are raised as
     `RuntimeError`, which is not in `PROVIDER_ERRORS`; such failures stop
     the run instead of being logged.
   - Horizons errors are caught with a generic `except Exception`, so
     programming errors in that step are reported as query failures.
7. **Horizons cache.** Cached entries do not expire.
8. **Pixel scale.** Only the first celestial axis is used.

## Appendix A. Detailed walkthrough

### A.1 Image-unit classification: secondary evidence

[`_adu_header_evidence()`](../jpod/fits_header/metadata.py#L584) is used
only when no explicit unit clue is present. It requires an ADU/DN mention in
the comment of `PEDESTAL`, `CBLACK` or `CWHITE`, and records gain comments of
the form "electrons/ADU" or "e-/DN" as corroborating evidence. If any card
also indicates a rate, the result is "unknown". FITS `BSCALE`/`BZERO` describe
integer storage and are not used as unit information.

### A.2 Observatory lookup

[`site_xyz()`](../jpod/fits_header/obscodes.py#L39) converts geodetic
longitude, latitude and altitude (WGS84) into the geocentric
\((\rho\cos\phi', \rho\sin\phi')\) representation of the MPC list.
[`load_obscodes_safe()`](../jpod/fits_header/obscodes.py#L82) reports an
unreadable list and continues with the remaining fallbacks. Entries without
a fixed position (spacecraft, roving observers) are ignored. When several
codes share a site, the one with the most significant words in common with
the header name, then the shortest name, is reported, and the others are
listed.

### A.3 Inside `measure_image()`

**Background and detection noise.** Pixels are converted to floating point;
non-finite pixels are masked and replaced by the median only in the array
passed to `Background2D` (box size \(\min(50, n)\) per axis, 3 × 3 filter,
`MedianBackground`, `exclude_percentile = 100`). The residual
\(r = I - B\) has its robust scatter

\[
\sigma_{\rm detect} = 1.4826\,\mathrm{median}\left(|r - \mathrm{median}(r)|\right).
\]

\(\sigma_{\rm detect}\) is used only for source detection and qualification;
it is not the sky noise of Section 2.4.

**Candidate selection.** Local maxima of the residual in a 9 × 9 footprint
with \(r > 5\sigma_{\rm detect}\) are sorted by peak value, and the brightest
200 are examined. Each must lie at least 5 pixels from the edge (11 × 11
cut-out). A candidate is rejected if:

- its peak pixel is at or above the header saturation level;
- the positive-weighted second moments give a non-positive eigenvalue;
- the axis ratio \(\sigma_{\rm major}/\sigma_{\rm minor}\) exceeds 1.3;
- its profile SNR, \(\sum w / (\sigma_{\rm detect}\sqrt{2\pi\sigma_{\rm major}\sigma_{\rm minor}})\),
  is below 20; or
- without a saturation card, more than one pixel of the 3 × 3 core equals
  the peak value (a flat-topped, possibly clipped, core).

Centroids are the first moments of the positive residual values; negative
values are excluded from the weights. The covariance matrix of the second
moments has eigenvalues \(\sigma_{\rm minor}^2, \sigma_{\rm major}^2\); the
profile FWHM is \(2\sqrt{2\ln 2}\,\sqrt{\sigma_{\rm major}\sigma_{\rm minor}}
\approx 2.35482\sqrt{\sigma_{\rm major}\sigma_{\rm minor}}\). This is a
moment-based Gaussian-equivalent width, not a PSF fit.

**Blends and FWHM.**
[`_reject_blended_profiles()`](../jpod/image_analysis.py#L266) removes every
profile with another profile closer than twice the larger of their FWHMs.
[`_robust_median_fwhm()`](../jpod/image_analysis.py#L284) applies up to three
rounds of 3-scaled-MAD clipping and returns the median.
[`_select_fwhm()`](../jpod/image_analysis.py#L246) adopts the header FWHM if
\(0.5 \le {\rm FWHM_{header}}/{\rm FWHM_{measured}} \le 2\), and otherwise
prints a note and adopts the measured value. If no profile survives,
[`_measurements_without_stars()`](../jpod/image_analysis.py#L232) keeps the
background and noise and adopts the header FWHM if valid.

**Aperture photometry.** For each retained profile, the flux is the sum of
residual values of valid pixels whose centres lie within one adopted FWHM of
the centroid:

\[
F = \sum_{(x - x_c)^2 + (y - y_c)^2 \le {\rm FWHM}^2} (I_{x,y} - B_{x,y}).
\]

Stars whose window of half-size \(\max(5, \lceil 1.5\,{\rm FWHM}\rceil)\)
crosses the image edge, or whose flux is not finite and positive, are
skipped. The 50 brightest stars are returned with their WCS coordinates.

### A.4 V50 catalog matching

1. [`_catalog_files_for_stars()`](../jpod/photometric_calibration.py#L315)
   uses a matching radius of \(\max(2, {\rm FWHM})\) pixels, converted to an
   angle with the pixel scale. For each measured star it evaluates the star
   position and eight points at that radius (every 45°), and collects the
   distinct sky cells containing them. Missing cell files produce a warning.
2. [`_cell_for_coordinate()`](../jpod/photometric_calibration.py#L339)
   returns ASTAP's one-based ring (declination bands of 90°/17.5 ≈ 5.14°,
   with polar caps) and cell indices; files are named
   `v50_<ring><cell>.1476`.
3. [`_read_v50_files()`](../jpod/photometric_calibration.py#L366) skips the
   110-byte header and decodes all 6-byte records of each selected file.
   Marker records (first three bytes 255) set the declination high byte and
   the magnitude, in 0.1 mag steps, of the following star records. Malformed
   or unreadable files are skipped with a warning.
4. Catalog positions are projected with the WCS; those outside the image by
   more than the matching radius are discarded.
5. [`_match_stars()`](../jpod/photometric_calibration.py#L419) finds, with a
   KD-tree, the nearest measured star of each catalog star within the
   matching radius, then accepts candidate pairs in order of increasing
   separation, using each star at most once. This greedy assignment is not
   guaranteed to be globally optimal in crowded fields.

### A.5 Unit handling in the limit

For the four supported pixel-unit types, the rate-domain sky variance of
Section 2.4 becomes

| Pixel units | \(\sigma^2_{\rm sky,rate}\) |
|---|---|
| integrated ADU/DN | \(A_{\rm pix}B/(g\,t_{\rm exp}^2)\) |
| integrated electrons | \(A_{\rm pix}B/t_{\rm exp}^2\) |
| ADU/DN per second | \(A_{\rm pix}B/(g\,t_{\rm exp})\) |
| electrons per second | \(A_{\rm pix}B/t_{\rm exp}\) |

Header zero points are interpreted in the same per-second, native-unit
convention; whether this holds for a given instrument must be verified
against its documentation.

## References

- Desmars, J., Bancelin, D., Hestroffer, D., & Thuillot, W. 2013, A&A, 554,
  A32, "Statistical and numerical study of asteroid orbital uncertainty".
- Hoffmann et al. 2024, cited in `detection.py` for the \(r - V\) offset.
  The code does not give the full reference; it is presumably Hoffmann, T.,
  et al., "Debiasing astro-Photometric Observations with Corrections Using
  Statistics (DePhOCUS)", arXiv:2408.07474 (to be confirmed).
- Jones, R. L., et al. 2018, Icarus, 303, 181, "The Large Synoptic Survey
  Telescope as a Near-Earth Object discovery machine".
