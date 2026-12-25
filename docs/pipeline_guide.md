# J-POD pipeline guide

This guide describes how one FITS image is processed by
`jpod.main.pipeline`. When a directory is selected, `main` calls this pipeline
once for each FITS file (`*.fits` and `*.fz`), sequentially or, with
`-j/--workers` > 1, in parallel worker processes. Section 1 covers the image
and its photometry, Sections 2–3 the two preparatory commands that build the
ephemeris dataset, Sections 4–7 the per-image detection steps, and Section 8
the run summary, Section 9 the inspection cutouts. The exact call order inside `pipeline()` is given in
Section 1.1.

## 1. Load the FITS image and resolve metadata

This section traces what happens from the time [`pipeline()`](../jpod/main.py#L55)
starts processing one FITS file until the magnitude threshold is ready for
asteroid detection. For readability it presents all the image and photometry
steps together; in the code, the candidate lookup and overlap filter of
Sections 4–5 run between loading the image and measuring it (Section 1.1).
Appendix A gives a more granular walkthrough of the image-analysis and
catalog-matching helper algorithms.

### 1.1 Entry point and call order

The command-line entry point in `main.py` selects one file or a directory of
files and calls `pipeline()` once for each image. For each file the call
order is:

```text
main()
  -> pipeline(fits_file, args, output_dir, ephemerides)
       -> load_image(...)              [header only with --header-only, unless --savefig]
            [--header-only and the header lacks FWHM, MAGLIM, a zero point or
             the filter's colour: skipped, listed in skipped_images.csv]
       -> image_orientation(...)
       -> ephemerides.table_for_image(...)          (Section 4)
            [no candidates: return, no table written]
       -> add_ellipse_image_angle(...), filter_in_image(...)   (Section 5)
            [no overlapping candidate: return, no table written]
       -> measure_image(info)          [not with --header-only]
       -> header MAGLIM present: use it as the limit
          otherwise:
            -> determine_zero_point(info, measurements, catalog_dir)
            -> calculate_limiting_magnitude(...)  [V filter]
            -> calculate_native_limiting_magnitude(...)  [supported native filter]
       -> compute_trail_length(...), add_trailing_loss(...)  (Section 5)
       -> add_detection_probability(...)                     (Section 6)
       -> plots (--savefig) and CSV                          (Section 7)
```

The order matters in three ways:

- The overlap filter needs only the WCS, so it runs **before** the costly
  image measurement. An image with no overlapping NEA is never measured and
  writes no result table.
- When the header contains `MAGLIM`, it is the limit: no zero point and no
  sky-noise limit are computed. The image is still measured for the FWHM
  (trailing loss), unless `--header-only` is given.
- Without `MAGLIM`, `measure_image()` is called **before**
  `determine_zero_point()`, even if the FITS header already contains a zero
  point. It produces the background and FWHM needed by the later limit
  calculation and also detects/measures stars for a possible catalog
  calibration. A usable header zero point makes `determine_zero_point()`
  return without opening the catalog, but it does not skip the
  already-completed image measurement pass.

With `--header-only`, the pixels are not read: the header FWHM (a positive,
finite value from the profile's FWHM card) and `MAGLIM` are used without being
checked against the image. The header must also have a zero point (`ZP`,
`MAGZERO` or `PHOTZP`; not used in this mode, but its absence marks an image
the calibration pipeline did not finish) and its filter must have a colour in
`V_MINUS_FILTER`. An image that lacks any of these is skipped right after its
header is read, and listed with what is missing in
`<output_dir>/skipped_images.csv`. After inspecting them, process those images
with `--image-list <output_dir>/skipped_images.csv` (without `--header-only`
they are measured, with `--vlim` as the limit where `MAGLIM` is missing; with
`--header-only`, once their headers are complete). Pixels are always read
when `--savefig` is given.

### 1.2 `load_image()`: pixels, WCS, and metadata

[`load_image()`](../jpod/image_geometry.py#L77) in `image_geometry.py` opens
the FITS file once, selects the science image HDU, and reads its header and
(unless `read_data=False`) its pixel array. It passes that already-read
header to
[`resolve_header_metadata()`](../jpod/fits_header/metadata.py), which applies a detected
header profile and returns normalized values with their source cards. The
returned `ImageInfo` object is the shared bundle used by later steps. At a
high level it contains:

- the image data array (`None` when only the header was read) and its width
  and height;
- a WCS (World Coordinate System) made from the FITS header;
- sky coordinates for the image center and four corners;
- pixel scale in arcseconds per pixel;
- the observation time, start/end interval, keyword exposure-time value, and
  separately calculated observation duration;
- the resolved observatory code and where it came from;
- selected header values: FWHM with source and units, `MAGLIM`, `ZP`,
  `MAGZERO`, `PHOTZP`, `SATURATE` or `SATLEVEL`, `EGAIN` or `GAIN`, and
  `FILTER`; and
- `BUNIT` plus relevant unit-related card comments, used to classify pixels
  as integrated ADU/DN, integrated electrons, ADU/DN per second, electrons per
  second, or unknown.

The WCS is essential for catalog calibration. Catalog stars are stored at sky
coordinates (right ascension and declination); the WCS projects those
coordinates to image pixels so the program can match catalog and detected
stars.

#### Header profiles and normalized metadata

[`metadata.py`](../jpod/fits_header/metadata.py) is the central place for interpreting
raw metadata cards. It receives the selected Astropy header from
`load_image()` and does not open the FITS file itself.
`select_header_profile()` chooses the OAJ (T80Cam) profile only when one of
the distinctive cards `OAJ TEL GEOLON` or `OAJ PRO FWHMSEXT` is present;
otherwise the generic profile is used. Profiles map survey-specific aliases
and units to common fields, not image-analysis or photometry algorithms.

For example, the OAJ profile recognizes `OAJ PRO FWHMSEXT` as arcseconds
and maps `OAJ TEL GEOLON`, `OAJ TEL GEOLAT`, and `OAJ TEL GEOELEV` to
normalized site coordinates. Generic `FWHM` continues to mean pixels. Add
new card aliases and units to a profile when a survey convention is verified.

The metadata resolver checks explicit observatory-code cards first, then
normalizes site coordinates and names for `find_code()` in
`fits_header/obscodes.py`. If no unambiguous list match exists, the
`--observatory` value is used (default `OBSERVATORY_FALLBACK` = Z32 in
`jpod/config.py`, shared by `j-pod`, `j-pod-index` and `j-pod-propagate`). The observatory code is for ephemeris
calculations and is separate from image photometry.

#### Observation-time metadata

The normalized metadata keeps the selected timestamp, keyword exposure-time
value, and observation interval distinct:

- Timestamp aliases are shared generic rules such as `DATE-AVG`, `DATE-BEG`,
  `DATE-OBS`, `OBSJD`, and `MJD-OBS`. Their reference (start, middle, end) is
  taken from the keyword definition or comment; ambiguous `DATE-OBS` defaults
  to start. The overrides `DATE_OBS` and `TIME_REFERENCE` are set in
  `jpod/config.py`; they are shared by the image index of `j-pod-propagate`
  and by `j-pod`, so both stages use the same epochs.
- The legacy exposure-time value is read from `EXPTIME`, `EXPOSURE`, or
  `EXPTIM`; photometric calculations continue to use this value. The OAJ
  profile separately reads `TEXPTIME` as its total exposure-time value.
- Explicit `DATE-END` or `MJD-END` cards determine the observation end when
  present; otherwise the interval is derived from the timestamp reference and
  exposure-time value.
- A manually configured observation timestamp takes precedence over a header
  end timestamp. If the start/end interval cannot be determined from the
  available cards (for example, no exposure value and a midpoint timestamp),
  its duration remains unavailable rather than being guessed.
- Both exposure-time values and the start/end-derived interval are retained.
  The profile's `trail_duration_preference` chooses the duration for trail
  calculations: the OAJ profile prefers `TEXPTIME`, then the observation
  interval, then the ordinary exposure-time value. The generic profile prefers
  the observation interval, then the ordinary exposure-time value. Change that
  profile setting to alter precedence. The chosen value and
  source are printed; it does not change photometric exposure handling or
  infer pixel normalization.

`describe_time(info)` reports the selected timestamp, the ordinary and total
exposure-time values, the observation interval, and the selected trail
duration. `describe_units(info)` reports the interpreted image-pixel units,
the source cards, and any reason the units remain unknown.

#### Other FITS cards collected

`MAGLIM`, when present, is read as the image's limiting magnitude without
further checks (its filter is not verified; see Section 6). The code reads
finite numeric zero-point values from `ZP`, `MAGZERO`, and `PHOTZP`, in that
precedence order. This step only parses their numbers; it
does not prove that a value uses the right filter or flux convention. The
first valid saturation card among
`SATURATE` and `SATLEVEL` can be used to exclude saturated stars. For gain, `EGAIN` is tried before `GAIN`. The loader classifies explicit
`BUNIT` values and relevant comments. Generic “counts” does not tell ADU/DN
from electrons, and conflicting clues are treated as unknown rather than
guessed. If explicit units are absent, comments on `PEDESTAL`, `CBLACK`, or
`CWHITE` that explicitly identify ADU/DN can support an inference of
integrated ADU/DN; a gain comment such as “e-/ADU” corroborates this but is
not sufficient by itself. Explicit image-unit metadata takes precedence.
A plain ADU/DN or electron label is treated as integrated data; an explicit
`/s`, `/sec`, or inverse-second suffix identifies a rate image.
ADU/DN sky-noise calculations require a positive gain; electron data do not
apply the gain a second time. Header zero points are still interpreted using
the existing per-second-flux convention, in the image's native data unit;
this convention should be verified for individual camera/software headers.

### 1.3 `measure_image()`: one shared image-measurement pass

Back in `pipeline()`, once at least one NEA overlaps the image, J-POD calls
[`measure_image(info)`](../jpod/image_analysis.py#L46). This function in
`image_analysis.py` is used both to report stellar FWHM and to provide
measurements to zero-point and limiting-magnitude calculations. Its return
value, `ImageMeasurements`, contains:

- `fwhm_pixels`: the selected representative stellar width;
- `background`: the spatial background map in the image's native pixel units;
- `noise`: a robust residual-scatter estimate used for detecting candidate
  stars; and
- `stars`: vetted `ImageStar` records with pixel positions, aperture fluxes,
  profile widths, and WCS-derived sky coordinates.

In order, `measure_image()`:

1. Converts the data to floating-point and rejects non-2-D images or images
   with no finite pixels.
2. Fills non-finite pixels only for the background-estimator input, while
   retaining a mask so they are excluded from measurements.
3. Calls Photutils `Background2D` with 50-by-50-pixel boxes, a 3-by-3 median
   filter, and `MedianBackground`. This returns a map of the local background.
4. Subtracts that map to form a residual image. It estimates a robust
   residual scatter with \(1.4826 \times \mathrm{median}(|x-\mathrm{median}(x)|)\).
   This scatter helps identify stars; it is **not** the aperture sky noise
   used in the limiting-magnitude equation.
5. Finds local maxima using a 9-by-9 maximum filter, retaining peaks above
   five times the residual scatter. It processes no more than the 200
   brightest candidates.
6. For each candidate, examines an 11-by-11-pixel cutout. Positive
   background-subtracted values estimate the centroid and profile moments.
   The moments give a profile width and elongation; overly elongated, low-SNR,
   saturated, or flat-topped candidates are rejected.
7. Calls
   [`_reject_blended_profiles()`](../jpod/image_analysis.py#L266) to remove
   detected profiles with another candidate within twice their local FWHM.
8. Calls
   [`_robust_median_fwhm()`](../jpod/image_analysis.py#L284) to find a
   representative profile width. It iteratively rejects widths more than
   three scaled MADs from the median, for up to three rounds.
9. Calls [`_select_fwhm()`](../jpod/image_analysis.py#L246) to decide whether
   to use that measured value or a header FWHM. A finite, positive header
   width is accepted unless it is more than a factor of two larger or smaller
   than the measured width. On such a mismatch it prints a note and uses the
   image-measured width.
10. Measures each retained star's **aperture flux**: it sums valid,
    background-subtracted pixels within a circular aperture whose radius is
    the selected FWHM. Non-positive fluxes and edge-truncated apertures are
    skipped. The brightest 50 resulting stars are retained for catalog
    matching.

If there are no candidate peaks, the residual scatter is unusable, or all
candidate profiles fail the quality checks,
[`_measurements_without_stars()`](../jpod/image_analysis.py#L232) preserves a
valid header FWHM when one exists and returns an empty star list. Without a
valid header FWHM, it returns the background/noise measurements with
`fwhm_pixels=None`; this lets the rest of the pipeline continue. The catalog
calibration and automatic limiting-magnitude calculation report that they
cannot proceed without stars or FWHM. The user-provided `--vlim` remains in
effect, trailing-loss columns are unavailable, and magnitude probabilities
use the unadjusted asteroid `V` magnitude.

`_reject_blended_profiles()` also handles an empty input list directly, so it
does not pass a malformed array to `cdist()`.

### 1.4 `determine_zero_point()`: header first, catalog second

When the header has no `MAGLIM`, `pipeline()` passes `ImageInfo`,
`ImageMeasurements`, and the resolved catalog path to
[`determine_zero_point()`](../jpod/photometric_calibration.py#L46). It uses
this precedence:

1. If a valid numeric `ZP` exists, use it. If either `MAGZERO` or `PHOTZP`
   also exists and differs, issue a Python warning; `ZP` still wins.
2. Otherwise, if a valid numeric `MAGZERO` exists, use it. If `PHOTZP` also
   exists and differs, issue a Python warning; `MAGZERO` still wins.
3. Otherwise, if a valid numeric `PHOTZP` exists, use it.
4. Only when no header zero point exists does the function consider a
   catalog-derived zero point. Catalog calibration is restricted to filters
   recognized by `is_v_filter()` (for example `V`, `JOHNSON V`, or
   `BESSELL V`) and recognized image units.
5. It checks exposure time, celestial WCS, shared measurements, catalog
   directory, and the number of detected stars. A catalog-derived calibration
   requires at least five valid matches.

For catalog matching, the helper sequence is:

```text
determine_zero_point()
  -> _catalog_files_for_stars()
       -> _cell_for_coordinate()
  -> _read_v50_files()
  -> WCS world_to_pixel()
  -> _match_stars()
  -> robust median / 3-MAD outlier rejection
```

`_catalog_files_for_stars()` selects only ASTAP sky cells around the detected
stars, adding surrounding points so a match near a cell boundary is not
missed. `_cell_for_coordinate()` converts each sky position to ASTAP's
one-based ring/cell numbering. `_read_v50_files()` decodes the selected
binary V50 records into arrays of RA, declination, and Johnson V magnitude.
The WCS projects those catalog positions to pixels; `_match_stars()` makes
nearest-neighbor, one-to-one matches within the pixel tolerance.

For each retained match, integrated-image flux is divided by exposure time;
rate-image flux is used directly. The individual per-second zero point is

\[
ZP_i = V_i + 2.5\log_{10}(F_{i,\rm rate}),
\]

where \(V_i\) is the catalog magnitude and \(F_i\) is the measured,
background-subtracted aperture flux in the image's native units;
\(F_{i,\rm rate}\) is that flux per second in the same native units. Outliers
are clipped using the median and scaled median absolute deviation (MAD). The
final image zero point is the median of the remaining individual estimates.
The reported robust scatter describes their spread; it is not yet a full
uncertainty estimate.

The catalog is **not opened** when a usable header zero point is found. The
image-measurement pass still ran first, as described above.

### 1.5 Automatic limits from image measurements

If the header has no `MAGLIM`, `pipeline()` obtains a zero point and selects an
automatic estimator by filter:

- For images identified as V, it keeps the existing
  [`calculate_limiting_magnitude()`](../jpod/photometric_calibration.py#L212)
  sky-Poisson calculation. That calculation uses the background level, gain
  where applicable, exposure time and a 3″ aperture; it expects a rate-based
  zero point.
- For a non-V filter listed in `V_MINUS_FILTER` (currently gSDSS, rSDSS and
  iSDSS), it calls
  `calculate_native_limiting_magnitude()`. This uses the robust per-pixel noise
  already measured by `measure_image()` and a 2×FWHM-diameter aperture, the
  aperture of the header `MAGLIM` (`dept2fwhm`):

\[
N_{\rm pix}=\pi\,\mathrm{FWHM}_{\rm px}^2,\qquad
\sigma_{\rm ap}=\sigma_{\rm sky}\sqrt{N_{\rm pix}},
\]
\[
m_{\rm lim}=ZP-2.5\log_{10}(\mathrm{SNR}\,\sigma_{\rm ap}),\qquad \mathrm{SNR}=5.
\]

Here \(\mathrm{FWHM}_{\rm px}\) is the header FWHM in pixels (`OAJ PRO
FWHMSEXT` for OAJ images); without one the limit is unavailable. The FWHM
measured from stars is not used: on 60 J-VAR rSDSS frames it has a floor near
1.55″ and is 1.5–2.1 times `FWHMSEXT` below 1.4″, which would make the limit
~0.5 mag too bright. The SNR is `NATIVE_LIMIT_SNR` (5), not `--snr`, because the
calibration below is for a 5σ depth. The header zero point must use
the same pixel-value convention as the image. The calculation uses measured
pixel noise and therefore does not separately use `EXPTIME`, `TEXPTIME` or
gain. The square-root scaling assumes independent pixel noise; on resampled
coadds, correlated noise can make it underestimate the aperture noise.

The native-filter result is compared with the predicted V after the configured
filter-colour mixture is applied, with the completeness calibration of a
`MAGLIM` with `MAGLIMAP = 2FWHM`: \(m_{50}=m_{\rm lim}+0.18\) (gSDSS +0.23,
iSDSS +0.12), width 0.18 (`MAGLIM_CALIBRATION["2FWHM"]`). On 60 J-VAR rSDSS frames that have `MAGLIM`
(FWHM 0.81–4.04″), the calculated limit minus `MAGLIM` is −0.038 mag (robust
σ 0.008), with a slope of −0.003 mag/arcsec against FWHM
(`validation/check_native_limit.py`). The 3″ aperture used before drifted by
+0.58 mag/arcsec, like `MAG3ARC`. A header `MAGLIM`, when present, retains
precedence.

If the zero point, image units, or measured noise are unusable—or the filter
has no configured V-filter colour—J-POD reports why and falls back to
`--vlim`. `--header-only` still requires a header `MAGLIM`, since it does not
measure the pixels. The SNR threshold defaults to 5 and can be changed with
`--snr`.

### 1.6 Which functions do what?

| Function | File | Role in this part of the pipeline |
|---|---|---|
| `pipeline()` | [`main.py`](../jpod/main.py#L55) | Orchestrates image loading, candidate lookup and overlap filter, measurements, calibration, limit calculation, and detection. |
| `load_image()` | [`image_geometry.py`](../jpod/image_geometry.py#L77) | Reads the science image/header once, builds WCS, and constructs `ImageInfo`. |
| `resolve_header_metadata()` | [`metadata.py`](../jpod/fits_header/metadata.py) | Applies a header profile and resolves normalized metadata with source/unit information. |
| `_get_observatory_code()` | [`metadata.py`](../jpod/fits_header/metadata.py) | Resolves the MPC observing-site code from normalized site metadata. |
| `measure_image()` | [`image_analysis.py`](../jpod/image_analysis.py#L46) | Estimates background/noise, FWHM, candidate star profiles, and aperture fluxes. |
| `determine_zero_point()` | [`photometric_calibration.py`](../jpod/photometric_calibration.py#L46) | Returns a header zero point or calculates one from V50 matches (only without `MAGLIM`). |
| `calculate_limiting_magnitude()` | [`photometric_calibration.py`](../jpod/photometric_calibration.py#L212) | Turns unit-aware background, gain, exposure, zero point, 3″ aperture and SNR into \(V_{\rm lim}\). |
| `calculate_native_limiting_magnitude()` | [`photometric_calibration.py`](../jpod/photometric_calibration.py) | Turns measured pixel noise, a matching header zero point, the header FWHM (2×FWHM aperture) and SNR into a native-filter limit calibrated like `MAGLIM`. |
| `add_detection_probability()` | [`detection.py`](../jpod/detection.py#L176) | Uses the selected limit (`MAGLIM`, a native-filter limit, or \(V_{\rm lim}\)) to compute magnitude and combined detection probabilities. |

For the detailed operations inside `measure_image()` and the V50 reader/matcher,
see [Appendix A](#appendix-a-photometry-code-walkthrough).

## 2. Build the NEA orbit catalog (`j-pod-catalog`)

[`catalog/neocc.py`](../jpod/catalog/neocc.py) reads one NEOCC OEF2.0
Keplerian file (`.ke1`) per object. The conventions, taken from OrbFit's
`orbit_elements.f90`, which the NEOCC (Aegis) files follow, are:

- `refsys = ECLM J2000`: mean ecliptic and equinox of J2000. The rotation to
  the equator uses the IAU 1976 obliquity 84381.448″, as in OrbFit; the ~20 mas
  ICRF frame bias is neglected.
- `KEP`: heliocentric osculating a [au], e, i, Ω, ω, M [deg]; `MJD … TDT`
  is the epoch in TT.
- `MAG`: H and G (IAU H,G system).
- `LSP nmod ndp nd [fitted]` and `NGR`: non-gravitational model and parameters.
  nmod = 1 means (A/M [m²/t], A2 [1e-10 au/d²]). The covariance has dimension
  nd = 6 + number of fitted parameters.
- `COV`: the nd(nd+1)/2 upper-triangle elements, row by row, in the units of
  the elements as written (au, deg). The reader checks them against the
  `! RMS` comment (√diag) and requires a positive-semidefinite matrix
  (negative eigenvalues are accepted only within 1e-10 of the largest, as
  round-off).

Elements are converted to a heliocentric ecliptic Cartesian state with
μ = k² (Gaussian constant, Sun only, as OrbFit does for KEP). Kepler's
equation is solved by Newton's method after reducing M to (−π, π], from
Danby's starting guess. The covariance
is mapped with P = J P_kep Jᵀ, where the Jacobian J is computed by the
complex-step method (exact to machine precision). Non-gravitational rows and
columns are carried unchanged. Orbits without covariance, and non-grav models
other than a Yarkovsky A2 (radiation pressure A/M, comet A1–A3), are
rejected; see the README for `--skip-unsupported`.

The A2 unit of 1e-10 au/d² is OrbFit's convention. It was checked with
`validation/check_neocc_ngr.py` on NEOCC's `101955_Bennu.ke1` (NGR A2 =
−4.604765e-04 gives −4.605e-14 au/d², the published Bennu value) and
`99942_Apophis.ke1` (−2.900129e-04 gives −2.900e-14 au/d²; JPL solution 220:
−2.901e-14). In both files A2 is a fitted parameter and the covariance is 7×7.

The catalog stores the state, its covariance, H, G, the orbit type, the PHA
flag, A2 and provenance; its metadata hold the source folder, the SHA-256 of
the input files, μ and the frame. Catalogs built from separate downloads can
be joined with `python -m jpod.catalog.merge`: an object in several inputs is
kept once only if its orbit is identical in all of them.

```bash
j-pod-catalog --ke1-dir neocc_ke1/ --out catalog/nea_catalog.parquet --skip-unsupported
python -m jpod.catalog.merge catalog/part_a.parquet catalog/part_b.parquet \
  --out catalog/nea_catalog.parquet
```

## 3. Propagate once to every image epoch (`j-pod-propagate`)

### 3.1 Image index

[`propagator/image_index.py`](../jpod/propagator/image_index.py) reads only
the headers, through `load_image(..., read_data=False)`. It therefore resolves
the exposure start/end, observatory code and WCS footprint (center and
center-to-corner radius) exactly as the per-image pipeline does later. Image
file names must be unique: they key the dataset. Each entry also stores the
file path, size and modification time.

The index is saved as `<out>_images.parquet` as soon as the headers are read,
before any propagation, so a run that stops can be restarted without reading
them again. `--image-index PATH` (instead of `--images`) reuses a saved index.
It is refused, with the list of differences, if it was made with a different
`DATE_OBS` or `TIME_REFERENCE`, if an indexed file is missing
or changed size or modification time, or if a FITS file was added to an
indexed folder.

`update_image_index` (CLI `j-pod-index --images DIR --from OLD --out NEW`)
brings a saved index up to date without reading every header: rows of
unchanged files are copied, new and modified files are read again, and files
no longer in the folder are dropped. The result is identical to a full
re-index (checked on synthetic images with one file added, one modified and one
removed). A changed `DATE_OBS` or `TIME_REFERENCE` still requires indexing
from scratch. The `-obs` fallback is recorded in the index but not checked
there: its effect is the per-image `observatory_code`, which `j-pod` compares
with the code it resolves for each image (Section 4).

```bash
j-pod-index --images /data/jvar/ --out ephemerides/image_index.parquet
j-pod-index --images /data/jvar/ --from ephemerides/image_index.parquet \
  --out ephemerides/image_index_v2.parquet
j-pod-propagate --catalog catalog/nea_catalog.parquet \
  --image-index ephemerides/image_index_v2.parquet \
  --out ephemerides/nea_ephemerides.parquet --workers 8
```

### 3.2 Dynamics (ASSIST)

[`propagator/assist_propagation.py`](../jpod/propagator/assist_propagation.py)
runs one ASSIST simulation per object. IAS15 takes one global timestep, so
batching NEAs would let one close approach slow all of them; the objects are
spread over worker processes instead (a Pebble process pool, `spawn` start
method: each worker loads its own ASSIST ephemerides). Settings in
`config.py`:

- forces: Sun, planets, Moon and Pluto (DE440), 16 massive asteroids
  (SB441-N16), Earth J2–J4, solar J2, GR (EIH, with `ASSIST_GR_EIH_SOURCES = 11`
  bodies, as in ASSIST's Apophis reference test) and non-gravitational terms;
- Yarkovsky: transverse acceleration A2·g(r) with g(r) = (1 au/r)², OrbFit's
  model;
- IAS15 timestep criterion `IAS15_ADAPTIVE_MODE = 2` (Pham, Rein & Spiegel
  2024), set after `assist.Extras()`, which resets it to the original mode 1.
  With mode 1 the steps collapse to ~0.1 s during Earth encounters at
  1e5–3e5 km. Against a reference with a 1000× tighter tolerance, mode 2 is
  accurate to 0.12 km (Ganymed, 9.6 yr) and 0.006 km (synthetic 90,000 km
  encounter).

Each object runs under a wall-clock limit, `OBJECT_TIMEOUT_S` (600 s;
`--object-timeout`). An object still integrating after it (e.g. through an
Earth impact) is stopped, its worker replaced, and the object listed in
`<out>.failed.csv`, as are objects that raise an error or whose worker dies.
Objects slower than `SLOW_OBJECT_S` (60 s) are named in the log;
`validation/diagnose_object.py` shows where such an object spends its steps.

The initial condition is the catalog state rotated to ICRS, plus the
barycentric Sun state from the same DE440 at the epoch converted from TT to
TDB. Six variational particles, one per state component, give the
state-transition matrix Φ. When A2 is fitted, a 7th variational particle with
dA2 = 1 gives the column ∂state/∂A2. ASSIST's non-grav variational equations
include this derivative. The covariance at the exposure start is
P = Φ P₀ Φᵀ (linear propagation, as in the previous REBOUND version). For the
sky ellipse it is computed in square-root form, P_rr = (Φ_r S₀)(Φ_r S₀)ᵀ with
S₀ S₀ᵀ = P₀ from the eigen-decomposition of P₀, so the result is positive
semidefinite by construction. The eigenvalues of recently discovered NEAs span
~14 orders of magnitude; negative ones within 1e-10 of the largest are
round-off and clipped to zero, more negative ones raise an error (the object
fails).

States at all image epochs come from IAS15 dense output
(`integrate_or_interpolate`), integrating backward from the catalog epoch for
earlier images and forward for later ones. ASSIST only prints, and does not
raise, when an interpolation fails, so J-POD checks every step itself.

### 3.3 Coarse cut, sky quantities and V

For each object a vectorized cut keeps the images whose center is within
(image radius + `MARGIN` + 3σ semi-major axis) of the object's start or end
direction. `MARGIN` = 5′ covers the light-time displacement the cut neglects
(|v⊥|/c < 1′). Kept pairs whose 3σ semi-major axis exceeds
`MAX_SMAA_3SIGMA_DEG` (30°) are left out and the object is listed
in `<out>.unconstrained.csv` (number of such pairs and range of their ellipse
sizes): for lost objects the linear ellipse no longer describes where the
object is, and they would otherwise match nearly every image. For the
remaining pairs, `ephemeris.compute_sky_observables` (the same function as
before) gives:

- astrometric ICRS RA/Dec, light-time corrected, without aberration;
- tangent-plane rates;
- the 3σ ellipse (`SMAA_3sigma`, `SMIA_3sigma`, `LOV_PA`) at the exposure
  start;
- the end position.

The observer is the DE440 geocenter plus the observatory's GCRS position from
the MPC code.

The predicted V uses the IAU H,G system with the full Bowell et al. (1989)
phase functions ([`propagator/magnitude.py`](../jpod/propagator/magnitude.py),
identical to `sbpy.photometry.HG`). r and the phase angle use the asteroid at
light-emission time and Δ the light-time-corrected range, the convention of
JPL Horizons quantities 19, 20 and 24. The phase angle is stored beside V
because H,G was fitted for α ≤ 120°.

### 3.4 Outputs

`j-pod-propagate` writes `<out>.parquet` (one row per object-image pair) and
`<out>_images.parquet` (every propagated image). Both carry, as metadata, the
run settings, software versions (J-POD, ASSIST, REBOUND, Astropy, Python),
the command line, the catalog path and its attributes (including the input
checksum), the counts of failed and unconstrained objects, and the runtime.
If any object failed, the command exits with status 1 and `j-pod` refuses the
dataset unless `--allow-incomplete-ephemerides` is given.

## 4. Load the image's candidates

`ephemeris_dataset.EphemerisDataset.table_for_image` returns the image's rows
as the table the rest of the pipeline expects (`RA`, `DEC`, `RA_end`,
`DEC_end`, rates, `V`, `H`, ellipse columns, `class = NEA`, `sub-class` =
NEOCC orbit type). It first checks that the header's exposure start and end
agree with the dataset to 1 ms, and that the image's observatory code is the
one the dataset was propagated for. An image absent from `<dataset>_images.parquet`
is an error; an image present without rows has no candidates, and `pipeline()`
returns without measuring it or writing a table. This step runs right after
`load_image()` (Section 1.1).

## 5. Project onto the image and filter

`add_ellipse_image_angle` converts the propagated ellipse orientation to the
image's pixel-coordinate orientation. `filter_in_image` projects the object's
start and end positions through the FITS WCS and keeps candidates whose
position or 3σ uncertainty ellipse overlaps the image. Positions more than
`FAR_FIELD_RADII` (1.5) image radii from the image centre are projected with
the WCS without its non-linear distortion terms (TPV keeps its linear terms):
the distortion polynomial is fitted over the image only, and astropy cannot
invert a T80Cam TPV solution beyond ~4° (NaN), where objects with large
ellipses can still overlap the image (`validation/check_far_field.py`).
A degenerate ellipse
with a zero minor axis (a needle, for very elongated covariances) has no area
and is never taken to contain the image; it can still overlap it through its
centre or its outline. If no candidate overlaps, `pipeline()` returns without
measuring the image or writing a table.

After the image measurement (Sections 1.3–1.5), the pipeline computes the
trail length from `sky_speed` and the trail duration chosen in Section 1.2
(the profile's preference among `TEXPTIME`, the observation interval and the
exposure-time card). Because speed is in arcseconds per hour, Astropy handles
the conversion to the angular and pixel trail lengths.

The trailing loss follows Jones et al. (2018):
Δm = 1.25 log₁₀(1 + a x² / (1 + b x)), with x = trail length / FWHM and
(a, b) = (0.42, 0) (`TRAILING_LOSS_A`, `TRAILING_LOSS_B` in `jpod/config.py`),
their detection loss for a PSF-like filter. It gives
`V_trailing` = V + Δm. Without a FWHM, the trail ratio, trailing loss and
`V_trailing` are NaN and the unadjusted V is used.

## 6. Compute detection probabilities

`add_detection_probability` combines:

- `P_pos`: probability that the object is inside the image both at the start
  and at the end of the exposure. The position at the start is a 2-D Gaussian
  whose 1σ ellipse is the propagated 3σ ellipse divided by 3; it is integrated
  (bivariate normal CDF) over the rectangle of start positions that keep the
  object inside the image at both times, given its motion in pixels.
- `P_mag`: probability that its apparent magnitude is brighter than the
  limiting magnitude, for a Gaussian of width `--sigmav` around `V_trailing`
  (or V where `V_trailing` is unavailable). Without a header `MAGLIM` the
  limit is the automatic \(V_{\rm lim}\) or `--vlim` (Section 1.5). With
  `MAGLIM`, the limit is `MAGLIM` and the predicted magnitude is first shifted
  by the colour of the image's filter, `V_MINUS_FILTER[FILTER]` in
  `jpod/config.py` (gSDSS, rSDSS, iSDSS; one value per taxonomic complex, and
  `P_mag` is the average weighted by `TAXON_FRACTIONS`). An image
  whose filter is not listed there stops with an error, rather than being
  compared with the wrong colour.
- `P_det`: the product of those two probabilities.

The CLI's `--pmin` threshold marks each row as detectable or not. The
expected number of detections in the image is the sum of `P_det`. Results are
sorted by `P_det` before plotting and saving.

## 7. Plot and save results

With `--savefig`, the pipeline saves candidate and survivor plots, and zoom
plots of the designations in `ZOOM_OBJECTS`, to `<output_dir>/plots/`. It
then writes the compact CSV selection from `OUTPUT_COLUMNS` in
`jpod/config.py` (which includes `G`, `r_helio`, `delta` and `phase_angle`)
to `<output_dir>/tables/<image>_results.csv`. Each row also carries its
image's conditions, for analysis of the detections (`add_image_conditions` in
`jpod/main.py`): `FWHM` (arcsec) and `FWHM [px]`, the FWHM used for the
trailing loss; `exptime`, the header exposure time; `trail_duration`, the
duration used for the trail length; `m_lim`, the limiting magnitude as given
(header `MAGLIM` or the calculated native-filter limit, in the image's
filter, otherwise the V-band limit); `m50`, the corrected limit that `P_mag`
compares with (`m_lim` plus the `MAGLIM_CALIBRATION` offset of its aperture;
a V-band limit is used as is); and `m_lim_source` (`header`, `calculated` or
`V`). The orbit `source` column is not written. Columns with a unit get it in
brackets in the CSV header (for example `V [mag]`, `SMAA_3sigma [arcsec]`).
Other in-memory columns (pixel positions) are omitted from the CSV to keep it
readable.

With `-j/--workers` > 1, images are processed in parallel worker processes.
Each image's terminal report goes to `<output_dir>/logs/<image>.log`; an image
that fails is listed with its error in `<output_dir>/failed_images.csv` while
the others go on, and the command then exits with status 1. The main process
prints progress every 100 images and the expected number of detections over
all images.

With `--header-only`, the run also writes `<output_dir>/skipped_images.csv`
(columns `image`, `missing`): the images whose header lacks the FWHM,
`MAGLIM`, a zero point or a colour for its filter (Section 1.1). The file is
written even when it is empty, so that it always belongs to the last run.

`--image-list FILE` restricts a run to the images named in `FILE`, which must
be in `-d`: one name per line, or a CSV with an `image` column, so that
`skipped_images.csv` and `failed_images.csv` can be passed directly:

```bash
# reprocess the skipped images after inspection, measuring them
j-pod -d /data/jvar/ -e ephemerides/nea_ephemerides.parquet -j 3 \
  --image-list output/skipped_images.csv --vlim 20.36
# rerun the images that failed
j-pod -d /data/jvar/ -e ephemerides/nea_ephemerides.parquet -j 3 --header-only \
  --image-list output/failed_images.csv
```

## 8. Summarize a run (`j-pod-summary`)

[`summarize.py`](../jpod/summarize.py) reads every `<image>_results.csv` of a
run and writes `all_pairs.csv` (every row, with an `image` column and the
image conditions of Section 7; a `source` column in older tables is dropped),
`per_object.csv` and `per_image.csv`. Per NEA it gives the number of images,
the expected number of detections (sum of `P_det`), the largest `P_det`, and
the probability of at least one detection, 1 − ∏(1 − `P_det`), which assumes
that the detections in different images are independent. Per image it gives
the number of overlapping NEAs, the expected detections and the largest
`P_det`. Images without overlapping NEAs have no result table (Section 5) and
do not appear.

`--exclude FILE` leaves out the images listed in the file (one per line, or a
CSV with an `image` column such as `skipped_images.csv`; names with or without
`.fz`/`.fits`), for example the images that were measured instead of read
from the header. `--compare DIR` summarizes a second run over the same images and
writes `comparison_per_object.csv`, the difference in expected detections per
NEA (first run minus second). The command stops if a table lacks `Name` or
`P_det`, or if any `P_det` is missing.

```bash
j-pod-summary --tables output/tables --out summary/
j-pod-summary --tables output/tables --compare output_v2/tables \
  --exclude output/skipped_images.csv --out summary/
```

## 9. Cutouts for visual inspection (`j-pod-cutouts`)

[`cutouts.py`](../jpod/cutouts.py) reads the result tables of a run and, for
every object-image pair (optionally only those with `P_det` ≥ `--pmin`, or the
objects named with `--names`), cuts the region where the object can be during
the exposure. It follows the Rubin EDP2 cutouts (Chow et al. 2026,
arXiv:2612.15651, Sect. 2.1; arXiv:2609.30361, Sect. 2.4), adapted to the
uncertainty ellipse and to single-detector images. All settings are in
`jpod/config.py` and are written to `run_info.json`.

**Geometry.** The pixel positions at the exposure start and end and the
ellipse orientation are recomputed from the image WCS exactly as `j-pod` does
(`add_ellipse_image_angle`, `filter_in_image`); a row that would no longer
overlap its image stops the run. The 3σ ellipse is given at the exposure start
and, as for `P_pos`, translated with the object to the end. The region it
sweeps has the bounding box of the two ellipses: half-widths
\(h_x = \sqrt{a^2\cos^2\theta + b^2\sin^2\theta}\),
\(h_y = \sqrt{a^2\sin^2\theta + b^2\cos^2\theta}\) about the start and end
positions. That box, padded by `CUTOUT_PADDING_ARCSEC` (10″), is the cutout,
widened about its centre to at least `CUTOUT_MIN_SIDE_PX` (600 px, 330″ for
T80Cam; Rubin cuts 600 px = 120″) and clipped to the image extended by
`CUTOUT_MAX_OUTSIDE_PX` (300 px). Sides are odd, so the centre is a pixel
centre. Pixels beyond the image edge are NaN (Rubin rejects such cutouts; here
the ellipse may run past the edge). A box still wider than
`CUTOUT_MAX_SIDE_PX` (3000 px) is not cut and is listed in
`cutouts_skipped.csv`.

**Several images of one night.** Every image whose overlap with the ellipse
made `j-pod` list the pair has its own row, so it gets its own cutout. When
the pairs of one object fall on several images of the same night (the local
date at the observatory, changing at local noon), those images are also
mosaicked, as Rubin mosaics the detectors of a visit: a TAN grid, north up and
east left, at the median pixel scale of the images, sized with the same rules
to hold all the swept ellipses; each image is resampled onto it by bilinear
interpolation (as Rubin's reprojection; `scipy.ndimage.map_coordinates`), and
where images overlap the earliest exposure is shown (different epochs are not
averaged). The FITS `SOURCE` extension gives the source image of each pixel.
Two images whose whole footprints share more than `MOSAIC_MAX_SHARED_FRACTION`
(0.5) of either one are the same field (a repeated exposure, possibly with a
small pointing offset), not neighbouring fields, and never go into the same
mosaic; the test uses the whole footprints because only thin slivers of an
image may fall on the grid. A mosaic of a single image is not made (its 1:1
cutout exists). J-VAR repeats a field several times a night, so most
object-nights give no mosaic; the log prints each candidate night and the
number of mosaics made. Before stitching, each image's sky is subtracted
(`MOSAIC_BACKGROUND = "sky"`: the 3σ-clipped median of its pixels on the grid,
or of the whole image when fewer than `MOSAIC_SKY_MIN_PIXELS` fall there;
recorded as `SKYn` in the FITS header and `sky` in the index), so images with
different sky levels (twilight, 10 s and 40 s exposures) join without a step.
Fluxes are not put on a common photometric scale. Resampling correlates the
noise of neighbouring pixels, so the mosaics' stretch levels are narrower than
those of the single cutouts.

**Orientation of single cutouts.** No resampling: the native pixels are
mirrored and/or turned by multiples of 90°, the combination that brings North
closest to up and East to left at the cutout centre. For T80Cam (East along
+x) this is a mirror of x; the remaining rotation (~0.5°) is in the index
(`north_residual`). The FITS cutout keeps the native orientation and its WCS
(checked to reproduce the predicted position to 1e-6 px).

**PNG, `--stretch rubin` (arXiv:2609.30361 Sect. 2.4).** Pixels are transferred 1:1. The black
and white levels are the range of the values left after iterative rejection
(up to `PNG_STRETCH_MAXITERS` = 5 iterations) of values beyond
±`PNG_STRETCH_SIGMA` = 5σ about the median, in the central box with
`PNG_STRETCH_CENTRAL_FRACTION` = 75% of each side (the paper's "center ∼75%";
whether it means area or side is not stated). They are mapped linearly onto
8-bit grey; an exact vertical row reversal puts North at the top; non-finite
pixels are transparent (alpha 0). When the central box holds fewer than
`PNG_STRETCH_MIN_SAMPLES` finite pixels (a cutout mostly off the image), all
finite pixels are sampled (`stretch_sample = all` in the index).

**Choice of stretch (`--stretch`).** The Rubin levels span about ±5σ around
the sky, so the sky is mid-grey and a source a few σ above it is only light
grey; a viewer such as DS9 usually shows the same FITS with a narrower range.
`--stretch` picks the black and white levels (always linear, pixels 1:1, same
orientation and transparency): `zscale` (default, `PNG_STRETCH_DEFAULT`): DS9's
zscale, ported from SAOImageDS9 (`tksao/frame/fitsdata.C`) with DS9's defaults
(contrast `PNG_ZSCALE_CONTRAST` = 0.25, `PNG_ZSCALE_SAMPLE` = 600 pixels,
`PNG_ZSCALE_LINE` = 120 per row), on the array as written to the FITS file. The
levels are those DS9 shows for that FITS with `scale zscale` (checked against
DS9 8.5 to its printed precision, `validation/check_cutouts.py`). DS9 samples
only ~600 pixels on a grid of FITS rows, so its levels move from frame to frame
by up to ~0.8σ, and astropy's `ZScaleInterval` (1,000 pixels taken along the
flattened array) gives different ones; `percentile`: the central
`PNG_STRETCH_PERCENTILE` = 99.5% of the finite pixels, as DS9's `scale 99.5`;
`rubin`: the recipe above. The method is recorded in the index (`stretch`), in
the PNG text chunks and in `run_info.json`. On a sky of Gaussian noise the
levels are about [−4.6σ, +4.4σ] (rubin), [−3.2σ, +3.1σ] (zscale, median of 20
noise images) and
[−2.8σ, +2.8σ] (percentile): a +3σ pixel is grey 216 of 255 with rubin and
white with the other two. The FITS files are never changed by the stretch.

**Annotated PNG.** The same pixels on a white figure, with a fixed-size N/E
compass (black, outside the image at lower right, drawn in points so its arms
keep their length whatever the cutout's aspect ratio) and, outside the image at
upper right, the legend. `--draw-ellipse` adds the 3σ ellipses at the start
(solid) and end (dashed) of the exposure; `--draw-nominal` marks the ephemeris
positions at start and end with ticks that leave the position itself clear, and
the predicted motion during the exposure as an arrow parallel to the trail,
offset sideways beyond the reach of the ticks. The arrow is drawn only when the
motion is at least `MOTION_ARROW_MIN_PX` (10 px, 5.6" on T80Cam); the legend
gives the motion in arcsec in both cases. Ellipse and ephemeris have
different colours: orange and green (`darkorange`, `limegreen`) on single
cutouts; on mosaics each image has its own pair (`OVERLAY_COLOURS`:
orange/green, magenta/cyan, gold/purple, red/blue, brown/teal), with its
footprint in the ellipse colour.

**Titles.** Single cutouts: object, image, V, P_pos, P_mag, P_det, then the
image conditions: exposure time, seeing (the FWHM j-pod used) and m50 as a V
magnitude, then V + trailing loss = V_trailing, the magnitude P_mag compares
with m50 (the annotated PNG adds the 3σ ellipse size). Mosaics: one line per
image, numbered as in the legend, with its exposure start, P_pos, P_mag, P_det,
the same conditions and V + trailing loss. The trailing loss comes from the
table's `trailing_loss` column (n/a when j-pod had no FWHM); index column
`trailing_loss [mag]`, FITS card `TRLOSS`. The conditions come from the result tables (columns
`exptime`, `FWHM`, `m50`, `m_lim_source`, written by j-pod since 0.7.4; older
tables give "n/a"). j-pod's m50 is in the band of its limit: for a `MAGLIM` or a
calculated limit (the image's filter) the title shows m50 + Σ f_k (V − m)_k,
the V of an object at its 50 % point under the taxonomic colour mixture
(`cutouts.m50_in_v`; within 0.01 mag of the exact 50 % point of P_mag), so it
can be compared directly with the V in the title. The index and the FITS
cards (`EXPT`, `FWHM`, `M50`, `M50V`; with the image number in mosaics) keep
both values. The P_pos of the images
of a mosaic are not summed: they refer to different exposures (epochs and
fields), so their sum is the expected number of those exposures that hold the
object, not a probability, and it can exceed 1.

**Plot PNG** (`_plot.png`). The same pixels and title on RA/Dec axes (ICRS,
decimal degrees), with no ellipse, ephemeris marks, legend or compass. The
axes come from the cutout's WCS carried through the display mirror/turns
(`display_wcs`: CD and CRPIX transformed, TPV kept; checked to 1e-6 px), so
the tick labels are exact even with the ~0.5° residual rotation.

**Outputs** (in `--out`): `<Name>/<image>.fits`, `.png`, `_annotated.png`, `_plot.png`;
`<Name>/mosaic_<night>_<n>.fits`, `.png`, `_annotated.png`, `_plot.png`. `--type` picks
any combination of `png`, `annotated`, `plot` and `fits` (default: all four); the
index columns of files not written are empty. Always written:
`cutouts_index.csv` and `mosaics_index.csv` (one row per cutout or mosaic: box,
covered fraction, orientation, stretch levels, P_pos, P_mag, P_det (per image, `;`-separated, on mosaics), file paths);
`cutouts_skipped.csv`; `run_info.json` (settings, versions, command).

**Several runs in one folder.** `--out` may already hold earlier runs (for
example, one object at a time during an analysis session). Each run has a
`run_id` (its UTC start time, to the microsecond): its rows are appended to the
three CSV files with a `run_id` column, after the rows of earlier runs, which
are written back unchanged; `run_info.json` holds one node per run, keyed by
`run_id`. A folder written before run ids (a single run in `run_info.json`, no
`run_id` column) is converted: its rows get that run's id. An object-image pair
or an object-night mosaic that is already in the folder (made or skipped) is
refused before anything is written, so earlier files and rows are never
overwritten; choose another `--out` to redo them. The
checks on synthetic images are in `validation/check_cutouts.py`
(`python -m pytest validation/check_cutouts.py`).

```bash
j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts \
  --draw-ellipse --draw-nominal
# only the annotated PNGs and the FITS cutouts
j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts \
  --draw-ellipse --draw-nominal --type annotated fits
```

## Appendix A. Photometry code walkthrough

This appendix expands Section 1 into a call-by-call account. File links point
to the relevant functions in the source tree. Read the functions in the
sequence below while following one image through `pipeline()`.

### A.1 From the command line to one FITS file

[`main()`](../jpod/main.py#L368) parses the command-line arguments, chooses
the working directory and loads the ephemeris dataset. `resolve_path()` turns
the selected data and output paths into paths relative to that working
directory (unless they are already absolute). The file selection is either
the explicitly named `--file` or all `*.fits` and `*.fz` files in the selected
input directory. With `-j 1` (the default), `main()` calls
[`pipeline()`](../jpod/main.py#L55) for each file in turn; with more workers,
[`run_parallel()`](../jpod/main.py#L319) runs it in worker processes, each of
which loads the ephemeris dataset once and writes its report to
`<output_dir>/logs/<image>.log`.

When the header has no `MAGLIM` and the image is measured, the
photometry-specific portion of `pipeline()` has three distinct products:

1. `measure_image()` produces image measurements, including a background map,
   FWHM, and measured stars.
2. `determine_zero_point()` produces either a header/catalog zero point or a
   reason it could not do so.
3. If the image filter is recognized as V, `calculate_limiting_magnitude()`
   produces an automatic V limit. For a non-V filter with a configured colour,
   `calculate_native_limiting_magnitude()` can produce a native-filter limit
   from measured pixel noise and a header zero point. Otherwise the configured
   `--vlim` remains the value used downstream.

The image-analysis pass is shared, but the result objects remain conceptually
different: measured pixel/stars data are not themselves a calibration, and a
zero point is not itself a limiting magnitude.

### A.2 Exact work performed by `load_image()`

In [`load_image()`](../jpod/image_geometry.py#L77):

1. `fits.open()` opens the FITS file and selects the image HDU: the primary
   HDU if it has at least two axes; otherwise, among the image extensions
   with at least two axes (including tile-compressed `.fz` images), the one
   with `EXTNAME = 'IMAGE'`, or else the first. A file with no such HDU is an
   error. The code copies that HDU's header and, unless `read_data=False`
   (the image index of `j-pod-propagate`, and `--header-only`), its data;
   an image HDU without data is an error.
2. `NAXIS1` and `NAXIS2` supply width and height.
   [`build_wcs()`](../jpod/image_geometry.py#L56) constructs the pixel-to-sky
   coordinate transform from the FITS WCS cards. It drops the deprecated
   `RADECSYS` from a copy of the header when `RADESYS` is also present
   (WCSLIB uses `RADESYS` anyway) and silences only astropy's `datfix`
   notice; J-POD's times come from the header metadata, never from the WCS.
3. `SkyCoord.from_pixel()` converts the geometric center and the four image
   corners into sky coordinates. The corners are used later to size a sky
   search around the field.
4. `proj_plane_pixel_scales(w.celestial)` estimates the celestial pixel scale;
   the first axis is stored in arcseconds per pixel. The code currently
   treats that as a representative scale for both axes.
5. `load_obscodes_safe()` reads the MPC observatory list, then
   `_get_observatory_code()` resolves the site code.
6. `_get_observation_times()` determines the timestamp, its reference within the
   exposure, and the exposure interval.
7. The loader extracts the supported photometry-related header cards,
   classifies units from `BUNIT` and relevant comments, then returns all of
   this as one `ImageInfo`. `_classify_image_units()` recognizes explicit
   ADU/DN, electrons, and per-second forms. It considers the BUNIT value and
   its FITS comment, selected unit-description cards, and comments that
   explicitly describe image, pixel, or data units. A gain-card comment such
   as “gain in e-/ADU” describes the conversion factor, not necessarily the
   stored image values. If explicit unit metadata is absent, ADU/DN comments
   on `PEDESTAL`, `CBLACK`, or `CWHITE` can identify integrated ADU/DN, with
   gain comments used only as corroborating evidence. Explicit image-unit
   metadata takes precedence over these secondary clues.

The data pixels are not calibrated or rescaled by `load_image()`. Loading
metadata such as a gain does not apply the gain to the pixel array. Unit
classification describes the existing values; it does not transform them.

### A.3 Observatory lookup, one helper level deeper

[`_get_observatory_code()`](../jpod/fits_header/metadata.py) follows a
fixed priority:

1. Try `OBSCODE`, `MPCCODE`, and `OBS-CODE`; accept a code matching three
   digits or one letter followed by two digits.
2. If no direct code is usable, call
   [`find_code()`](../jpod/fits_header/obscodes.py#L127).
3. `find_code()` attempts a location match using longitude and latitude
   keywords; [`site_xyz()`](../jpod/fits_header/obscodes.py#L39) converts a
   geodetic location into the MPC list's Earth-centered representation. If a
   location match is unavailable, the code can compare significant words in
   `TELESCOP`/`OBSERVAT` to site names. Ambiguous name matches at different
   locations are not guessed.
4. If there is no unique list match, use the `--observatory` argument
   (default `OBSERVATORY_FALLBACK`, Z32).

`load_obscodes_safe()` catches missing/unreadable-list errors and reports
them, allowing the direct header code or manual fallback still to be used.
The observatory lookup supports ephemeris calculations; it does not affect
the photometric zero point.

### A.4 Time interpretation, one helper level deeper

[`_get_observation_times()`](../jpod/fits_header/metadata.py) asks
[`get_header_time()`](../jpod/fits_header/metadata.py) to scan
`TIME_KEYWORDS` in order. `get_header_time()` delegates parsing to
[`_read_time()`](../jpod/fits_header/metadata.py) for ISO strings,
Julian dates, or modified Julian dates. A recognized keyword can define a
time as the exposure start, middle, or end. If the keyword does not define
it, [`_meaning_from_comment()`](../jpod/fits_header/metadata.py)
looks for words such as “start”, “mid”, or “end” in the FITS comment. A
`TIME_REFERENCE` configured in `jpod/config.py` overrides this; otherwise an
unclear time is assumed to be the exposure start.

[`get_exposure_time()`](../jpod/fits_header/metadata.py) searches
`EXPTIME`, `EXPOSURE`, and `EXPTIM`, accepting a positive numeric value and
expressing it in seconds. From that duration and the timestamp reference,
`_get_observation_times()` calculates `start_obs` and `end_obs`. Thus a header
timestamp at mid-exposure is not mistakenly treated as the start when the
keyword or comment identifies its meaning.

### A.5 How `measure_image()` creates the background map and stars

The entry point is
[`measure_image()`](../jpod/image_analysis.py#L46). Its significant
intermediate data are:

```text
data -> background map -> residual image -> candidate profiles
     -> selected FWHM -> aperture fluxes and star sky coordinates
```

#### Background and detection-noise estimate

The data array is converted to float. A `valid` mask marks finite pixels.
Non-finite pixels are replaced by the median only in the temporary array
passed to Photutils; the mask prevents them from being treated as real pixels.
`Background2D` estimates a local background in boxes no larger than 50 pixels
on each axis, applies a 3-by-3 filter, and uses `MedianBackground`.

The residual is `safe_data - background`. The program computes a scaled MAD
from finite residual pixels:

\[
\mathrm{noise}_{\rm detect}
=1.4826\,\mathrm{median}(|r-\mathrm{median}(r)|).
\]

This is a robust estimate used for detecting and qualifying stars. Later, the
sky-only limit uses the background-map level and a Poisson model instead;
these two quantities must not be conflated.

#### Candidate detection and profile measurements

`maximum_filter()` with a 9-by-9 footprint identifies local residual maxima.
Only peaks greater than five times `noise_detect` remain, and at most the 200
brightest candidates are examined. Each candidate must be far enough from the
image edge to fit an 11-by-11 cutout.

For each cutout:

- Saturation is checked against `SATURATE`/`SATLEVEL` if one was found.
- Positive residual values are used as moment weights to estimate a
  subpixel centroid. Negative residual values are excluded from centroid
  weights but remain part of the later flux sum.
- The code measures how those weighted pixels spread around the centroid in
  the horizontal and vertical directions. It stores that information in a
  symmetric 2-by-2 covariance matrix:
  \(\begin{bmatrix}\mathrm{spread}_x^2 & \mathrm{tilt}\\
  \mathrm{tilt} & \mathrm{spread}_y^2\end{bmatrix}\).
  The diagonal entries describe spread along the image's x and y axes; the
  off-diagonal entries describe whether the profile is tilted (whether
  pixels displaced in x also tend to be displaced in y). The matrix's
  eigenvectors point along the profile's two principal directions, and its
  eigenvalues are the variances along those directions. Their square roots
  are therefore Gaussian-equivalent widths, in pixels, along the minor and
  major axes. They are standard-deviation-like widths, not full edge-to-edge
  diameters. The code combines them with a geometric mean and converts that
  result to FWHM using the Gaussian conversion factor below. This is a
  moment-based approximation, not a fit of a full two-dimensional star
  profile.
- Profiles with an axis ratio above 1.3 are rejected as too elongated.
- A geometric-mean width is converted to FWHM using
  \(2\sqrt{2\ln 2}\approx2.35482\), the Gaussian standard-deviation-to-FWHM
  factor.
- An approximate profile SNR must be at least 20.
- If no saturation threshold was supplied, a flat-topped 3-by-3 core is
  rejected as a possible clipped source.

These are pragmatic star-selection rules, not a full PSF fit. Each threshold
can affect which stars contribute to FWHM and calibration.

#### Blend rejection and FWHM selection

`_reject_blended_profiles()` computes pairwise distances and rejects a
profile if another detected profile is within twice the larger of their
individual profile widths. This avoids obviously overlapping stars whose
widths and aperture sums could be contaminated.

`_robust_median_fwhm()` computes a median profile width and applies up to
three rounds of 3-scaled-MAD rejection. Its median is then compared with the
header FWHM by `_select_fwhm()`:

- no header value: use the measured median;
- valid positive header value within a factor of two: use the header value;
- header value more than 2x or less than 0.5x the measured value: print a
  note and use the measured median.

There is a special fallback. If no usable profiles are found, or the residual
scatter cannot support detection, `_measurements_without_stars()` uses a
valid positive header FWHM when present. Without one it returns
`fwhm_pixels=None`, while preserving the background and detection-noise
measurements, so later pipeline stages can use their documented fallbacks
instead of stopping.

#### Aperture flux and star records

For every remaining profile, the code puts a circular aperture at its
subpixel centroid. Its radius is the selected FWHM. It sums residual values
for valid pixels whose centers fall inside that circle:

\[
F_{\rm aperture} =
\sum_{(x,y)\ {\rm inside\ aperture}}
(I_{x,y}-B_{x,y}).
\]

The sum must be finite and positive, and the aperture must fit inside the
image. `SkyCoord.from_pixel()` maps the centroid through the WCS to RA and
Dec. The resulting `ImageStar` carries x/y, aperture flux, peak residual,
individual profile FWHM, RA, and Dec. Stars are sorted by flux, and at most
the brightest 50 are returned in `ImageMeasurements`.

### A.6 Catalog calibration details

[`determine_zero_point()`](../jpod/photometric_calibration.py#L46) (called
only when the header has no `MAGLIM`) first checks the parsed header
zero-point values. It returns immediately for `ZP`,
then `MAGZERO`, then `PHOTZP`, if present. Therefore it does not open ASTAP
files when any of these header values is accepted.

When there is no header value,
[`is_v_filter()`](../jpod/photometric_calibration.py#L307) checks whether
`FILTER` names one of the currently accepted V forms. It then verifies
exposure duration, celestial WCS, measurement data, catalog directory, and at
least five candidate image stars. Catalog directory resolution is performed
by [`resolve_v50_catalog_dir()`](../jpod/config.py#L141): prefer the `astap/`
folder beside the installed/source package; if absent, try `astap/` in the
selected work directory.

The cell-selection and binary-decoding steps are:

1. [`_catalog_files_for_stars()`](../jpod/photometric_calibration.py#L315)
   converts a pixel matching radius to an angular radius with the image pixel
   scale. The radius is the larger of 2 pixels and the selected FWHM. Around
   each image-star coordinate it probes the coordinate itself and eight
   directions at that radius. If, for example, these probes touch four
   distinct sky cells, those four cell files are selected (duplicate cells
   are only selected once). This finds likely cells without opening all 1,476.
2. [`_cell_for_coordinate()`](../jpod/photometric_calibration.py#L339)
   computes ASTAP's one-based declination ring and right-ascension cell. The
   filenames have the form `v50_<ring><cell>.1476`.
3. [`_read_v50_files()`](../jpod/photometric_calibration.py#L366) reads each
   selected file as bytes. It skips the 110-byte file prefix, then decodes
   **all star records in each selected cell file**, not just records already
   known to lie inside the image. Six-byte records are interpreted in order:
   special marker records provide a magnitude group and high declination
   bits; following star records encode RA and the remaining declination
   bits. The decoder returns numeric arrays in degrees and Johnson V
   magnitudes. Malformed or unreadable cells produce warnings and are skipped.
4. `SkyCoord` creates coordinates for the decoded stars;
   `image_info.wcs.world_to_pixel()` projects their positions onto the image.
   The code then discards projected positions outside the image plus a
   matching-radius border. So, for the four-file example, it decodes all
   records in those four files, but only nearby projected catalog stars go
   forward to matching.
5. [`_match_stars()`](../jpod/photometric_calibration.py#L419) uses a KD-tree
   to find, for each projected catalog star, its nearest detected image star.
   A pair is a candidate only if the two positions are within the pixel
   radius. Candidates are sorted from smallest separation to largest; the
   code accepts a candidate only if neither star has already been used.
   For example, if two catalog stars both point to the same image detection,
   the closer pair is kept and the other catalog star is left unmatched. This
   prevents duplicate assignments, though this greedy rule is not guaranteed
   to find the globally best set of pairs in crowded fields.
6. The code calculates one rate zero point per pair. It removes values more
   than three scaled MADs from the median (when the MAD is nonzero), requires
   at least five remaining values, and returns their median plus their scaled
   MAD scatter.

The algorithm is fast because it limits both the number of measured image
stars and the number of catalog cells. Its accuracy still depends on correct
WCS, usable star profiles, valid catalog magnitudes, filter agreement, and
the aperture/flux convention.

### A.7 Turning image measurements into limits

For V images, [`calculate_limiting_magnitude()`](../jpod/photometric_calibration.py#L212)
continues to use the sky-Poisson model described in Section 1.5, including its
rate-based zero-point convention.

For supported non-V filters, `calculate_native_limiting_magnitude()` uses
`measurements.noise`, the robust MAD estimate of the background-subtracted
pixel values produced by `measure_image()`. With the header FWHM
\(\mathrm{FWHM}_{\rm px}\) [pixels], the 2×FWHM aperture area and aperture
noise are \(N_{\rm pix}=\pi\,\mathrm{FWHM}_{\rm px}^2\) and
\(\sigma_{\rm ap}=\sigma_{\rm sky}\sqrt{N_{\rm pix}}\). The native-filter
limit is \(ZP-2.5\log_{10}(\mathrm{SNR}\,\sigma_{\rm ap})\). This requires
the header zero point to match the image pixel-value convention; the code
does not normalize the measured noise using either exposure-time card. It
requires recognized image units, positive finite pixel noise and a header
FWHM, but not a gain or an exposure time.

The estimator assumes independent pixel noise. It may underestimate the
aperture noise in a resampled coadd with correlated pixels; direct
blank-aperture measurements would be needed to measure that effect. It makes
no aperture correction; the 50%-completeness offset and width come from
`MAGLIM_CALIBRATION["2FWHM"]`, which was derived for single frames.

`pipeline()` passes the resulting native-filter limit to
[`add_detection_probability()`](../jpod/detection.py#L176), which applies the
configured V-filter colours and the `MAGLIM_CALIBRATION["2FWHM"]`
\(m_{50}\) offset and width, as for a header `MAGLIM`. A header `MAGLIM`, when present, takes
precedence and continues to use its `MAGLIMAP` calibration. If no applicable
automatic limit can be calculated, `--vlim` remains the fallback.
