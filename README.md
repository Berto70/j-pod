# J-POD

J-POD (version 0.7.4, branch `dev_gb_nea`) estimates, for each near-Earth
asteroid (NEA) predicted to lie in an astronomical FITS image, the probability
that it is detectable in that image. It runs in three stages, followed by an
optional summary:

1. `j-pod-catalog`: read the NEOCC Keplerian orbit files (`.ke1`, one per
   NEA) and convert each orbit and its covariance to a heliocentric Cartesian
   state.
2. `j-pod-propagate`: propagate every NEA **once** with ASSIST (REBOUND +
   JPL DE440/SB441-N16) to the start and end of every image exposure. The state
   covariance is propagated linearly with the variational equations. The
   output is one dataset of object-image pairs, after a coarse cone cut, with
   astrometric positions, rates, 3σ sky ellipses and the predicted V (H,G
   model).
3. `j-pod`: for each image, read the image's candidates from the dataset and
   keep those whose position or 3σ ellipse overlaps the image. Only if some
   remain, measure the background, FWHM and limiting magnitude (or, with
   `--header-only`, take the FWHM and `MAGLIM` from the header), and compute
   the positional probability (`P_pos`), the magnitude probability (`P_mag`)
   and their product (`P_det`). Images can be processed in parallel
   (`-j/--workers`). No online service (SkyBoT, MPC, JPL Horizons) is used.
4. `j-pod-summary` (optional): combine the per-image result tables into
   per-pair, per-object and per-image totals, and optionally compare two runs.
5. `j-pod-cutouts` (optional): for manual inspection, cut from each image the
   region where each NEA can be (its 3σ ellipse swept over the exposure, at
   least 600×600 px), mosaic the images of one night that an ellipse spans, and
   render FITS cutouts and PNGs (Rubin EDP2 approach, arXiv:2609.30361
   Sect. 2.4; PNG levels by zscale as in DS9, or Rubin's, with --stretch).

The pipeline is intended for observation planning and survey-level
recoverability studies; its primary targets are J-PLUS and J-VAR (T80Cam)
images, but generic FITS images are also supported. The detailed processing
sequence is described in the [pipeline guide](./docs/pipeline_guide.md); the
photometric model is described in the
[limiting-magnitude guide](./docs/limiting_magnitude_guide.md).

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Berto70/j-pod.git
cd j-pod
```

### 2. Install the package

Install in editable mode, preferably inside a virtual environment, so that
source changes take effect without reinstalling:

```bash
pip install -e .
```

J-POD requires Python ≥ 3.10. The runtime dependencies (Astropy, NumPy,
SciPy, Matplotlib, Photutils, pandas/pyarrow, REBOUND 4, ASSIST 1.2.3 and
Pebble) are installed automatically. The JPL kernels are downloaded separately
(next section). The validation scripts need `pip install -e ".[validation]"`
(astroquery, sbpy).

### 3. Verify the installation

```bash
j-pod --version
j-pod --help
```

### 4. Install the ASTAP V50 photometric catalog (optional)

The V50 catalog provides Johnson-V magnitudes and is used only to derive a
photometric zero point for V-band images whose header contains neither a
limiting magnitude (`MAGLIM`) nor a usable zero point (`ZP`, `MAGZERO`,
`PHOTZP`). The ASTAP D50 database is an astrometric catalog and is **not** a
substitute for V50.

Download V50 from the [ASTAP download page](https://www.hnsky.org/astap.htm#index)
(V50 photometry star database). The page also links to a
[zipped archive](https://drive.google.com/file/d/13UnLqhp3GHfxrqmQ_BpnLB9CXL8VVrwX/view?usp=sharing).
Place the sky-cell files (`v50_<ring><cell>.1476`) in an `astap/` directory at
the repository root, beside `jpod/`. If that directory does not exist, J-POD
looks for `astap/` in the working directory. The catalog is excluded from
version control and must be installed separately on each machine.

Without V50 the pipeline still runs; for images that would require catalog
calibration, the user-supplied `--vlim` is used instead.

### 5. Update the package

From the repository root, with no uncommitted local changes:

```bash
git pull
pip install -e .
```

## JPL kernels (required)

ASSIST needs the DE440 planetary ephemeris (114 MB) and the SB441-N16 kernel of
16 massive asteroids (616 MB). Put both in `jpod/propagator/` (ignored by git),
or pass `--planets PATH` / `--asteroids PATH` to `j-pod-propagate`. `curl -C -`
resumes an interrupted download:

```bash
curl -L -C - https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440.bsp \
  -o jpod/propagator/de440.bsp
curl -L -C - https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp \
  -o jpod/propagator/sb441-n16.bsp
```

ASSIST also accepts the JPL binary `linux_p1550p2650.440` instead of `de440.bsp`.
If `de440.bsp` is absent but the optional `naif-de440` package is installed,
its copy is used.

## Usage

### Working directory layout

J-POD resolves all relative paths against a working directory: the current
directory by default, or the directory given with `-w/--workdir`.

| Path (relative to the working directory) | Content |
|---|---|
| `data/` | Input images (`*.fits` and `*.fz`), unless `-d/--dir` is given |
| `output/tables/` | One `<image>_results.csv` per image with at least one overlapping NEA |
| `output/plots/` | Plots, written only with `--savefig` |
| `output/logs/` | One `<image>.log` per image (terminal report), only with `-j/--workers` > 1 |
| `output/failed_images.csv` | Images that raised an error, only with `-j/--workers` > 1 |
| `output/skipped_images.csv` | Images skipped by `--header-only` (incomplete header), with what is missing |

The output directories are created when needed. An image with no NEA
overlapping it writes no result table. The CSV column names carry their unit
in brackets (for example `V [mag]`, `SMAA_3sigma [arcsec]`).

### Workflow

Paths below are examples: `neocc_ke1/` holds the `.ke1` files, `/data/jvar/`
the FITS images.

```bash
# 1. Orbit catalog from the NEOCC .ke1 files (one file per NEA). Without
#    --skip-unsupported the build stops on the first unusable file and lists all.
j-pod-catalog --ke1-dir neocc_ke1/ --out catalog/nea_catalog.parquet --skip-unsupported

#    downloads split over several folders: one catalog per folder, then merge
j-pod-catalog --ke1-dir neocc_ke1_a/ --out catalog/part_a.parquet --skip-unsupported
j-pod-catalog --ke1-dir neocc_ke1_b/ --out catalog/part_b.parquet --skip-unsupported
python -m jpod.catalog.merge catalog/part_a.parquet catalog/part_b.parquet \
  --out catalog/nea_catalog.parquet

# 2. Image index: exposure times, observatory and footprint of every image,
#    from the headers only (~16 min for ~7000 T80Cam images). Reusable.
j-pod-index --images /data/jvar/ --out ephemerides/image_index.parquet

#    after adding, removing or replacing images: read only what changed
j-pod-index --images /data/jvar/ --from ephemerides/image_index.parquet \
  --out ephemerides/image_index_v2.parquet

# 3. Propagate all NEAs once to all image epochs (~1 s of CPU per object)
j-pod-propagate --catalog catalog/nea_catalog.parquet \
  --image-index ephemerides/image_index.parquet \
  --out ephemerides/nea_ephemerides.parquet --workers 8

#    or index and propagate in one command (the index is then saved as
#    ephemerides/nea_ephemerides_images.parquet)
j-pod-propagate --catalog catalog/nea_catalog.parquet --images /data/jvar/ \
  --out ephemerides/nea_ephemerides.parquet --workers 8

# 4. Detection probabilities, image by image
#    all images, FWHM and MAGLIM from the header (no pixels read); images with an
#    incomplete header are skipped and listed in output/skipped_images.csv
j-pod -d /data/jvar/ -e ephemerides/nea_ephemerides.parquet -j 3 --header-only

#    one image, with plots and the table printed
j-pod -d /data/jvar/ -e ephemerides/nea_ephemerides.parquet -f image.fz \
  --savefig --printtable

#    the skipped images, after inspecting them: measured, with --vlim where MAGLIM
#    is missing (or add --header-only once their headers are complete)
j-pod -d /data/jvar/ -e ephemerides/nea_ephemerides.parquet -j 3 \
  --image-list output/skipped_images.csv --vlim 20.36

# 5. Totals over all images (optional)
j-pod-summary --tables output/tables --out summary/

# 6. Cutouts, mosaics and PNGs for manual inspection (optional), with the 3-sigma
#    ellipses and the ephemeris positions drawn on the annotated PNGs
j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts \
  --draw-ellipse --draw-nominal
#    only pairs with P_det >= 0.1, or only some objects
j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts_p01 --pmin 0.1
j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts_sel \
  --names 2020UL3 2001QY177 --draw-ellipse
#    PNG levels as in DS9: --stretch zscale (default), percentile (99.5%) or rubin (+-5 sigma)
#    only some output types: any of png, annotated, plot (RA/Dec axes, no overlays), fits
#    (default: all four)
j-pod-cutouts --tables output/tables -d /data/jvar/ --out output/cutouts_png \
  --draw-ellipse --draw-nominal --type annotated
```

### Running on headers only, without downloading the images

Everything that steps 2-5 read with `--header-only` is in the first ~46 KB of a
T80Cam `.fz` file (~70-100 MB). `jpod/helpers/fetch_jvar_headers.py` reads the
download stream only up to the end of the image header, closes the connection
and saves those bytes under the real file name; j-pod-index, j-pod-propagate and
`j-pod --header-only` read such a file like the full image. With `--calibration`
it also writes MAGLIM, ZP, ... as `edit_jvar_header.py` does (which cannot edit a
header-only file in place). Full files are then fetched only for the images
with an overlapping object, for `--savefig`, full mode or j-pod-cutouts:

```bash
# headers of every image: the archive's reduced-image search (CSV export), or a
# .txt with one download link per line (the list given to wget -i)
python -m jpod.helpers.fetch_jvar_headers --list reduced_images_search.csv \
  --out /data/jvar_headers/ --user <user> --ask-password \
  --calibration jvar_t80cam_calibrated_images.csv
j-pod-propagate --catalog catalog/nea_catalog.parquet --images /data/jvar_headers/ \
  --out ephemerides/nea_ephemerides.parquet --workers 8
j-pod -d /data/jvar_headers/ -e ephemerides/nea_ephemerides.parquet -j 4 --header-only
# full files, same names, only for the images that got a result table
python -m jpod.helpers.fetch_jvar_headers --list output/tables \
  --names-from reduced_images_search.csv --out /data/jvar/ --full \
  --user <user> --ask-password --calibration jvar_t80cam_calibrated_images.csv
```

Files are named as the server names them (as `wget --content-disposition`).
The password can also be given in `$JPOD_ARCHIVE_PASSWORD`;
`--no-check-certificate` works as in wget. The default `--url` is the J-VAR DR1
reduced-image link, `.../jvar-dr1/reduced/get_fits?id={Rc_id}`.
`--url` is a Python format string: `{name}` is the image name without extension
and every column of the CSV row is available (`{Rc_id}`, `{Name}`, ...).
The script asks for the first 512 KB only (HTTP Range); a server that ignores
this streams the file until the connection is closed after the header. The
search CSV's `Observation_Date` is rounded to the second, so it cannot replace
the header's `DATE-OBS` (j-pod checks exposure times to 1 ms).

### Comparing aperture flux on moving-object cutouts

After generating native-pixel FITS cutouts and the trailing-object comparison
table, the exploratory aperture analysis compares a circular aperture with a
trail-following capsule aperture. Both use a radius equal to the FWHM; the
circular aperture matches J-POD's stellar photometry aperture. The reported
magnitude difference is an aperture-flux-loss proxy, not a direct measurement
of detection completeness, and should be interpreted alongside the aperture
gallery and local-noise uncertainties. The reported errors are approximate:
they include empirical local pixel noise and source Poisson noise where units
permit, but not correlated-pixel noise, uncertainty in the local sky estimate,
or aperture/FWHM systematics.

From the repository root, run:

```bash
python -m jpod.compare_trailing_apertures
```

By default this analyses the six reviewed objects in
`output/trailing_review/` and writes a CSV and two diagnostic PNGs under
`output/trailing_review/aperture_comparison/`. Use `--input-dir`,
`--output-dir` or `--objects` to select other inputs or output locations.

To fit the Jones form to the positive-flux aperture measurements, treating
each object as one data point, run:

```bash
python -m jpod.fit_trailing_loss
```

The fit uses the median measured aperture loss per object and evaluates the
model at that object's individual trail/FWHM values before aggregating its
predictions. It writes the fitted parameters, comparison with the three
reference laws, object-level data, leave-one-object-out sensitivity and a plot
to `output/trailing_review/aperture_comparison/model_fit/`. With only five
independent objects, these outputs are exploratory; leave-one-out changes are
shown instead of presenting narrow formal confidence intervals. The plot shows
individual exposures with approximate photometric errors and highlights the
per-object medians used by the fit; the error estimates omit correlated-pixel,
local-sky and aperture/FWHM systematics.

### Comparing a J-POD prediction with JPL Horizons

For the 1999RB32 exposure, compare J-POD and topocentric JPL Horizons positions
at the exposure start and end, and overlay both tracks on the native-pixel
cutout:

```bash
python -m jpod.compare_object_ephemerides
```

The script queries the Horizons API directly (no `astroquery` installation
needed) for the configured MPC site, default `Z32`. It saves endpoint
separations and pixel offsets in
`output/trailing_review/jpl_1999RB32/ephemeris_comparison.csv`, the query and
JPL orbit-solution header in `horizons_query.json`, and the image overlay in
`ephemeris_overlay.png`. The default 1-arcsecond coincidence tolerance can be
changed with `--tolerance-arcsec`.


Propagation and detection over thousands of images take tens of minutes
(on the J-VAR set: ~35 min to propagate ~35,000 NEAs, ~27 min of detection
with `-j 3 --header-only`). Run them so that they survive a closed terminal,
and follow the log:

```bash
nohup j-pod-propagate --catalog catalog/nea_catalog.parquet \
  --image-index ephemerides/image_index.parquet \
  --out ephemerides/nea_ephemerides.parquet --workers 8 > propagate.log 2>&1 &
tail -f propagate.log
```

`tmux` or `screen` work as well. Measuring full images (without
`--header-only`) needs ~5.5 GB of memory per worker: keep `-j` at most
(free RAM in GB) / 6.

Quick checks of the outputs:

```bash
# number of indexed images, and the time range they cover
python -c "import pandas as pd; i = pd.read_parquet('ephemerides/image_index.parquet'); \
print(len(i), 'images', i['start_utc'].min(), '->', i['start_utc'].max())"
# object-image pairs in the dataset, and the run metadata
python -c "import pandas as pd; d = pd.read_parquet('ephemerides/nea_ephemerides.parquet'); \
print(len(d), 'pairs,', d['designation'].nunique(), 'NEAs'); print(d.attrs['n_failed'], 'failed')"
# images skipped by --header-only, by missing keyword
python -c "import pandas as pd; print(pd.read_csv('output/skipped_images.csv')['missing'].value_counts())"
```

`j-pod-catalog` stops if a file has no covariance or uses a non-gravitational
model other than Yarkovsky A2 (for example radiation pressure A/M), listing every
such file. With `--skip-unsupported` these files are left out and listed in
`<out>.rejected.csv`. The A2 unit of NEOCC files (1e-10 au/d², OrbFit's
convention) was checked on `101955_Bennu.ke1` and `99942_Apophis.ke1` with
`validation/check_neocc_ngr.py` (A2 = −4.605e-14 and −2.900e-14 au/d², the
published values); rerun that script if the NEOCC format changes:

```bash
python validation/check_neocc_ngr.py neocc_ke1/99942_Apophis.ke1 neocc_ke1/101955_Bennu.ke1
```

Catalogs built from separate NEOCC downloads are joined with
`python -m jpod.catalog.merge` (step 1 above). An object present in several inputs is kept once if its orbit is identical in all
of them; if the orbits differ (e.g. downloads at different epochs), the merge
stops and lists them.

Settings in `jpod/config.py` that protect long propagation runs:

- `MAX_SMAA_3SIGMA_DEG` (30°): object-image pairs whose 3σ
  semi-major axis is larger are left out and listed in `<out>.unconstrained.csv`
  (designation, number of pairs, ellipse size range). For lost objects the
  linear ellipse spans tens to thousands of degrees and no longer says where
  the object is; without this cut they would match nearly every image.
- `OBJECT_TIMEOUT_S` (600 s; `--object-timeout`): an object still integrating
  after this is stopped, its worker replaced, and the object listed in
  `<out>.failed.csv`. Objects slower than `SLOW_OBJECT_S` (60 s) are named in
  the log.
- `IAS15_ADAPTIVE_MODE` (2): IAS15 timestep criterion. `assist.Extras()` resets
  it to the original criterion (mode 1), whose steps collapse to ~0.1 s during
  close Earth encounters; mode 2 (Pham, Rein & Spiegel 2024) completes those
  objects in seconds. `validation/diagnose_object.py` shows where a slow
  object spends its steps.

#### Image index

`j-pod-propagate --images` saves the index (`<out>_images.parquet`) as soon as
the headers are read, so a run that stops can be restarted with
`--image-index` without reading them again; any saved index, from
`j-pod-index` or from an earlier propagation, can be passed there. It is
refused if any image was added, removed or modified (size or modification
time), or if `DATE_OBS` or `TIME_REFERENCE` changed.

`j-pod-index --from OLD` updates a saved index: only the new and modified
headers are read, and images no longer in the folder are dropped (the three
lists are printed). If `DATE_OBS` or `TIME_REFERENCE` changed, it refuses
`--from`: index from scratch (without `--from`). After any change to the image
set the ephemeris dataset must be propagated again, since `j-pod` only finds
images that are in it.

`j-pod-propagate` writes `<out>.parquet` (object-image pairs) and
`<out>_images.parquet` (every propagated image with its exposure interval,
observatory code and footprint). Both carry the run settings, software
versions and catalog checksum as metadata. Rerun it whenever the image set, the
catalog or `DATE_OBS`/`TIME_REFERENCE` in `jpod/config.py` change: `j-pod`
checks that each image's exposure times agree with the dataset to 1 ms and that
its observatory code is the one propagated. If any
object fails to propagate, the failures are listed in `<out>.failed.csv`, the
command exits with status 1, and `j-pod` refuses the dataset unless
`--allow-incomplete-ephemerides` is given.

### Command-line options

| Option | Default | Description |
|---|---|---|
| `-w`, `--workdir` | current directory | Working directory used to resolve relative paths |
| `-d`, `--dir` | `<workdir>/data` | Directory containing the input images |
| `-f`, `--file` | all images in `--dir` | Single image to process (relative to `--dir`) |
| `--image-list` | | Process only the images named in this file (one per line, or a CSV with an `image` column such as `skipped_images.csv`); they must be in `--dir` |
| `--output_dir` | `<workdir>/output` | Output directory |
| `-j`, `--workers` | 1 | Images processed in parallel. A measured full T80Cam image needs ~5.5 GB of memory: use at most (free RAM in GB) / 6, unless `--header-only` |
| `--header-only` | off | Take the FWHM and the limiting magnitude from the header (FWHM card and `MAGLIM`) without reading or measuring the pixels. Images whose header lacks a usable FWHM, `MAGLIM`, a zero point (`ZP`, `MAGZERO` or `PHOTZP`) or a `V_MINUS_FILTER` colour for its filter are skipped and listed, with what is missing, in `<output_dir>/skipped_images.csv`. Pixels are still read for `--savefig` |
| `-obs`, `--observatory` | Z32 | Fallback MPC observatory code, used only if neither the header nor the site lookup yields one (`OBSERVATORY_FALLBACK` in `jpod/config.py`, shared with `j-pod-index` and `j-pod-propagate`) |
| `-e`, `--ephemerides` | (required) | Ephemeris dataset from `j-pod-propagate` |
| `--allow-incomplete-ephemerides` | off | Accept a dataset in which some objects failed to propagate |
| `--vlim` | 21.5 | Fallback limiting magnitude (V) used when no header `MAGLIM` or automatic estimate is available |
| `--snr` | – | Deprecated and ignored: the automatic limit is always 5σ in a 2×FWHM-diameter aperture |
| `--sigmav` | 0.5 | Standard deviation (mag) of the predicted asteroid magnitude, the same for every pair; or `model` to compute it per pair from the H error, the G error at the pair's phase angle, the lightcurve amplitude and (with `MAGLIM`) the colour spread (`SIGMA_H_MAG`, `SIGMA_G`, `LIGHTCURVE_AMPLITUDE_MAG`, `LIGHTCURVE_PHASE_SLOPE_PER_DEG`, `SIGMA_V_MINUS_FILTER` in `jpod/config.py`). The value used is written in the `sigma_V` column |
| `--pmin` | 0.05 | `P_det` threshold that defines the `detectable` flag |
| `--magnify` | 1.0 | Scale factor for the uncertainty ellipses drawn in the plots |
| `--savefig` | off | Save field, survivor and zoom plots as PNG files |
| `--printtable` | off | Print the saved result columns to the terminal |
| `-V`, `--version` | | Print the version and exit |

`DATE_OBS` and `TIME_REFERENCE` (to override the observation time or its
meaning within the exposure), `ZOOM_OBJECTS` (packed designations shown in
the zoom plot), the coarse-cut margin, the output columns, the ASSIST force
model, IAS15 mode, ephemeris paths and non-gravitational g(r), the V − m colour
per filter and taxonomic complex (`V_MINUS_FILTER`, `TAXON_FRACTIONS`) and the trailing-loss coefficients are set in
`jpod/config.py`.

### Limiting magnitude

The limiting magnitude used for `P_mag` is selected in this order:

1. a header `MAGLIM` card, compared with the predicted asteroid magnitude
   after the colour offset of the image's filter. The spectral type is
   unknown, so `P_mag` is averaged over the taxonomic complexes:
   P_mag = Σ_k f_k · P_mag(m = V − c_k), with the colours c_k in
   `V_MINUS_FILTER` (S, C, other: gSDSS −0.37, −0.27, −0.30; rSDSS 0.265, 0.19,
   0.21; iSDSS 0.445, 0.30, 0.34 mag) and the fractions
   f_k of known NEOs in `TAXON_FRACTIONS` (S 0.66, C 0.23, other 0.11); with `--header-only`
   the image pixels are then not measured at all (images whose header lacks
   the FWHM, `MAGLIM` or a zero point are skipped and listed);
   `MAGLIM` is a 5σ noise depth, not a completeness. Its aperture is named by
   the `MAGLIMAP` card, and `MAGLIM_CALIBRATION` in `jpod/config.py` turns it
   into a 50% completeness magnitude and a logistic width:
   P_mag = Φ((MAGLIM + offset − m) / √((1.702·width)² + σ_V²)).
   For J-VAR, `jpod/helpers/edit_jvar_header.py` writes the 2×FWHM depth
   (`dept2fwhm`) to `MAGLIM`, `MAGLIMAP = 2FWHM` and the 3″ depth to `MAG3ARC`;
   "2FWHM" uses offset +0.18 mag and width 0.18 mag for single frames:
   CEFCA's injection completeness (M50S, KS) of J-PLUS DR4 rSDSS coadds
   (M50S − depth = −0.16), corrected by +0.34 mag because the coadd depths
   are too optimistic compared with their own frames (see the comments at
   `MAGLIM_CALIBRATION`). gSDSS uses +0.23 and iSDSS +0.12: their own
   M50S − depth (−0.13, −0.22), corrected by +0.36 and +0.34 mag. Use `--sigmav model` for a per-pair σ_V calibrated on
   Morate's detections (`SIGMA_H_MAG` 0.17, `SIGMA_G` 0.05). A `MAGLIM`
   without `MAGLIMAP` (written by an older version of the script: the 3″
   depth, which drifts by ~1 mag with seeing) stops the image, or is skipped
   with `--header-only`;
2. for a filter listed in `V_MINUS_FILTER` (currently gSDSS, rSDSS, iSDSS and V; V has zero
   colour and, for V images, the zero point may also come from V50), a limit
   calculated like `dept2fwhm`: 5σ of the measured pixel noise in a
   2×FWHM-diameter aperture, with the header FWHM and a header zero point. It
   gets the same completeness calibration as a `MAGLIM` with `MAGLIMAP = 2FWHM`
   (`MAGLIM_CALIBRATION`). On 60 J-VAR frames with `MAGLIM` it reproduces
   `MAGLIM` to −0.04 mag (σ 0.01) at 0.8–4.0″ seeing
   (`validation/check_native_limit.py`). Without a header FWHM it is
   unavailable: the FWHM measured from stars is biased high in good seeing.
   The zero point must use the same pixel-value convention as the image. The
   `sigma_sky * sqrt(N_pix)` estimate assumes independent pixel noise;
3. the `--vlim` value if no applicable automatic estimate is available.

The pixel-noise estimate is not available with `--header-only`, which does not
measure image pixels. For a resampled/coadded image, correlated pixel noise can
make `sigma_sky * sqrt(N_pix)` underestimate the aperture noise.

The terminal output states which value was used and, if a step was skipped,
why.

### Failures

Every error stops the run with its message (a missing image in the dataset, a
time mismatch, a missing kernel), with two exceptions:

- per-object propagation failures, which are collected as described above;
- with `j-pod -j N` (N > 1), an image that raises an error (or whose worker
  dies, e.g. for lack of memory) is listed with its error in
  `<output_dir>/failed_images.csv`; the other images go on, and the command
  then exits with status 1. Rerun those images alone with
  `--image-list <output_dir>/failed_images.csv` once the cause is fixed.

An image skipped by `--header-only` (incomplete header) is not a failure: it is
listed in `<output_dir>/skipped_images.csv` and the command exits normally.

### Summary of a run

`j-pod-summary` reads every `<image>_results.csv` in a tables folder:

```bash
j-pod-summary --tables output/tables --out summary/
# compare two runs over the same images, leaving out the skipped ones
j-pod-summary --tables output/tables --compare output_v2/tables \
  --exclude output/skipped_images.csv --out summary/
```

It writes to `--out`:

- `all_pairs.csv`: every object-image row, with an `image` column and the
  image's conditions (`FWHM`, `exptime`, `trail_duration`, `m_lim`, the
  corrected limit `m50` and `m_lim_source`) beside the trail length,
  trailing loss and phase angle;
- `per_object.csv`: per NEA, the number of images, the expected detections
  (sum of `P_det`), the largest `P_det`, and P(at least one detection) =
  1 − ∏(1 − `P_det`), which assumes the images are independent;
- `per_image.csv`: per image, the number of overlapping NEAs, the expected
  detections and the largest `P_det`;
- with `--compare`, `comparison_per_object.csv`: expected detections per NEA
  in both runs and their difference.

It also prints the totals and the NEAs that contribute most. `--exclude`
takes a file with one image name per line, or a CSV with an `image` column
such as `skipped_images.csv` (names with or without `.fz`/`.fits`); those
images are left out of the totals and of the comparison. Images without overlapping NEAs have
no result table and therefore do not appear in the summary.

## Auxiliary scripts

These modules are not part of the `j-pod` command:

- `jpod/helpers/edit_jvar_header.py` writes `MAGLIM`, `ZP`, `OAJ PRO FWHMSEXT`
  and `TEXPTIME` into J-VAR rSDSS image headers from the calibration table
  `jvar_t80cam_calibrated_images.csv`, and sets `EXTNAME = 'IMAGE'` on the
  first extension. It modifies the FITS files **in place** and uses a
  hard-coded input directory.
- `jpod/helpers/jplus_image_diagnostic.py` tests the sensitivity of the FWHM
  estimate to the star-selection settings and compares a sky-only 5σ,
  3″-aperture depth with the J-PLUS reference value:
  `python -m jpod.helpers.jplus_image_diagnostic [path/to/image.fz]`.
- `jpod/catalog/merge.py` joins catalogs built by `j-pod-catalog` (see
  Workflow).

## Validation scripts

- `validation/compare_with_horizons.py CATALOG`: compares positions, 3σ
  ellipses and V with JPL Horizons for a random sample (network needed).
- `validation/check_neocc_ngr.py FILE.ke1 ...`: prints A2 in au/d² under the
  assumed NGR unit (1e-10 au/d²), for comparison with published values.
- `validation/check_a2_variational.py DE440_BSP CATALOG`: checks the A2 column
  of the state-transition matrix against finite differences.
- The one-off comparison with the previous plain-REBOUND propagator (same
  forces: positions within 0.03″) needed a checkout of the old code; it is in
  the git history (`validation/compare_with_legacy_rebound.py`).
- `validation/make_synthetic_fits.py`: synthetic T80Cam images from a header
  dump, for end-to-end tests.
- `validation/diagnose_object.py --catalog CATALOG --image-index INDEX
  --designation NAME`: finds why one object propagates slowly or times out,
  by integrating it in chunks under several variants (default settings, no
  variational particles, IAS15 mode 1, no Earth harmonics, no GR) and
  reporting where the integrator steps pile up.

## Documentation

- [Pipeline guide](./docs/pipeline_guide.md): processing sequence, header
  interpretation, NEOCC catalog, ASSIST propagation, probabilities, outputs
  and the run summary.
- [Limiting-magnitude guide](./docs/limiting_magnitude_guide.md): background
  on CCD photometry and the J-POD limiting-magnitude model, with its current
  limitations.

## License

See [LICENSE](./LICENSE).
