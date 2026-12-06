# J-POD

J-POD (version 0.6.0, branch `dev_gb_nea`) estimates, for each near-Earth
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

The output directories are created when needed. An image with no NEA
overlapping it writes no result table. The CSV column names carry their unit
in brackets (for example `V [mag]`, `SMAA_3sigma [arcsec]`).

### Workflow

```bash
# 1. Orbit catalog from the NEOCC .ke1 files (one file per NEA)
j-pod-catalog --ke1-dir neocc_ke1/ --out catalog/nea_catalog.parquet

# 2. Propagate all NEAs once to all image epochs (parallel; about 0.3-1 s of CPU
#    per object for ~7000 images)
j-pod-propagate --catalog catalog/nea_catalog.parquet --images data/ \
  --out ephemerides/nea_ephemerides.parquet --workers 8

# 3. Detection probabilities, image by image
j-pod -e ephemerides/nea_ephemerides.parquet
j-pod -e ephemerides/nea_ephemerides.parquet -f image.fz --savefig --printtable
#    in parallel, with FWHM and MAGLIM from the header; images with an incomplete
#    header are skipped and listed in output/skipped_images.csv
j-pod -e ephemerides/nea_ephemerides.parquet -j 8 --header-only
#    after inspecting them: process the skipped images (measured; --vlim as limit)
j-pod -e ephemerides/nea_ephemerides.parquet -j 3 --image-list output/skipped_images.csv

# 4. Totals over all images (optional)
j-pod-summary --tables output/tables --out summary/
```

`j-pod-catalog` stops if a file has no covariance or uses a non-gravitational
model other than Yarkovsky A2 (for example radiation pressure A/M), listing every
such file. With `--skip-unsupported` these files are left out and listed in
`<out>.rejected.csv`. The A2 unit of NEOCC files (1e-10 au/d², OrbFit's
convention) was checked on `101955_Bennu.ke1` with
`validation/check_neocc_ngr.py`; rerun that script if the NEOCC format changes.

Catalogs built from separate NEOCC downloads can be joined with
`python -m jpod.catalog.merge a.parquet b.parquet --out catalog.parquet`. An
object present in several inputs is kept once if its orbit is identical in all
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

The image index is saved as soon as the headers are read, so a run that stops
can be restarted with `--image-index` without reading them again.

To rerun the propagation (e.g. after a catalog update) without reading the
headers again, pass the image index of an earlier run instead of `--images`:
`--image-index ephemerides/nea_ephemerides_images.parquet`. It is refused if
any image was added, removed or modified (size or modification time), or if
`DATE_OBS` or `TIME_REFERENCE` changed.

After adding, removing or replacing images, update the index instead of
re-reading every header: only the new and modified headers are read, and images
no longer in the folder are dropped (all three lists are printed).

```bash
j-pod-index --images /path/to/fits \
    --from ephemerides/nea_ephemerides_images.parquet \
    --out ephemerides/image_index.parquet
j-pod-propagate --catalog catalog/nea_catalog.parquet \
    --image-index ephemerides/image_index.parquet --out ephemerides/nea_ephemerides
```

`j-pod-index` without `--from` indexes every header. If `DATE_OBS` or
`TIME_REFERENCE` changed, it refuses `--from`: index from scratch.
The ephemeris dataset must then be propagated again, since `j-pod` only finds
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
| `--snr` | 5 | SNR threshold of the automatic sky-noise limiting magnitude |
| `--sigmav` | 0.5 | Standard deviation (mag) of the predicted asteroid magnitude |
| `--pmin` | 0.05 | `P_det` threshold that defines the `detectable` flag |
| `--magnify` | 1.0 | Scale factor for the uncertainty ellipses drawn in the plots |
| `--savefig` | off | Save field, survivor and zoom plots as PNG files |
| `--printtable` | off | Print the saved result columns to the terminal |
| `-V`, `--version` | | Print the version and exit |

`DATE_OBS` and `TIME_REFERENCE` (to override the observation time or its
meaning within the exposure), `ZOOM_OBJECTS` (packed designations shown in
the zoom plot), the coarse-cut margin, the output columns, the ASSIST force
model, IAS15 mode, ephemeris paths and non-gravitational g(r), the V − r colour
per filter (`V_MINUS_FILTER`) and the trailing-loss coefficients are set in
`jpod/config.py`.

### Limiting magnitude

The limiting magnitude used for `P_mag` is selected in this order:

1. a header `MAGLIM` card, compared with the predicted asteroid magnitude
   after the colour offset of the image's filter (`V_MINUS_FILTER`; rSDSS:
   r − V = −0.23 mag; Section 6 of the pipeline guide); with `--header-only`
   the image pixels are then not measured at all (images whose header lacks
   the FWHM, `MAGLIM` or a zero point are skipped and listed);
2. for images identified as V band, a sky-Poisson estimate in a 3″-diameter
   aperture at the `--snr` threshold, using a header or V50-derived zero
   point;
3. the `--vlim` value.

The terminal output states which value was used and, if a step was skipped,
why.

### Failures

Every error stops the run with its message (a missing image in the dataset, a
time mismatch, a missing kernel), with two exceptions:

- per-object propagation failures, which are collected as described above;
- with `j-pod -j N` (N > 1), an image that raises an error (or whose worker
  dies, e.g. for lack of memory) is listed with its error in
  `<output_dir>/failed_images.csv`; the other images go on, and the command
  then exits with status 1.

### Summary of a run

`j-pod-summary` reads every `<image>_results.csv` in a tables folder:

```bash
j-pod-summary --tables output/tables --out summary/
j-pod-summary --tables output/tables --compare output_v2/tables \
  --exclude images_without_maglim.txt --out summary/
```

It writes to `--out`:

- `all_pairs.csv`: every object-image row, with an `image` column;
- `per_object.csv`: per NEA, the number of images, the expected detections
  (sum of `P_det`), the largest `P_det`, and P(at least one detection) =
  1 − ∏(1 − `P_det`), which assumes the images are independent;
- `per_image.csv`: per image, the number of overlapping NEAs, the expected
  detections and the largest `P_det`;
- with `--compare`, `comparison_per_object.csv`: expected detections per NEA
  in both runs and their difference.

It also prints the totals and the NEAs that contribute most. `--exclude`
takes a file with one image name per line, written as the result-table prefix
(the image file name without extension) or with `.fz`; those images are left
out of the totals and of the comparison. Images without overlapping NEAs have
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
