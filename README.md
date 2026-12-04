# J-POD

J-POD (version 0.5.0, `dev_gb_nea_neocc`) estimates, for each near-Earth
asteroid (NEA) predicted to lie in an astronomical FITS image, the probability
that it is detectable in that image. It runs in three stages:

1. `j-pod-catalog`: read the NEOCC Keplerian orbit files (`.ke1`, one per
   NEA) and convert each orbit and its covariance to a heliocentric Cartesian
   state.
2. `j-pod-propagate`: propagate every NEA **once** with ASSIST (REBOUND +
   JPL DE440/SB441-N16) to the start and end of every image exposure. The state
   covariance is propagated linearly with the variational equations. The
   output is one dataset of object-image pairs, after a coarse cone cut, with
   astrometric positions, rates, 3σ sky ellipses and the predicted V (H,G
   model).
3. `j-pod`: for each image, measure the background, FWHM and limiting
   magnitude as before, read the image's candidates from the dataset, keep
   those whose position or 3σ ellipse overlaps the image, and compute the
   positional probability (`P_pos`), the magnitude probability (`P_mag`) and
   their product (`P_det`). No online service (SkyBoT, MPC, JPL Horizons) is
   used.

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
SciPy, Matplotlib, Photutils, pandas/pyarrow, REBOUND 4 and ASSIST 1.2.3) are
installed automatically. The JPL kernels are downloaded separately (next section). The validation scripts need `pip install -e ".[validation]"`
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
| `output/tables/` | One `<image>_results.csv` per processed image |
| `output/plots/` | Plots, written only with `--savefig` |

The output and cache directories are created when needed.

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
```

`j-pod-catalog` stops if a file has no covariance or uses a non-gravitational
model other than Yarkovsky A2 (for example radiation pressure A/M), listing every
such file. With `--skip-unsupported` these files are left out and listed in
`<out>.rejected.csv`. Before propagating Yarkovsky orbits, confirm the A2 unit
of NEOCC files with `python validation/check_neocc_ngr.py 99942.ke1`.

Two settings in `jpod/config.py` protect long runs:

- `MAX_SMAA_3SIGMA_DEG` (10°, provisional): object-image pairs whose 3σ
  semi-major axis is larger are left out and listed in `<out>.unconstrained.csv`
  (designation, number of pairs, ellipse size range). For lost objects the
  linear ellipse spans tens to thousands of degrees and no longer says where
  the object is; without this cut they would match nearly every image.
- `OBJECT_TIMEOUT_S` (600 s; `--object-timeout`): an object still integrating
  after this is stopped, its worker replaced, and the object listed in
  `<out>.failed.csv`. Objects slower than `SLOW_OBJECT_S` are named in the log.

The image index is saved as soon as the headers are read, so a run that stops
can be restarted with `--image-index` without reading them again.

To rerun the propagation (e.g. after a catalog update) without reading the
headers again, pass the image index of an earlier run instead of `--images`:
`--image-index ephemerides/nea_ephemerides_images.parquet`. It is refused if
any image was added, removed or modified (size or modification time), or if
`DATE_OBS`, `TIME_REFERENCE` or `-obs` changed; then re-index with `--images`.

`j-pod-propagate` writes `<out>.parquet` (object-image pairs) and
`<out>_images.parquet` (every propagated image with its exposure interval,
observatory code and footprint). Both carry the run settings, software
versions and catalog checksum as metadata. Rerun it whenever the image set, the
catalog or `DATE_OBS`/`TIME_REFERENCE` in `jpod/config.py` change: `j-pod`
checks that each image's exposure times agree with the dataset to 1 ms. If any
object fails to propagate, the failures are listed in `<out>.failed.csv`, the
command exits with status 1, and `j-pod` refuses the dataset unless
`--allow-incomplete-ephemerides` is given.

### Command-line options

| Option | Default | Description |
|---|---|---|
| `-w`, `--workdir` | current directory | Working directory used to resolve relative paths |
| `-d`, `--dir` | `<workdir>/data` | Directory containing the input images |
| `-f`, `--file` | all images in `--dir` | Single image to process (relative to `--dir`) |
| `--output_dir` | `<workdir>/output` | Output directory |
| `-obs`, `--observatory` | none | Fallback MPC observatory code, used only if neither the header nor the site lookup yields one (otherwise geocentric `500` is used). Use the same value for `j-pod-propagate` |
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
meaning within the exposure), `ZOOM_OBJECTS` (designations shown in the zoom
plot), the coarse-cut margin, the output columns, and the ASSIST force model,
ephemeris paths and non-gravitational g(r) are set in `jpod/config.py`.

### Limiting magnitude

The limiting magnitude used for `P_mag` is selected in this order:

1. a header `MAGLIM` card, compared with the predicted asteroid magnitude
   after a fixed colour offset (Section 6 of the pipeline guide);
2. for images identified as V band, a sky-Poisson estimate in a 3″-diameter
   aperture at the `--snr` threshold, using a header or V50-derived zero
   point;
3. the `--vlim` value.

The terminal output states which value was used and, if a step was skipped,
why.

### Failures

Every error stops the run with its message (a missing image in the dataset, a
time mismatch, a missing kernel), except per-object propagation failures,
which are collected as described above.

## Auxiliary scripts

These modules are not part of the `j-pod` command:

- `jpod/edit_jvar_header.py` writes `MAGLIM`, `ZP`, `OAJ PRO FWHMSEXT` and
  `TEXPTIME` into J-VAR rSDSS image headers from the calibration table
  `jvar_t80cam_calibrated_images.csv`, and sets `EXTNAME = 'IMAGE'` on the
  first extension. It modifies the FITS files **in place**, uses a hard-coded
  input directory, and requires `pandas`, which is not a declared dependency.
- `jpod/jplus_image_diagnostic.py` tests the sensitivity of the FWHM
  estimate to the star-selection settings and compares a sky-only 5σ,
  3″-aperture depth with the J-PLUS reference value:
  `python -m jpod.jplus_image_diagnostic [path/to/image.fz]`.

## Validation scripts

- `validation/compare_with_horizons.py CATALOG`: compares positions, 3σ
  ellipses and V with JPL Horizons for a random sample (network needed).
- `validation/check_neocc_ngr.py FILE.ke1 ...`: prints A2 in au/d² under the
  assumed NGR unit (1e-10 au/d²), for comparison with published values.
- `validation/compare_with_legacy_rebound.py`, `validation/check_a2_variational.py`:
  consistency checks of the ASSIST propagation (frames, STM, A2 column).
- `validation/make_synthetic_fits.py`: synthetic T80Cam images from a header
  dump, for end-to-end tests.

## Documentation

- [Pipeline guide](./docs/pipeline_guide.md): processing sequence, header
  interpretation, NEOCC catalog, ASSIST propagation, probabilities and outputs.
- [Limiting-magnitude guide](./docs/limiting_magnitude_guide.md): background
  on CCD photometry and the J-POD limiting-magnitude model, with its current
  limitations.

## License

See [LICENSE](./LICENSE).
