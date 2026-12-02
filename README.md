# J-POD

J-POD (version 0.5.0) estimates, for each known small body predicted to lie
in an astronomical FITS image, the probability that it is detectable in that
image. For every image the pipeline:

1. reads the pixel data, WCS, observation interval, observatory code and
   photometric header metadata;
2. measures the background, stellar FWHM and stellar aperture fluxes, and
   determines a limiting magnitude (from the header `MAGLIM`, from a
   sky-noise model, or from the `--vlim` fallback);
3. queries SkyBoT or MPC MPChecker for small bodies in the field;
4. refines positions, rates and 3σ positional-uncertainty ellipses with JPL
   Horizons;
5. computes a positional probability (`P_pos`), a magnitude probability
   (`P_mag`) and their product (`P_det`); and
6. writes a CSV table and, optionally, diagnostic plots.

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
SciPy, Matplotlib, Astroquery and Photutils) are installed automatically.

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

## Local orbit propagation

The fixed orbit catalog is `jpod/propagator/unified_catalog.parquet`. SkyBoT
and MPC MPChecker remain discovery providers; matched objects are propagated
locally with REBOUND.

Astropy downloads and caches DE440s on first use. J-POD does not download the
616 MB SB441-N16 asteroid kernel automatically; install it at
`jpod/propagator/sb441-n16.bsp`:

```bash
curl -L https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp \
  -o jpod/propagator/sb441-n16.bsp
```

## Usage

### Working directory layout

J-POD resolves all relative paths against a working directory: the current
directory by default, or the directory given with `-w/--workdir`.

| Path (relative to the working directory) | Content |
|---|---|
| `data/` | Input images (`*.fits` and `*.fz`), unless `-d/--dir` is given |
| `output/tables/` | One `<image>_results.csv` per processed image |
| `output/plots/` | Plots, written only with `--savefig` |
| `output/failed_images_<UTC>.txt` | Log of images whose provider query failed (created only on failure) |

The output and cache directories are created when needed.

### Examples

Process all images in `./data` with SkyBoT:

```bash
j-pod
```

Process one image with MPC MPChecker, save plots and print the full table:

```bash
j-pod -w /path/to/project -f image.fits --provider mpc --savefig --printtable
```

### Command-line options

| Option | Default | Description |
|---|---|---|
| `-w`, `--workdir` | current directory | Working directory used to resolve relative paths |
| `-d`, `--dir` | `<workdir>/data` | Directory containing the input images |
| `-f`, `--file` | all images in `--dir` | Single image to process (relative to `--dir`) |
| `--output_dir` | `<workdir>/output` | Output directory |
| `-obs`, `--observatory` | none | Fallback MPC observatory code, used only if neither the header nor the site lookup yields one (otherwise geocentric `500` is used) |
| `--provider` | `skybot` | Small-body discovery service: `skybot` or `mpc` |
| `--vlim` | 21.5 | Fallback limiting magnitude (V) used when no header `MAGLIM` or automatic estimate is available |
| `--snr` | 5 | SNR threshold of the automatic sky-noise limiting magnitude |
| `--sigmav` | 0.5 | Standard deviation (mag) of the predicted asteroid magnitude |
| `--pmin` | 0.05 | `P_det` threshold that defines the `detectable` flag |
| `--magnify` | 1.0 | Scale factor for the uncertainty ellipses drawn in the plots |
| `--no-cache` | off | Bypass the Horizons cache and query Horizons directly |
| `--cache-dir` | `<workdir>/database/jpl_horizons_cache.db` | Path of the Horizons cache file (`.db`), relative to the working directory |
| `--savefig` | off | Save field, survivor and zoom plots as PNG files |
| `--printtable` | off | Print the saved result columns to the terminal |
| `-V`, `--version` | | Print the version and exit |

Two settings are module-level constants in `jpod/main.py` rather than CLI
options: `DATE_OBS` and `TIME_REFERENCE` (to override the observation time
or its meaning within the exposure), and `ZOOM_OBJECTS` (designations shown
in the zoom plot). Search margin, output columns and zoom panel size are set
in `jpod/config.py`.

### Small-body providers

SkyBoT (default) and MPC MPChecker return different object sets and epochs:
SkyBoT is queried at the exact exposure start and returns positional
uncertainties and dynamical classes; MPChecker is queried at an epoch rounded
to 0.01 day, applies a fixed `V ≤ 30` limit, and provides neither. Both
outputs are normalized to positions in degrees and tangent-plane rates in
arcsec/h before Horizons enrichment. See Section 2 of the
[pipeline guide](./docs/pipeline_guide.md) for details.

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

If the provider query fails for an image (HTTP error, timeout, malformed or
error response), the image is skipped and recorded in
`output/failed_images_<UTC>.txt` (tab-separated: time, file, stage, error
type, message, query parameters). Processing continues with the next image,
and the command exits with status 1 if any image failed. A failed Horizons
query for an individual object is reported in the terminal and that object
retains its provider values. Errors in all other stages stop the run.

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

## Documentation

- [Pipeline guide](./docs/pipeline_guide.md): processing sequence, header
  interpretation, providers, Horizons enrichment, probabilities and outputs.
- [Limiting-magnitude guide](./docs/limiting_magnitude_guide.md): background
  on CCD photometry and the J-POD limiting-magnitude model, with its current
  limitations.

## License

See [LICENSE](./LICENSE).
