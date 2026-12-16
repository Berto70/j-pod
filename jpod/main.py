"""Detection probability of NEAs in FITS images, from a precomputed ephemeris dataset.

Run `j-pod-catalog` (NEOCC .ke1 -> orbit catalog) and `j-pod-propagate`
(catalog -> ephemerides at every image epoch, with ASSIST) first.
"""
import argparse
import contextlib
import sys
import time
from concurrent.futures import as_completed
from multiprocessing import get_context
from pathlib import Path

from pebble import ProcessExpired, ProcessPool

import astropy.units as u
import numpy as np
import pandas as pd

from .image_geometry import (
    add_ellipse_image_angle,
    filter_in_image,
    image_orientation,
    load_image,
    describe_time,
    describe_units,
    compute_trail_length,
)
from .plotting import plot_field, plot_cutouts
from .detection import add_detection_probability
from .trailing_loss import add_trailing_loss
from .output import save_table_csv
from .parser import create_parser, resolve_path
from .config import (
    DATE_OBS,
    MAGLIM_CALIBRATION,
    NATIVE_LIMIT_SNR,
    OBSCODES_JSON,
    OUTPUT_COLUMNS,
    TIME_REFERENCE,
    TRAILING_LOSS_A,
    TRAILING_LOSS_B,
    V_MINUS_FILTER,
    ZOOM_HALF_SIZE,
    ZOOM_OBJECTS,
    resolve_v50_catalog_dir,
)
from .photometric_calibration import (
    calculate_native_limiting_magnitude,
    calculate_limiting_magnitude,
    determine_zero_point,
    is_v_filter,
)
from .image_analysis import measure_image
from .ephemeris_dataset import load_ephemeris_dataset
from .propagator.image_index import find_fits_files


def pipeline(
    fits_file: str,
    args: argparse.Namespace,
    output_dir: Path,
    ephemerides,
):
    prefix = Path(fits_file).stem
    # 1. Load the FITS image and resolve its WCS, observatory code, and times
    #    (the same resolution the image index of j-pod-propagate used).
    # With --header-only the pixels are read only if plots are requested.
    info = load_image(
        fits_file, args.observatory, TIME_REFERENCE, DATE_OBS, OBSCODES_JSON,
        read_data=not args.header_only or args.savefig,
    )

    # 1.1 --header-only needs the FWHM, MAGLIM, a zero point and the colour of the
    #     image's filter. An image without them is skipped (listed in
    #     skipped_images.csv), to be inspected and processed later.
    if args.header_only:
        missing = missing_header_values(info)
        if missing:
            print(f"--header-only: skipped, the header lacks {'; '.join(missing)}.")
            return {"near": 0, "overlap": 0, "expected": 0.0, "skipped": "; ".join(missing)}

    # 2.1 Report the resolved image centre, observation interval, and orientation.
    print(f"\nObservatory code: {info.observatory_code} ({info.obs_code_source})\n")
    print()
    for line in describe_time(info):
        print(line)
    print()
    angle_north, angle_east, parity = image_orientation(info.wcs, info.center)
    print(f"At the image center: North points at {angle_north:.4f} deg, "
          f"East at {angle_east:.4f} deg (CCW from +x, 0 = right, 90 = up); "
          f"parity = {parity:+d}"
          )
    print()
    # 2.2 NEAs predicted near this image by the precomputed ASSIST propagation
    #    (coarse cut already applied); the exposure times and the observatory
    #    code are checked against it.
    table = ephemerides.table_for_image(
        Path(fits_file).name, info.start_obs, info.end_obs, info.observatory_code
    )
    print(f"{len(table)} NEAs from the ephemeris dataset are near this field.")
    if len(table) == 0:
        return {"near": 0, "overlap": 0, "expected": 0.0}
    n_near = len(table)

    # 2.3 Keep image-overlapping objects (start/end position or 3-sigma ellipse).
    #    Needs only the WCS, so it runs before the costly image measurement:
    #    an image with no overlapping NEA is not measured (it writes no table).
    add_ellipse_image_angle(table, info)
    table = filter_in_image(table, info)
    print(f"\n{len(table)} objects overlap the image.")
    if len(table) == 0:
        return {"near": n_near, "overlap": 0, "expected": 0.0}

    # 3.1 Image properties. With --header-only (header checked in 1.1) the FWHM
    #     and the limiting magnitude are taken from the header and the pixels are
    #     not measured. Otherwise: measure background, FWHM, stars and aperture
    #     fluxes (the header FWHM is then checked against the image).
    header_only = args.header_only
    measurements = None if header_only else measure_image(info)
    for line in describe_units(info):
        print(line)
    if info.header_fwhm is not None:
        header_fwhm_note = (
            f"{info.header_fwhm_value:.2f} {info.header_fwhm_unit}"
            if info.header_fwhm_value is not None
            else f"{info.header_fwhm:.2f} pixels"
        )
        print(
            f"Header FWHM: {header_fwhm_note} "
            f"({info.header_fwhm:.2f} pixels; {info.header_fwhm_source})"
        )
    else:
        print("Header FWHM: unavailable")
    if header_only:
        print("Image not measured (--header-only): FWHM and limiting magnitude from the header.")
        fwhm_pixels = float(info.header_fwhm)
    else:
        if measurements.measured_fwhm_pixels is not None:
            print(
                f"Image-measured FWHM: "
                f"{measurements.measured_fwhm_pixels:.2f} pixels"
            )
        fwhm_pixels = measurements.fwhm_pixels
    if fwhm_pixels is not None:
        print(f"FWHM used for analysis: {fwhm_pixels:.2f} pixels")
    else:
        print(
            "FWHM unavailable: no usable header value or suitable stellar "
            "profiles. Continuing without trailing-loss correction."
        )
    # 3.2 Limiting magnitude: the header MAGLIM (image filter) if present; otherwise a
    #     native-filter pixel-noise limit, a V-band estimate, or --vlim.
    m_lim = info.header_lim_mag
    m_lim_source = "header" if m_lim is not None else None
    m_lim_aperture = info.header_lim_mag_aperture if m_lim is not None else None
    v_lim = args.vlim
    if m_lim is not None:
        print(f"Header limiting magnitude: {m_lim:.2f} (filter: {info.filter_name})")
    else:
        workdir = args.workdir.resolve() if args.workdir else Path.cwd()
        catalog_dir = resolve_v50_catalog_dir(workdir)
        zero_point = determine_zero_point(info, measurements, catalog_dir)
        if zero_point.value is not None:
            if zero_point.matched_stars:
                print(
                    f"Photometric zero point: {zero_point.value:.3f} "
                    f"({zero_point.source}; {zero_point.matched_stars} stars, "
                    f"robust scatter {zero_point.scatter:.3f} mag)",
                    flush=True,
                )
            else:
                print(
                    f"Photometric zero point: {zero_point.value:.3f} "
                    f"({zero_point.source})",
                    flush=True,
                )
            if is_v_filter(info.filter_name):
                limiting_magnitude = calculate_limiting_magnitude(
                    info,
                    measurements,
                    zero_point.value,
                    args.snr,
                )
                if limiting_magnitude.value is not None:
                    v_lim = limiting_magnitude.value
                    gain_note = (
                        f", gain {limiting_magnitude.gain_e_per_adu:.3g} "
                        f"electrons/ADU or DN"
                        if limiting_magnitude.gain_e_per_adu is not None
                        else ""
                    )
                    print(
                        f"Median sky background: "
                        f"{limiting_magnitude.background_per_pixel:.3f} "
                        f"{limiting_magnitude.background_unit}; sky noise in the "
                        f"3-arcsec-diameter aperture: "
                        f"{limiting_magnitude.sky_noise_per_second:.3f} "
                        f"{limiting_magnitude.rate_unit}"
                        f"{gain_note}.",
                        flush=True,
                    )
                    print(
                        f"Calculated V_lim: {v_lim:.2f} "
                        f"(SNR threshold {args.snr:g}); using this value.",
                        flush=True,
                    )
                else:
                    print(
                        f"Automatic V_lim unavailable: "
                        f"{limiting_magnitude.unavailable_reason}. "
                        f"Continuing with --vlim={v_lim:.2f}.",
                        flush=True,
                    )
            elif info.filter_name in V_MINUS_FILTER:
                # 5 sigma in a 2xFWHM aperture (header FWHM), like dept2fwhm, so
                # that MAGLIM_CALIBRATION applies (config.NATIVE_LIMIT_SNR).
                limiting_magnitude = calculate_native_limiting_magnitude(
                    info,
                    measurements,
                    zero_point.value,
                    NATIVE_LIMIT_SNR,
                )
                if limiting_magnitude.value is not None:
                    m_lim = limiting_magnitude.value
                    m_lim_source = "calculated"
                    m_lim_aperture = limiting_magnitude.aperture
                    print(
                        f"Measured sky noise: "
                        f"{limiting_magnitude.sigma_sky_per_pixel:.3f} "
                        f"{limiting_magnitude.image_unit}/pixel; estimated noise "
                        f"in the 2xFWHM-diameter aperture (header FWHM "
                        f"{limiting_magnitude.fwhm_pixels:.2f} pixels): "
                        f"{limiting_magnitude.sigma_aperture:.3f} "
                        f"{limiting_magnitude.image_unit}.",
                        flush=True,
                    )
                    print(
                        f"Calculated {info.filter_name} limit: {m_lim:.2f} "
                        f"({m_lim_aperture} aperture, SNR {NATIVE_LIMIT_SNR:g}); "
                        "using this value with MAGLIM_CALIBRATION.",
                        flush=True,
                    )
                else:
                    print(
                        f"Automatic {info.filter_name} limit unavailable: "
                        f"{limiting_magnitude.unavailable_reason}. "
                        f"Continuing with --vlim={v_lim:.2f}.",
                        flush=True,
                    )
            else:
                print(
                    f"Automatic native-filter limit is unavailable for "
                    f"{info.filter_name!r}. Continuing with --vlim={v_lim:.2f}.",
                    flush=True,
                )
        else:
            print(
                f"Photometric zero point unavailable: {zero_point.unavailable_reason}. "
                f"Continuing with --vlim={args.vlim:.2f}.",
                flush=True,
            )
    print()

    # 4. Trail length and trailing loss (need the measured FWHM).
    compute_trail_length(info, table)
    add_trailing_loss(table, fwhm_pixels, TRAILING_LOSS_A, TRAILING_LOSS_B)
    if fwhm_pixels is None:
        print(
            "Trailing-loss correction unavailable; magnitude probabilities "
            "will use the unadjusted V magnitude."
        )

    # 5. Combine positional and magnitude probabilities into the final score.
    add_detection_probability(
        table, info, v_lim, m_lim, args.sigmav, m_lim_source or "header", m_lim_aperture
    )
    add_image_conditions(table, info, fwhm_pixels, m_lim, m_lim_source,
                         m_lim_aperture, v_lim)
    survivors = np.asarray(table["P_det"], dtype=float) >= args.pmin
    table["detectable"] = survivors
    if m_lim_source == "header":
        m50_offset = MAGLIM_CALIBRATION[info.header_lim_mag_aperture]["m50_offset_mag"]
        width = MAGLIM_CALIBRATION[info.header_lim_mag_aperture]["width_mag"]
        limit_text = (f"MAGLIM = {m_lim:.2f} ({info.filter_name}, {info.header_lim_mag_aperture}), "
                      f"m50 = {m_lim + m50_offset:.2f}, width {width:.2f}")
    elif m_lim_source == "calculated":
        m50_offset = MAGLIM_CALIBRATION[m_lim_aperture]["m50_offset_mag"]
        width = MAGLIM_CALIBRATION[m_lim_aperture]["width_mag"]
        limit_text = (
            f"calculated {info.filter_name} limit = {m_lim:.2f} "
            f"({m_lim_aperture}, SNR {NATIVE_LIMIT_SNR:g}), m50 = {m_lim + m50_offset:.2f}, "
            f"width {width:.2f}"
        )
    else:
        limit_text = f"V_lim = {v_lim:.2f}"
    sigma_values = np.asarray(table["sigma_V"].value)
    sigma_text = (f"{args.sigmav}" if args.sigmav != "model" or not np.any(np.isfinite(sigma_values))
                  else f"model, median {np.nanmedian(sigma_values):.2f} mag")
    print(f"{int(survivors.sum())} of {len(table)} objects have P_det >= {args.pmin} "
          f"({limit_text}, sigma_V = {sigma_text})")
    print(f"Expected number of detections: {np.nansum(table['P_det']):.2f}")
    table.sort("P_det", reverse=True)
    survivors = np.asarray(table["detectable"], dtype=bool)  # in the sorted order

    # 6. Candidate and detection-probability plots.
    if args.savefig:
        plots = output_dir / "plots"
        limit = m_lim if m_lim is not None else v_lim
        plot_field(info, table, angle_north, angle_east, args.magnify, None,
                   plots / f"{prefix}_candidates.png")
        plot_field(info, table, angle_north, angle_east, args.magnify, survivors,
                   plots / f"{prefix}_survivors.png", v_lim=limit, p_min=args.pmin)
        if ZOOM_OBJECTS:
            plot_cutouts(info, table, ZOOM_OBJECTS, ZOOM_HALF_SIZE, plots / f"{prefix}_zoom.png")

    # 7. Save only the compact, user-facing result columns to CSV.
    csv_file = f"{prefix}_results.csv"
    save_table_csv(table, output_dir / "tables", csv_file, OUTPUT_COLUMNS)
    print(f"\nTable saved to {output_dir}/tables/{csv_file}")
    if args.printtable:
        print("\n--- Complete target results ---")
        table[OUTPUT_COLUMNS].pprint_all()
    return {"near": n_near, "overlap": len(table),
            "expected": float(np.nansum(table["P_det"]))}


def add_image_conditions(table, info, fwhm_pixels, m_lim, m_lim_source,
                         m_lim_aperture, v_lim):
    """Add the image's seeing, exposure and depth to every row, for analysis of
    the detections (NaN where a value is unknown):

    - 'FWHM' (arcsec) and 'FWHM [px]': the FWHM used for the trailing loss
      (header with --header-only, otherwise the one measure_image chose);
    - 'exptime': the header exposure time; 'trail_duration': the duration that
      compute_trail_length used (TEXPTIME, the observation interval or EXPTIME);
    - 'm_lim': the limiting magnitude as given (header MAGLIM or the calculated
      native-filter limit, in the image's filter; else the V-band limit);
    - 'm50': the corrected limit that P_mag compares with, m_lim plus the
      MAGLIM_CALIBRATION offset of its aperture (the V-band limit is used as is);
    - 'm_lim_source': "header", "calculated" (both in the image's filter) or
      "V" (V-band limit: --vlim, or the limit computed for a V image).
    """
    n = len(table)
    if m_lim is not None:
        aperture = (info.header_lim_mag_aperture if m_lim_source == "header"
                    else m_lim_aperture)
        limit = float(m_lim)
        m50 = limit + MAGLIM_CALIBRATION[aperture]["m50_offset_mag"]
        source = m_lim_source
    else:
        limit = m50 = float(v_lim) if v_lim is not None else np.nan
        source = "V"
    table["m_lim"] = np.full(n, limit) * u.mag
    table["m50"] = np.full(n, m50) * u.mag
    table["m_lim_source"] = np.full(n, source)
    fwhm = np.nan if fwhm_pixels is None else float(fwhm_pixels)
    table["FWHM"] = np.full(n, fwhm * info.pixel_scale) * u.arcsec
    table["FWHM [px]"] = np.full(n, fwhm)
    for name, value in (("exptime", info.exptime), ("trail_duration", info.trail_duration)):
        seconds = np.nan if value is None else float(u.Quantity(value).to_value(u.s))
        table[name] = np.full(n, seconds) * u.s


def missing_header_values(info):
    """What --header-only needs and the header lacks (empty list: complete)."""
    missing = []
    if info.header_fwhm is None or not np.isfinite(info.header_fwhm) or info.header_fwhm <= 0:
        missing.append("a usable FWHM")
    if info.header_lim_mag is None:
        missing.append("MAGLIM")
    elif info.header_lim_mag_aperture not in MAGLIM_CALIBRATION:
        missing.append(f"a calibrated MAGLIM aperture (MAGLIMAP = {info.header_lim_mag_aperture!r}; "
                       "rerun helpers/edit_jvar_header.py)")
    if not info.header_zero_points:
        missing.append("a zero point (ZP, MAGZERO or PHOTZP)")
    if info.filter_name not in V_MINUS_FILTER:
        missing.append(f"a V - m colour for filter {info.filter_name!r} (V_MINUS_FILTER)")
    return missing


def write_skipped(output_dir, skipped):
    """List the images skipped by --header-only, with what their header lacks."""
    path = output_dir / "skipped_images.csv"
    pd.DataFrame(sorted(skipped), columns=["image", "missing"]).to_csv(path, index=False)
    if skipped:
        print(f"{len(skipped)} images skipped (incomplete header), listed in {path}; "
              "after inspection, process them with --image-list.")
    return path


def read_image_list(path):
    """Image names from a text file (one per line) or a CSV with an 'image'
    column, such as skipped_images.csv."""
    path = Path(path)
    if path.suffix == ".csv":
        return list(pd.read_csv(path, dtype={"image": str})["image"])
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# One image per worker process
# ---------------------------------------------------------------------------
_WORKER = {}


def _init_worker(ephemeris_path, allow_incomplete):
    import matplotlib
    matplotlib.use("Agg")  # no display in worker processes
    _WORKER["ephemerides"] = load_ephemeris_dataset(ephemeris_path, allow_incomplete)


def _process_image(fits_file, args, output_dir):
    """Run the pipeline on one image; its printed report goes to logs/<image>.log."""
    log_path = output_dir / "logs" / f"{Path(fits_file).stem}.log"
    with open(log_path, "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        print(f"Processing {fits_file}...")
        return pipeline(fits_file, args, output_dir, _WORKER["ephemerides"])


def run_parallel(fits_files, args, output_dir, workdir):
    """Process images in parallel. Each image's report is written to
    <output_dir>/logs/<image>.log; an image that fails is listed in
    <output_dir>/failed_images.csv (with its error) and the others go on;
    the command then exits with status 1."""
    (output_dir / "logs").mkdir(exist_ok=True)
    ephemeris_path = resolve_path(args.ephemerides, workdir)
    failures, skipped, expected_total, n_with_overlap = [], [], 0.0, 0
    started = time.perf_counter()
    print(f"Processing {len(fits_files)} images with {args.workers} workers; "
          f"reports in {output_dir / 'logs'}", flush=True)
    with ProcessPool(max_workers=args.workers, context=get_context("spawn"),
                     initializer=_init_worker,
                     initargs=(ephemeris_path, args.allow_incomplete_ephemerides)) as pool:
        futures = {pool.schedule(_process_image, args=(f, args, output_dir)): f for f in fits_files}
        for k, future in enumerate(as_completed(futures), start=1):
            name = Path(futures[future]).name
            try:
                summary = future.result()
            except ProcessExpired as exc:  # e.g. killed for lack of memory
                failures.append((name, f"worker died (exit code {exc.exitcode})"))
                print(f"FAILED {name}: worker died (exit code {exc.exitcode}); "
                      "out of memory? use fewer --workers", flush=True)
            except Exception as exc:
                failures.append((name, f"{type(exc).__name__}: {exc}"))
                print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            else:
                if "skipped" in summary:
                    skipped.append((name, summary["skipped"]))
                if summary["overlap"]:
                    n_with_overlap += 1
                    expected_total += summary["expected"]
            if k % 100 == 0 or k == len(fits_files):
                print(f"  {k}/{len(fits_files)} images, {n_with_overlap} with overlapping NEAs, "
                      f"{len(failures)} failed, {(time.perf_counter() - started) / 60:.1f} min",
                      flush=True)
    print(f"Expected number of detections, all images: {expected_total:.2f}")
    if args.header_only:
        write_skipped(output_dir, skipped)
    if failures:
        failed_path = output_dir / "failed_images.csv"
        with open(failed_path, "w") as handle:
            handle.write("image,error\n")
            for name, error in sorted(failures):
                handle.write(f"{name},\"{error.replace(chr(34), chr(39))}\"\n")
        print(f"ERROR: {len(failures)} images failed (see {failed_path}).")
        sys.exit(1)


def main():
    args = create_parser().parse_args()

    workdir = args.workdir.resolve() if args.workdir else Path.cwd()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    ephemerides = load_ephemeris_dataset(
        resolve_path(args.ephemerides, workdir), args.allow_incomplete_ephemerides
    )

    fits_dir = resolve_path(args.dir, workdir, default_subdir="data")
    output_dir = resolve_path(args.output_dir, workdir, default_subdir="output")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(exist_ok=True)
    (output_dir / "tables").mkdir(exist_ok=True)

    if args.file:
        fits_files = [fits_dir / args.file]
    elif args.image_list:
        fits_files = [fits_dir / name for name in read_image_list(resolve_path(args.image_list, workdir))]
        absent = [str(path) for path in fits_files if not path.is_file()]
        if absent:
            raise FileNotFoundError(f"{len(absent)} listed images are not in {fits_dir}: "
                                    + ", ".join(absent[:20]))
    else:
        fits_files = find_fits_files(fits_dir)

    if not fits_files:
        print(f"No FITS files found in {fits_dir}")
        return

    if args.workers == 1:
        skipped = []
        for fits_file in fits_files:
            print(f"\nProcessing {fits_file}...")
            summary = pipeline(fits_file, args, output_dir, ephemerides)
            if "skipped" in summary:
                skipped.append((Path(fits_file).name, summary["skipped"]))
            print("")
        if args.header_only:
            write_skipped(output_dir, skipped)
        return
    run_parallel(fits_files, args, output_dir, workdir)


if __name__ == "__main__":
    main()