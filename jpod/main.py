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

import numpy as np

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
    OBSCODES_JSON,
    OUTPUT_COLUMNS,
    TIME_REFERENCE,
    ZOOM_HALF_SIZE,
    ZOOM_OBJECTS,
    resolve_v50_catalog_dir,
)
from .photometric_calibration import (
    calculate_limiting_magnitude,
    determine_zero_point,
    is_v_filter,
)
from .image_analysis import measure_image
from .ephemeris_dataset import load_ephemeris_dataset


def _ensure_pixel_trail_length(info, table):
    """Restore the pixel trail column if a downstream step removed it."""
    if "trail_length [px]" not in table.colnames:
        print(
            "Warning: pixel trail length is missing; recalculating trail lengths "
            "before saving."
        )
        compute_trail_length(info, table)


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
    #    (coarse cut already applied); the exposure times are checked against it.
    table = ephemerides.table_for_image(
        Path(fits_file).name, info.start_obs, info.end_obs
    )
    print(f"{len(table)} NEAs from the ephemeris dataset are near this field.")
    if len(table) == 0:
        return {"near": 0, "overlap": 0, "expected": 0.0}
    n_near = len(table)

    # 2.3 Keep image-overlapping objects (start/end position or 3-sigma ellipse).
    #    Needs only the WCS, so it runs before the costly image measurement:
    #    an image with no overlapping NEA is not measured (it writes no table).
    add_ellipse_image_angle(table, info.wcs)
    table = filter_in_image(table, info)
    print(f"\n{len(table)} objects overlap the image.")
    if len(table) == 0:
        return {"near": n_near, "overlap": 0, "expected": 0.0}

    # 3.1 Image properties. With --header-only, and when the header gives both the
    #     FWHM and the limiting magnitude, they are taken from the header and the
    #     pixels are not measured. Otherwise: measure background, FWHM, stars and
    #     aperture fluxes (the header FWHM is then checked against the image).
    header_fwhm_usable = (
        info.header_fwhm is not None
        and np.isfinite(info.header_fwhm)
        and info.header_fwhm > 0
    )
    header_only = args.header_only and header_fwhm_usable and info.header_lim_mag is not None
    if args.header_only and not header_only:
        print("--header-only: the header lacks a usable FWHM or limiting magnitude; "
              "measuring the image instead.")
        if info.data is None:
            info = load_image(
                fits_file, args.observatory, TIME_REFERENCE, DATE_OBS, OBSCODES_JSON
            )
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
            "profiles. Continuing without trailing-loss correction and using "
            "--vlim."
        )
    # 3.2 Determine the limiting magnitude for the image, either from the header or by estimating it from the image itself (if ZP is present or the image is in V-filter).
    m_lim =info.header_lim_mag
    v_lim = args.vlim
    if m_lim is not None:
        print(f"Header limiting magnitude: {m_lim:.2f} (filter: {info.filter_name})")
    else: 
        # Try to estimate limiting magnitude from the image if possible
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
                        f"FWHM aperture: {limiting_magnitude.sky_noise_per_second:.3f} "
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
            else:
                print(
                    f"Automatic V_lim is currently supported only for V-band "
                    f"images. Continuing with --vlim={v_lim:.2f}.",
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
    add_trailing_loss(table, fwhm_pixels, a=0.42, b=0.0)  # detection loss with a PSF-like filter
    if fwhm_pixels is None:
        print(
            "Trailing-loss correction unavailable; magnitude probabilities "
            "will use the unadjusted V magnitude."
        )

    # 5. Combine positional and magnitude probabilities into the final score.
    add_detection_probability(table, info, v_lim, m_lim, args.sigmav)
    survivors = np.asarray(table["P_det"], dtype=float) >= args.pmin
    table["detectable"] = survivors
    n_surv = int(survivors.sum())
    print(f"{n_surv} of {len(table)} objects have P_det >= {args.pmin}"
          f"(V_lim = {v_lim}, sigma_V = {args.sigmav})")
    print(f"Expected number of detections: {np.nansum(table['P_det']):.2f}")
    table.sort("P_det", reverse=True) # sort by P_det desc
    survivors = np.asarray(table["detectable"], dtype=bool) #rebuilt after sorting



    # 6. Render candidate and detection-probability plots.
    if args.savefig:
        plot_field(
            info,
            table, 
            angle_north,
            angle_east, 
            magnify=args.magnify,
            object_class="NEA",
            survivors=None,
            show=False,
            title = None,
            output_dir=output_dir / "plots",
            output_file=f"{prefix}_candidates.png" if args.savefig else None,
            V_lim=m_lim if m_lim is not None else v_lim,
            P_min=args.pmin
            )
        plot_field(
            info, 
            table, 
            angle_north, 
            angle_east, 
            magnify=args.magnify, 
            object_class=None,
            survivors=survivors, 
            show=False,
            title = None,
            output_dir=output_dir / "plots",
            output_file=f"{prefix}_survivors.png" if args.savefig else None,
            V_lim=m_lim if m_lim is not None else v_lim,
            P_min=args.pmin
            )
        if ZOOM_OBJECTS:
            plot_cutouts(
                info, 
                table, 
                ZOOM_OBJECTS, 
                ZOOM_HALF_SIZE, 
                output_dir = output_dir / "plots",
                output_file=f"{prefix}_zoom.png" if args.savefig else None,
                show=False 
                )   
        #plt.show()

    # 7. Save only the compact, user-facing result columns to CSV.
    _ensure_pixel_trail_length(info, table)
    csv_file = f"{prefix}_results.csv"
    save_table_csv(table, output_dir / "tables", csv_file, OUTPUT_COLUMNS)
    print(f"\nTable saved to {output_dir}/tables/{csv_file}")
    if args.printtable:
        print("\n--- Complete target results ---")
        table[OUTPUT_COLUMNS].pprint_all()
    return {"near": n_near, "overlap": len(table),
            "expected": float(np.nansum(table["P_det"]))}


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
    failures, expected_total, n_with_overlap = [], 0.0, 0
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
                if summary["overlap"]:
                    n_with_overlap += 1
                    expected_total += summary["expected"]
            if k % 100 == 0 or k == len(fits_files):
                print(f"  {k}/{len(fits_files)} images, {n_with_overlap} with overlapping NEAs, "
                      f"{len(failures)} failed, {(time.perf_counter() - started) / 60:.1f} min",
                      flush=True)
    print(f"Expected number of detections, all images: {expected_total:.2f}")
    if failures:
        failed_path = output_dir / "failed_images.csv"
        with open(failed_path, "w") as handle:
            handle.write("image,error\n")
            for name, error in failures:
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

    output_dir.mkdir(parents=True, exist_ok=True) # create if not exist
    (output_dir / "plots").mkdir(exist_ok=True) # create if not exist
    (output_dir / "tables").mkdir(exist_ok=True)

    fits_files = (
        [fits_dir / args.file]
        if args.file
        else sorted(
            path
            for pattern in ("*.fits", "*.fz")
            for path in fits_dir.glob(pattern)
        )
    )

    if not fits_files:
        print(f"No FITS files found in {fits_dir}")
        return

    if args.workers == 1:
        for fits_file in fits_files:
            print(f"\nProcessing {fits_file}...")
            pipeline(fits_file, args, output_dir, ephemerides)
            print("")
        return
    run_parallel(fits_files, args, output_dir, workdir)

if __name__ == "__main__":
    main()