"""Find asteroids in FITS images with a selected provider and enrich via Horizons."""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
 
import numpy as np
from astropy.time import Time

import time
import json
 
from . import __version__
from .errors_log import ErrorsLog
from .horizons import enrich_with_horizons, set_cache_db
from .image_geometry import (
    add_ellipse_image_angle,
    filter_in_image,
    image_orientation,
    load_image,
    describe_time,
    describe_units,
    search_radius,
    compute_trail_length,
)
from .providers import (
    PROVIDER_ERRORS,
    ProviderQueryError,
    query_mpc_identification,
    query_skybot,
)
from .plotting import plot_field, plot_cutouts
from .detection import add_detection_probability
from .trailing_loss import add_trailing_loss
from .output import save_table_csv
from .config import (
    MARGIN,
    OBSCODES_JSON,
    OUTPUT_COLUMNS,
    ZOOM_HALF_SIZE,
    resolve_v50_catalog_dir,
)
from .photometric_calibration import (
    calculate_limiting_magnitude,
    determine_zero_point,
    is_v_filter,
)
from .image_analysis import measure_image

ZOOM_OBJECTS = ["2002 LE46", "2001 QY177","2020 UL3"]


DATE_OBS = None         # None: read it from the header, or force it
TIME_REFERENCE = None   # what DATE-OBS (or similar keywords) means: "start", "mid" or "end" of the exposure


def resolve_path(path, workdir, default_subdir=None):
    """
    Resolves path:
    - If path is absolute, it is used as-is.
    - If path is relative, it is joined with the working directory.
    - If path is None, it defaults to workdir / default_subdir.
    """
    if path is None:
        return (workdir / default_subdir).resolve() if default_subdir else workdir.resolve()
    
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    else:
        return (workdir / p).resolve()


def _ensure_pixel_trail_length(info, table):
    """Restore the pixel trail column if a downstream step removed it."""
    if "trail_length [px]" not in table.colnames:
        print(
            "Warning: pixel trail length is missing; recalculating trail lengths "
            "before saving."
        )
        compute_trail_length(info, table)


def _positive_float(value: str) -> float:
    """Parse a finite positive CLI value such as the SNR threshold."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not np.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def create_parser() -> argparse.ArgumentParser:
    """Parsing CLI arguments."""

    # project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)

    parser.add_argument("-w", "--workdir", type=Path, default=None, help="Working directory. Defaults to the current folder")

    parser.add_argument("-d", "--dir", type=Path, default=None, help="FITS files directory")
    parser.add_argument("-f", "--file", type=Path, default=None, help="FITS file name with extension. Use if you want to process a single file.\n" 
                        +"Default parent directory is the data directory")
    parser.add_argument("--output_dir", type=Path, default=None, help="Output directory")

    parser.add_argument("-obs", "--observatory", type=str, default=None,
                        help="Fallback observatory code when header/site lookup finds none")
    parser.add_argument(
        "--provider",
        choices=("mpc", "skybot"),
        default="skybot",
        help="Small-body discovery provider (default: skybot)",
    )
    parser.add_argument(
        "--vlim",
        type=float,
        default=21.5,
        help="Fallback limiting magnitude if an automatic V-band estimate is unavailable",
    )
    parser.add_argument(
        "--snr",
        type=_positive_float,
        default=5.0,
        help="SNR threshold for the automatic sky-noise limiting magnitude (default: 5)",
    )
    parser.add_argument("--sigmav", type=float, default=0.5, help="Standard deviation of the magnitude")
    parser.add_argument("--pmin", type=float, default=0.05, help="Minimum detection probability")
    parser.add_argument("--magnify", type=float, default=1.0, help="Magnification factor for the ellipses in the plots")

    parser.add_argument("--no-cache", action="store_true", default=False, help="Disable local cache and force fresh API queries.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Relative path of the JPL cache DB.\n" 
                        + "Specify the file name too: the extension must be .db.\n"
                        + "Defaults to <workdir>/database/jpl_horizons_cache.db")

    parser.add_argument("--savefig", action="store_true", default=False, help="Save the plots as PNG files")
    parser.add_argument("--printtable", action="store_true", default=False, help="Print the complete table of results")

    parser.add_argument(
        "-V", "--version", 
        action="version", 
        version=f"%(prog)s {__version__}", help="Show the version of the program and exit"
    )

    return parser

def pipeline(fits_file: str, args: argparse.Namespace, output_dir: Path):

    prefix = Path(fits_file).stem
    # 1. Load the FITS image and resolve its WCS, observatory code, and times
    #    before making any provider requests.
    info = load_image(
        fits_file, args.observatory, TIME_REFERENCE, DATE_OBS, OBSCODES_JSON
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
    # 2.2 Measure the image properties: background, FWHM, detected stars, and aperture fluxes.
    measurements = measure_image(info)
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
    # 2.3 Determine the limiting magnitude for the image, either from the header or by estimating it from the image itself (if ZP is present or the image is in V-filter).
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

    # 3. Discover small bodies; both adapters return the shared provider schema.
    #    A provider failure (HTTP error, timeout, unparsable response) is
    #    re-raised as ProviderQueryError so main() can log this image and move
    #    on; nothing has been written to disk for this image at this point.
    radius = search_radius(info, MARGIN)
    provider_name = "MPC MPChecker" if args.provider == "mpc" else "SkyBoT"
    query = {
        "obs_code": info.observatory_code,
        "epoch_utc": Time(info.start_obs).utc.isot,
        "ra_deg": f"{info.center.ra.deg:.5f}",
        "dec_deg": f"{info.center.dec.deg:+.5f}",
        "radius": f"{radius}",
    }
    try:
        if args.provider == "mpc":
            print(
                f"Querying MPC MPChecker for minor planets in the image field "
                f"in a radius of {radius}...",
                flush=True,
            )
            table = query_mpc_identification(info, radius)
        else:
            print(
                f"Querying SkyBoT for small bodies in the image field "
                f"in a radius of {radius}...",
                flush=True,
            )
            table = query_skybot(
                info.center, radius, info.start_obs, info.observatory_code
            )
    except PROVIDER_ERRORS as exc:
        raise ProviderQueryError(provider_name, exc, query) from exc
    if len(table) == 0:
        print("No small bodies found in this field of view.")
        return 0, 0, 0

    # 4. Enrich candidates with Horizons data, then keep the image-overlapping
    #    objects and measure their projected trail lengths.
    table = enrich_with_horizons(
        table,
        info.start_obs, info.end_obs, info.observatory_code,
        use_cache = not args.no_cache
    )
    objs_field = len(table)

    add_ellipse_image_angle(table, info.wcs)
    table = filter_in_image(table, info)
    objs_retained = len(table)

    compute_trail_length(info, table)
    add_trailing_loss(table, fwhm_pixels, a=0.42, b=0.0)  # detection loss with a PSF-like filter
    if fwhm_pixels is None:
        print(
            "Trailing-loss correction unavailable; magnitude probabilities "
            "will use the unadjusted V magnitude."
        )
    print(f"\n{len(table)} objects overlap the image.")
    if len(table) == 0:
        return objs_field, objs_retained, 0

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

    return objs_field, objs_retained, n_surv

def main():

    time_res = {}

    time_main_in = time()

    args = create_parser().parse_args()

    workdir = args.workdir.resolve() if args.workdir else Path.cwd()

    if args.cache_dir is not None:
        cache_db = resolve_path(args.cache_dir, workdir)
    else:
        (workdir / "database").mkdir(exist_ok=True) # create if not exist
        cache_db = workdir / "database/jpl_horizons_cache.db"
    set_cache_db(cache_db)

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

    json_path = Path("/media/gbertinelli/wd-gbertine/jvar/rSDSS/dr1/output")
    file_name = f"{len(fits_files)}_timing_results.json"
    json_file = json_path / file_name

    run_started = datetime.now(timezone.utc)
    errors_log = ErrorsLog(
        output_dir / f"failed_images_{run_started:%Y%m%dT%H%M%SZ}.txt",
        header_lines=[
            f"j-pod {__version__}",
            f"run started (UTC): {run_started.isoformat(timespec='seconds')}",
            f"command: {' '.join(sys.argv)}",
            f"provider: {args.provider}",
        ],
    )

    for fits_file in fits_files:
        time_in_file = time()
        print(f"\nProcessing {fits_file}...")
        try:
            objs_field, objs_retained, objs_survived = pipeline(
                fits_file, args, output_dir
            )
        except ProviderQueryError as exc:
            errors_log.record(fits_file, exc)
            print(
                f"\nERROR: {exc}\n"
                f"Skipping {Path(fits_file).name}; logged in {errors_log.path}",
                flush=True,
            )
        print("")
        time_tot_file = time() - time_in_file

        time_res[fits_file.name] = {
            "file_time": time_tot_file,
            "objs_field": objs_field,
            "objs_retained": objs_retained,
            "objs_survived": objs_survived,
        }
        with json_file.open("w") as f:
            json.dump(time_res, f, indent=4)

    time_main_tot = time() - time_main_in

    time_res = {
        "main": {
            "main_time": time_main_tot,
            "n_files": len(fits_files),
        },
        **time_res,
    }

    with json_file.open("w") as f:
        json.dump(time_res, f, indent=4)

    if errors_log.n_failures:
        print(
            f"{errors_log.n_failures} of {len(fits_files)} images failed at the "
            f"provider query and have NO results. See {errors_log.path}"
        )
        sys.exit(1)  # non-zero exit status so scripts notice the partial run

if __name__ == "__main__":
    main()
