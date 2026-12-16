"""Command-line interface helpers: argument parser and path resolution."""
import argparse
from pathlib import Path

import numpy as np

from . import __version__
from .config import OBSERVATORY_FALLBACK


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


def _sigmav(value: str):
    """--sigmav: a positive number (mag, the same for every pair) or 'model'."""
    if value == "model":
        return value
    try:
        return _positive_float(value)
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError("must be a positive number or 'model'") from exc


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
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)

    parser.add_argument("-w", "--workdir", type=Path, default=None, help="Working directory. Defaults to the current folder")

    parser.add_argument("-d", "--dir", type=Path, default=None, help="FITS files directory")
    images = parser.add_mutually_exclusive_group()
    images.add_argument("-f", "--file", type=Path, default=None, help="FITS file name with extension. Use if you want to process a single file.\n"
                        +"Default parent directory is the data directory")
    images.add_argument("--image-list", type=Path, default=None,
                        help="Process only the images named in this file (one name per line, or a CSV\n"
                        + "with an 'image' column such as skipped_images.csv); they must be in -d")
    parser.add_argument("--output_dir", type=Path, default=None, help="Output directory")
    parser.add_argument("-j", "--workers", type=int, default=1,
                        help="Images processed in parallel (default 1). A measured full T80Cam image\n"
                        + "needs ~5.5 GB of memory: use at most (free RAM in GB) / 6, unless --header-only")
    parser.add_argument("--header-only", action="store_true", default=False,
                        help="Take the FWHM and the limiting magnitude from the header (FWHM keyword\n"
                        + "and MAGLIM) without reading or measuring the pixels. Images whose header\n"
                        + "lacks the FWHM, MAGLIM, a zero point or a V_MINUS_FILTER colour for its\n"
                        + "filter are skipped and listed in <output_dir>/skipped_images.csv.\n"
                        + "Pixels are still read for --savefig.")

    parser.add_argument("-obs", "--observatory", type=str, default=OBSERVATORY_FALLBACK,
                        help="Observatory code for headers with neither a code nor a known site\n"
                        + f"(default {OBSERVATORY_FALLBACK}); must give the code the ephemeris dataset used")
    parser.add_argument(
        "-e", "--ephemerides",
        type=Path,
        required=True,
        help="Ephemeris dataset from j-pod-propagate (.parquet); relative to the workdir.\n"
        + "Its companion <name>_images.parquet must sit beside it.",
    )
    parser.add_argument(
        "--allow-incomplete-ephemerides",
        action="store_true",
        default=False,
        help="Use a dataset in which some objects failed to propagate",
    )
    parser.add_argument(
        "--vlim",
        type=float,
        default=21.5,
        help="Fallback limiting magnitude if no supported automatic estimate is available",
    )
    parser.add_argument(
        "--snr",
        type=_positive_float,
        default=5.0,
        help="SNR threshold for the automatic V-band sky-noise limit (default: 5); "
        "the native-filter limit is always 5 sigma (config.NATIVE_LIMIT_SNR)",
    )
    parser.add_argument("--sigmav", type=_sigmav, default=0.5,
                        help="Standard deviation (mag) of the predicted magnitude, the same for\n"
                        + "every pair (default 0.5), or 'model': per pair from H, G, phase angle\n"
                        + "and lightcurve (SIGMA_H_MAG ... in jpod/config.py)")
    parser.add_argument("--pmin", type=float, default=0.05, help="Minimum detection probability")
    parser.add_argument("--magnify", type=float, default=1.0, help="Magnification factor for the ellipses in the plots")


    parser.add_argument("--savefig", action="store_true", default=False, help="Save the plots as PNG files")
    parser.add_argument("--printtable", action="store_true", default=False, help="Print the complete table of results")

    parser.add_argument(
        "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}", help="Show the version of the program and exit"
    )

    return parser