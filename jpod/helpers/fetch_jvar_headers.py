"""Download only the headers of J-VAR / J-PLUS images, or the full files of a few.

A T80Cam .fz image is ~70-100 MB, but everything j-pod reads with
--header-only (WCS, DATE-OBS, EXPTIME, filter, FWHM, MAGLIM, ZP) sits in the
first ~46 KB: an empty primary HDU and the header of the compressed IMAGE HDU.
In header mode this script reads the download stream only until the end of
that header, closes the connection, and saves those bytes as <name>.fz. It needs
no HTTP Range support on the server: the transfer simply stops early.

Such a header-only file is read by j-pod-index, j-pod-propagate and
`j-pod --header-only` exactly like the full image (astropy only warns that the
file is truncated). It has no pixels, so --savefig, full mode (without
--header-only) and j-pod-cutouts need the full file: fetch it with --full,
under the same name, for the images that have an object in them.

The headers served by the archive have no MAGLIM/ZP: edit_jvar_header.py adds
them from the calibration CSV. That script edits files in place, which a
header-only file does not allow, so pass the CSV here with --calibration and
the same cards are written while the header is saved.

Workflow:

  # 1. headers of every image in the web-interface listing (~46 KB each)
  python -m jpod.helpers.fetch_jvar_headers --list jvar_query.csv \\
      --url "https://.../get_fits?id={id}" --out headers/ \\
      --calibration jvar_t80cam_calibrated_images.csv --cookies cookies.txt
  # 2. propagate and run on the headers alone
  j-pod-propagate --images headers/ ...
  j-pod -d headers/ -e <ephemerides>.parquet --header-only -j 4
  # 3. full files only for the images with an overlapping object
  python -m jpod.helpers.fetch_jvar_headers --list output/tables \\
      --url "https://.../get_fits?id={id}" --names-from jvar_query.csv \\
      --out full/ --full --calibration jvar_t80cam_calibrated_images.csv

--url is a Python format string. {name} is the image name without extension;
with a CSV list, every column of the row is available too ({id}, {namered}...).
"""
import argparse
import csv
import http.cookiejar
import shutil
import sys
import urllib.request
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from .edit_jvar_header import apply_calibration

BLOCK = 2880
CARD = 80
CHUNK = 64 * 1024
NAME_COLUMNS = ("namered", "image", "filename", "name", "file")
EXTENSIONS = (".fits.fz", ".fits.gz", ".fits", ".fz", ".fit")


def image_stem(name):
    """Image name without directory, extension or a trailing _results.csv."""
    name = Path(str(name).strip()).name
    if name.endswith("_results.csv"):
        name = name[: -len("_results.csv")]
    for ext in EXTENSIONS:
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


# ---------------------------------------------------------------------------
# FITS header parsing on a byte stream
# ---------------------------------------------------------------------------
def _parse_header(buf, start):
    """(header, end offset) of the header starting at `start`, or None if
    `buf` does not reach its END card yet."""
    pos = start
    while pos + BLOCK <= len(buf):
        block = buf[pos:pos + BLOCK]
        pos += BLOCK
        for k in range(0, BLOCK, CARD):
            if block[k:k + 8] == b"END     ":
                text = buf[start:pos].decode("ascii", errors="replace")
                return fits.Header.fromstring(text), pos
    return None


def _data_size(header):
    """Bytes of the data unit following `header`, padded to whole blocks."""
    naxis = int(header.get("NAXIS", 0))
    if naxis == 0:
        return 0
    n = int(np.prod([int(header[f"NAXIS{i}"]) for i in range(1, naxis + 1)], dtype=np.int64))
    size = abs(int(header["BITPIX"])) // 8 * int(header.get("GCOUNT", 1)) * (n + int(header.get("PCOUNT", 0)))
    return -(-size // BLOCK) * BLOCK


def _is_image_header(header):
    if header.get("ZIMAGE", False):
        return int(header.get("ZNAXIS", 0)) >= 2
    xtension = str(header.get("XTENSION", "IMAGE")).strip().upper()
    return xtension == "IMAGE" and int(header.get("NAXIS", 0)) >= 2


def header_bytes(stream, max_bytes):
    """Read `stream` until the end of the first image header (plain or
    tile-compressed) and return (bytes up to there, start of that header).
    A gzip-compressed stream is decompressed on the fly."""
    raw = stream.read(CHUNK)
    if raw[:2] == b"\x1f\x8b":
        inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = bytearray(inflate.decompress(raw))
        more = lambda: inflate.decompress(stream.read(CHUNK))  # noqa: E731
    else:
        buf = bytearray(raw)
        more = lambda: stream.read(CHUNK)  # noqa: E731
    if not buf.startswith(b"SIMPLE  ="):
        snippet = bytes(buf[:200]).decode("utf-8", errors="replace").replace("\n", " ")
        raise ValueError(f"not a FITS file (a login page or an error?): {snippet!r}")
    pos = 0
    while True:
        parsed = _parse_header(buf, pos)
        if parsed is None:
            if len(buf) > max_bytes:
                raise ValueError(f"no image header in the first {max_bytes} bytes")
            chunk = more()
            if not chunk:
                raise ValueError("file ended before an image header")
            buf += chunk
            continue
        header, end = parsed
        if _is_image_header(header):
            return bytes(buf[:end]), pos
        pos = end + _data_size(header)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def make_opener(cookies, extra_headers):
    handlers = []
    if cookies:
        jar = http.cookiejar.MozillaCookieJar(str(cookies))
        jar.load(ignore_discard=True, ignore_expires=True)
        handlers.append(urllib.request.HTTPCookieProcessor(jar))
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", "j-pod-fetch")] + list(extra_headers)
    return opener


def calibrated(stub, image_start, row, label):
    """The stub with the calibration row written into its image header."""
    header = fits.Header.fromstring(stub[image_start:].decode("ascii", errors="replace"))
    header["EXTNAME"] = "IMAGE"
    apply_calibration(header, row, label)
    return stub[:image_start] + header.tostring().encode("ascii")


def fetch_one(opener, url, out_path, full, calib_row, max_bytes, timeout):
    """Download one image (header only, or the whole file) to out_path.
    Returns the number of bytes received."""
    tmp = out_path.with_name(out_path.name + ".part")
    with opener.open(url, timeout=timeout) as response:
        if full:
            with open(tmp, "wb") as handle:
                shutil.copyfileobj(response, handle, CHUNK)
            received = tmp.stat().st_size
            if calib_row is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with fits.open(tmp, mode="update") as hdul:
                        k = 1 if len(hdul) > 1 else 0
                        hdul[k].header["EXTNAME"] = "IMAGE"
                        apply_calibration(hdul[k].header, calib_row, out_path.name)
        else:
            stub, image_start = header_bytes(response, max_bytes)
            received = len(stub)
            if calib_row is not None:
                stub = calibrated(stub, image_start, calib_row, out_path.name)
            tmp.write_bytes(stub)
    tmp.replace(out_path)
    return received


def read_list(path, names_from=None):
    """Rows (dicts) of the images to fetch, each with 'name' (stem).

    `path` is a CSV (name column auto-detected), a text file with one name per
    line, or a directory of j-pod result tables (<image>_results.csv). With
    `names_from` (a CSV), the URL fields of each name are taken from that CSV."""
    path = Path(path)
    if path.is_dir():
        rows = [{"name": image_stem(p.name)} for p in sorted(path.glob("*_results.csv"))]
    elif path.suffix == ".csv":
        rows = _csv_rows(path)
    else:
        rows = [{"name": image_stem(line)} for line in path.read_text().splitlines() if line.strip()]
    if names_from is not None:
        lookup = {row["name"]: row for row in _csv_rows(Path(names_from))}
        missing = [row["name"] for row in rows if row["name"] not in lookup]
        if missing:
            raise KeyError(f"{len(missing)} names are not in {names_from}: {', '.join(missing[:10])}")
        rows = [lookup[row["name"]] for row in rows]
    return rows


def _csv_rows(path):
    with open(path, newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        rows = list(csv.DictReader(handle, dialect=dialect))
    if not rows:
        raise ValueError(f"{path} has no rows")
    columns = {c.strip().lower(): c for c in rows[0]}
    name_col = next((columns[c] for c in NAME_COLUMNS if c in columns), None)
    if name_col is None:
        raise ValueError(f"{path}: no image-name column (looked for {', '.join(NAME_COLUMNS)}); "
                         f"columns are {', '.join(rows[0])}")
    return [{**{k.strip(): v.strip() for k, v in row.items() if k}, "name": image_stem(row[name_col])}
            for row in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download only the FITS headers of images (or, with --full, the whole files).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--list", required=True, type=Path,
                        help="Images: a CSV export of the web interface, a text file (one name per "
                             "line) or a j-pod output/tables directory")
    parser.add_argument("--names-from", type=Path, default=None,
                        help="CSV with the URL fields of each image, when --list holds names only")
    parser.add_argument("--url", required=True,
                        help="Download URL template, e.g. 'https://host/get_fits?id={id}'")
    parser.add_argument("--out", required=True, type=Path, help="Output folder")
    parser.add_argument("--suffix", default=".fz",
                        help="Extension of the saved files (default .fz). Keep the extension of "
                             "the real files: the ephemeris dataset is keyed by the file name")
    parser.add_argument("--full", action="store_true", help="Download the whole files")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="jvar_t80cam_calibrated_images.csv: write MAGLIM, ZP, ... as "
                             "edit_jvar_header.py does")
    parser.add_argument("--cookies", type=Path, default=None,
                        help="cookies.txt (Netscape format, exported from a logged-in browser)")
    parser.add_argument("--http-header", action="append", default=[],
                        help="Extra request header 'Name: value' (repeatable)")
    parser.add_argument("-j", "--workers", type=int, default=4, help="Parallel downloads (default 4)")
    parser.add_argument("--overwrite", action="store_true", help="Replace files already in --out")
    parser.add_argument("--max-bytes", type=int, default=4 * 1024 * 1024,
                        help="Give up on a header not found in this many bytes (default 4 MiB)")
    parser.add_argument("--timeout", type=float, default=120, help="Seconds per request (default 120)")
    args = parser.parse_args(argv)

    rows = read_list(args.list, args.names_from)
    calib = None
    if args.calibration is not None:
        table = pd.read_csv(args.calibration)
        table = table.assign(_stem=table["namered"].map(image_stem))
        calib = {row["_stem"]: row for _, row in table.iterrows()}
    extra = [tuple(part.strip() for part in h.split(":", 1)) for h in args.http_header]
    opener = make_opener(args.cookies, extra)
    args.out.mkdir(parents=True, exist_ok=True)

    jobs, n_existing, no_calib = [], 0, []
    for row in rows:
        out_path = args.out / f"{row['name']}{args.suffix}"
        if out_path.exists() and not args.overwrite:
            n_existing += 1
            continue
        calib_row = None
        if calib is not None:
            calib_row = calib.get(row["name"])
            if calib_row is None:
                no_calib.append(row["name"])
        try:
            url = args.url.format(**row)
        except KeyError as exc:
            raise KeyError(f"--url needs {exc}, which is not a column of {args.list}") from None
        jobs.append((row["name"], url, out_path, calib_row))
    mode = "full files" if args.full else "headers"
    print(f"{len(rows)} images listed; {n_existing} already in {args.out}; fetching {len(jobs)} {mode}.")
    if no_calib:
        print(f"{len(no_calib)} images are not in {args.calibration}: saved without MAGLIM/ZP "
              "(--header-only will skip them).")

    failures, total = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, opener, url, out_path, args.full, calib_row,
                               args.max_bytes, args.timeout): (name, url)
                   for name, url, out_path, calib_row in jobs}
        for k, future in enumerate(as_completed(futures), start=1):
            name, url = futures[future]
            try:
                total += future.result()
            except Exception as exc:
                failures.append((name, url, f"{type(exc).__name__}: {exc}"))
                print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}, {total / 1e6:.1f} MB received, {len(failures)} failed", flush=True)
    if failures:
        path = args.out / "fetch_failed.csv"
        pd.DataFrame(failures, columns=["image", "url", "error"]).to_csv(path, index=False)
        print(f"ERROR: {len(failures)} downloads failed (see {path}).")
        sys.exit(1)


if __name__ == "__main__":
    main()
