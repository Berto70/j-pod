"""Download only the headers of J-VAR / J-PLUS images, or the full files of a few.

A T80Cam .fz image is ~70-100 MB, but everything j-pod reads with
--header-only (WCS, DATE-OBS, EXPTIME, filter, FWHM, MAGLIM, ZP) sits in the
first ~46 KB: an empty primary HDU and the header of the compressed IMAGE HDU.
In header mode this script reads the download stream only until the end of
that header, closes the connection, and saves those bytes under the file's name. It needs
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

Workflow (J-VAR DR1: HTTP login, as with wget --user --ask-password):

  # 1. headers of every image: --list is the archive's reduced-image search CSV,
  #    or a .txt with one download link per line (as given to wget -i)
  python -m jpod.helpers.fetch_jvar_headers --list jvar_links.txt \\
      --out headers/ --user <user> --ask-password \\
      --calibration jvar_t80cam_calibrated_images.csv
  # 2. propagate and run on the headers alone
  j-pod-propagate --images headers/ ...
  j-pod -d headers/ -e <ephemerides>.parquet --header-only -j 4
  # 3. full files only for the images with an overlapping object (a result
  #    table); their links come from the search CSV (Rc_id) and the default --url
  python -m jpod.helpers.fetch_jvar_headers --list output/tables \\
      --names-from reduced_images_search.csv --out full/ --full --user <user> --ask-password \\
      --calibration jvar_t80cam_calibrated_images.csv

Files are named as the server names them (Content-Disposition, like wget
--content-disposition), so a header-only file and the full image have the same
name and the ephemeris dataset matches both. Without that header the name is
the image name plus --suffix.

--url is a Python format string. {name} is the image name without extension;
with a CSV list, every column of the row is available too ({Rc_id}, {Name}...).
With a .txt list of links, --url is not needed.
"""
import argparse
import csv
import getpass
import http.cookiejar
import os
import re
import shutil
import ssl
import sys
import urllib.parse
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
RANGE_BYTES = 512 * 1024   # asked for in header mode; a T80Cam header needs ~46 KB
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
                raise ValueError(f"file ended after {len(buf)} bytes, before an image header")
            buf += chunk
            continue
        header, end = parsed
        if _is_image_header(header):
            return bytes(buf[:end]), pos
        pos = end + _data_size(header)


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def make_opener(cookies, extra_headers, user=None, password=None, verify=True, urls=()):
    handlers = []
    if cookies:
        jar = http.cookiejar.MozillaCookieJar(str(cookies))
        jar.load(ignore_discard=True, ignore_expires=True)
        handlers.append(urllib.request.HTTPCookieProcessor(jar))
    if user is not None:
        # HTTP basic login (wget --user/--password), sent with every request to
        # the hosts of the download links (and to no other host).
        passwords = urllib.request.HTTPPasswordMgrWithPriorAuth()
        for site in sorted({"{0.scheme}://{0.netloc}/".format(urllib.parse.urlsplit(u)) for u in urls}):
            passwords.add_password(None, site, user, password or "", is_authenticated=True)
        handlers.append(urllib.request.HTTPBasicAuthHandler(passwords))
    if not verify:
        # wget --no-check-certificate: the server's certificate is not checked.
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        handlers.append(urllib.request.HTTPSHandler(context=context))
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", "j-pod-fetch")] + list(extra_headers)
    return opener


def served_name(response):
    """File name from the Content-Disposition header, or None."""
    disposition = response.headers.get("Content-Disposition", "")
    match = re.search(r"filename\*\s*=\s*[^']*'[^']*'([^;]+)", disposition)
    if match:
        return Path(urllib.parse.unquote(match.group(1).strip().strip('"'))).name
    match = re.search(r'filename\s*=\s*"?([^";]+)"?', disposition)
    return Path(match.group(1).strip()).name if match else None


def calibrated(stub, image_start, row, label):
    """The stub with the calibration row written into its image header."""
    header = fits.Header.fromstring(stub[image_start:].decode("ascii", errors="replace"))
    header["EXTNAME"] = "IMAGE"
    apply_calibration(header, row, label)
    return stub[:image_start] + header.tostring().encode("ascii")


def fetch_one(opener, url, name, out_dir, suffix, full, calib, overwrite, max_bytes, timeout):
    """Download one image (header only, or the whole file) into out_dir.
    Returns (file name, bytes received; 0 if the file was already there)."""
    request = urllib.request.Request(url)
    if not full:
        # Servers that honour Range send only these bytes; the others stream the
        # whole file, and the connection is closed after the header.
        request.add_header("Range", f"bytes=0-{RANGE_BYTES - 1}")
    with opener.open(request, timeout=timeout) as response:
        file_name = served_name(response) or (f"{name}{suffix}" if name else None)
        if file_name is None:
            raise ValueError("the server gave no file name (Content-Disposition) and the list "
                             "has no image name for this link")
        out_path = out_dir / file_name
        if out_path.exists() and not overwrite:
            return file_name, 0
        calib_row = None if calib is None else calib.get(image_stem(file_name))
        tmp = out_path.with_name(out_path.name + ".part")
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
                        apply_calibration(hdul[k].header, calib_row, file_name)
        else:
            stub, image_start = header_bytes(response, max_bytes)
            received = len(stub)
            if calib_row is not None:
                stub = calibrated(stub, image_start, calib_row, file_name)
            tmp.write_bytes(stub)
    tmp.replace(out_path)
    return file_name, received


def read_list(path, names_from=None):
    """Rows (dicts) of the images to fetch, each with 'name' (stem).

    `path` is a CSV (name column auto-detected), a text file with one name per
    line, a text file with one download link per line (row['url']; the name
    is then known only from the server's answer), or a directory of j-pod
    result tables (<image>_results.csv). With
    `names_from` (a CSV), the URL fields of each name are taken from that CSV."""
    path = Path(path)
    if path.is_dir():
        rows = [{"name": image_stem(p.name)} for p in sorted(path.glob("*_results.csv"))]
    elif path.suffix == ".csv":
        rows = _csv_rows(path)
    else:
        rows = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if re.match(r"https?://", line):
                # a download link: the name comes from the server's response
                rows.append({"name": "", "url": line})
            else:
                rows.append({"name": image_stem(line)})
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


JVAR_DR1_URL = "https://archive.cefca.es/catalogues/vo/siap/jvar-dr1/reduced/get_fits?id={Rc_id}"
PASSWORD_ENV = "JPOD_ARCHIVE_PASSWORD"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download only the FITS headers of images (or, with --full, the whole files).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--list", required=True, type=Path,
                        help="Images: the archive's search CSV, a .txt with one download link (or "
                             "image name) per line, or a j-pod output/tables directory")
    parser.add_argument("--names-from", type=Path, default=None,
                        help="CSV with the URL fields of each image, when --list holds names only")
    parser.add_argument("--url", default=JVAR_DR1_URL,
                        help="Download URL template for lists of names or CSV rows "
                             f"(default: J-VAR DR1 reduced images, {JVAR_DR1_URL})")
    parser.add_argument("--out", required=True, type=Path, help="Output folder")
    parser.add_argument("--suffix", default=".fz",
                        help="Extension added to the image name when the server gives no file "
                             "name (default .fz)")
    parser.add_argument("--full", action="store_true", help="Download the whole files")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="jvar_t80cam_calibrated_images.csv: write MAGLIM, ZP, ... as "
                             "edit_jvar_header.py does")
    parser.add_argument("--user", default=None, help="Archive user name (HTTP login, as wget --user)")
    parser.add_argument("--ask-password", action="store_true",
                        help=f"Prompt for the password (otherwise it is read from ${PASSWORD_ENV})")
    parser.add_argument("--no-check-certificate", action="store_true",
                        help="Do not check the server's TLS certificate (as wget --no-check-certificate)")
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
    password = None
    if args.user is not None:
        password = (getpass.getpass(f"Password for {args.user}: ") if args.ask_password
                    else os.environ.get(PASSWORD_ENV))
        if password is None:
            raise ValueError(f"--user needs --ask-password or ${PASSWORD_ENV}")
    args.out.mkdir(parents=True, exist_ok=True)

    # Images already in --out are skipped before any request when their name is
    # known; a bare link is skipped once the server has named the file.
    present = set() if args.overwrite else {
        image_stem(p.name) for p in args.out.iterdir() if not p.name.endswith(".part")}
    jobs, n_existing = [], 0
    for row in rows:
        if row["name"] and row["name"] in present:
            n_existing += 1
            continue
        url = row.get("url")
        if url is None:
            try:
                url = args.url.format(**row)
            except KeyError as exc:
                raise KeyError(f"--url needs {exc}, which is not a column of "
                               f"{args.names_from or args.list}") from None
        jobs.append((row["name"], url))
    extra = [tuple(part.strip() for part in h.split(":", 1)) for h in args.http_header]
    opener = make_opener(args.cookies, extra, args.user, password, not args.no_check_certificate,
                         urls=[url for _, url in jobs])
    mode = "full files" if args.full else "headers"
    print(f"{len(rows)} images listed; {n_existing} already in {args.out}; "
          f"fetching {len(jobs)} {mode}.", flush=True)

    failures, total, n_skipped, no_calib = [], 0, 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, opener, url, name, args.out, args.suffix, args.full,
                               calib, args.overwrite, args.max_bytes, args.timeout): (name, url)
                   for name, url in jobs}
        for k, future in enumerate(as_completed(futures), start=1):
            name, url = futures[future]
            try:
                file_name, received = future.result()
            except Exception as exc:
                failures.append((name, url, f"{type(exc).__name__}: {exc}"))
                print(f"FAILED {name or url}: {type(exc).__name__}: {exc}", flush=True)
            else:
                total += received
                n_skipped += received == 0
                if calib is not None and image_stem(file_name) not in calib:
                    no_calib.append(file_name)
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}, {total / 1e6:.1f} MB received, "
                      f"{len(failures)} failed", flush=True)
    if n_skipped:
        print(f"{n_skipped} links named a file already in {args.out}: not downloaded again.")
    if no_calib:
        path = args.out / "not_in_calibration.txt"
        path.write_text("\n".join(sorted(no_calib)) + "\n")
        print(f"{len(no_calib)} images are not in {args.calibration}: saved without MAGLIM/ZP "
              f"(--header-only will skip them); listed in {path}.")
    if failures:
        path = args.out / "fetch_failed.csv"
        pd.DataFrame(failures, columns=["image", "url", "error"]).to_csv(path, index=False)
        print(f"ERROR: {len(failures)} downloads failed (see {path}).")
        sys.exit(1)


if __name__ == "__main__":
    main()
