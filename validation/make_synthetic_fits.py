"""Build synthetic T80Cam images from a header dump (the 'HDU 1' block of a
`fitsheader` listing): same header and WCS, Gaussian-noise pixels.

    python validation/make_synthetic_fits.py header_dump.txt out_dir [RA DEC]

With RA/DEC the WCS reference point (CRVAL1/2) is moved there, so a known
object can be placed in the field. Used only by the validation scripts.
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def header_from_dump(path):
    lines = Path(path).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("# HDU 1"))
    cards = []
    for line in lines[start + 1:]:
        if line.startswith("# HDU"):
            break
        if line.strip():
            cards.append(line.rstrip().ljust(80)[:80])
    header = fits.Header.fromstring("".join(cards))
    for key in ("SIMPLE", "EXTEND", "CHECKSUM", "DATASUM", "ZDITHER0"):
        header.remove(key, ignore_missing=True, remove_all=True)
    return header


def write_image(header, out, ra=None, dec=None, seed=0):
    header = header.copy()
    if ra is not None:
        header["CRVAL1"], header["CRVAL2"] = float(ra), float(dec)
    rng = np.random.default_rng(seed)
    data = rng.normal(224.0, 15.8, size=(header["NAXIS2"], header["NAXIS1"])).astype(np.float32)
    hdu = fits.CompImageHDU(data=data, header=header, name="IMAGE", compression_type="RICE_1")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(out, overwrite=True)


if __name__ == "__main__":
    dump, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    header = header_from_dump(dump)
    if len(sys.argv) == 5:
        write_image(header, out_dir / "synthetic_shifted.fz", float(sys.argv[3]), float(sys.argv[4]))
    else:
        write_image(header, out_dir / "synthetic_original.fz")
