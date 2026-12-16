"""Check the native-filter limit (images without MAGLIM) against the CEFCA depths.

    python validation/check_native_limit.py -d /data/jvar/rSDSS/dr1 --n 60 --seed 1 \
        --out native_limit_check.csv

For a random subset of images that have the header cards ZP, MAG3ARC and MAGLIM,
compute what j-pod would use as the limit without MAGLIM and compare it with:

  MAG3ARC  CEFCA 5-sigma depth in a 3" aperture (depth3arc5s).
  MAGLIM   CEFCA 5-sigma depth in a 2xFWHM aperture (dept2fwhm).

"coded_limit" is photometric_calibration.calculate_native_limiting_magnitude as it
is now (5 sigma, 2xFWHM diameter with the header FWHM, per-pixel sky noise x
sqrt(N_pix), header ZP); "native_limit" is the 3" limit of commit 65c38bf,
recomputed with the same pixel noise.

It also tests the alternative to 65c38bf's 3" aperture: the same pixel-noise
formula in a 2xFWHM-diameter aperture (the dept2fwhm definition), for three FWHMs:
the header FWHM (FWHMSEXT, what --header-only uses), the FWHM j-pod selects in a
full run (measurements.fwhm_pixels: header unless it is off by more than 2x) and
the FWHM measured from the image's stars. If the 2xFWHM value reproduces MAGLIM
with a constant offset and no trend with seeing, an image without MAGLIM can use
it with MAGLIM_CALIBRATION["2FWHM"] (m50 = MAGLIM + 0.18, width 0.18), whose
offset was measured on dept2fwhm, instead of an uncalibrated 3" limit.

Questions:

1. ZP convention. calculate_native_limiting_magnitude applies the ZP to noise in
   image units per exposure. If the ZP is instead for a rate (flux per second),
   the noise must first be divided by t_exp, and the code's value is too bright
   by 2.5 log10(t_exp): -2.5 mag at 10 s, -4.0 mag at 40 s. The two J-VAR exposure
   times separate the cases independently of seeing: under the per-exposure
   convention, the median (native - MAG3ARC) is the same at 10 s and 40 s; under
   the per-second one it differs by 2.5 log10(40/10) = 1.5 mag. Both columns are
   written: native_limit (3") and native_limit_if_rate_zp (+2.5 log10 t).
2. Residual scatter and its dependence on seeing (FWHM), where MAG3ARC is known
   to drift (about 1 mag between 1" and 3", edit_jvar_header.py).
3. 3" against 2xFWHM: which computed limit tracks MAGLIM (median offset, robust
   sigma, slope against FWHM, worst case). Agreement with MAGLIM is partly by
   construction (same noise model, different aperture); the reason to prefer the
   one that tracks MAGLIM is that dept2fwhm is the depth whose 50% completeness
   offset is flat with seeing (J-PLUS DR4 M50S - DEPTH2FWHM5S, edit_jvar_header.py).

Uses j-pod's own load_image, measure_image and calculate_native_limiting_magnitude,
so it checks the code as it runs in the pipeline. Images are only read.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from jpod.config import DATE_OBS, OBSCODES_JSON, TIME_REFERENCE
from jpod.image_analysis import measure_image
from jpod.image_geometry import load_image
from jpod.photometric_calibration import calculate_native_limiting_magnitude
from jpod.propagator.image_index import find_fits_files

SNR = 5.0                     # the depths compared with are 5-sigma
REQUIRED_CARDS = ("ZP", "MAG3ARC", "MAGLIM")
FWHM_CHOICES = ("header", "used", "measured")   # see the module docstring
NATIVE_APERTURE_DIAMETER_ARCSEC = 3.0           # 65c38bf (calculate_native_limiting_magnitude)


def aperture_limit(zero_point, sigma_sky_per_pixel, diameter_pixels, snr):
    """SNR-sigma limit [mag] in a circular aperture, independent pixel noise.

    The formula of calculate_native_limiting_magnitude with the aperture
    diameter as an argument: m = ZP - 2.5 log10(snr * sigma_pix * sqrt(N_pix)),
    N_pix = pi (d/2)^2. ZP in image units per exposure (checked by question 1).
    """
    if not (np.isfinite(diameter_pixels) and diameter_pixels > 0):
        raise ValueError(f"aperture diameter must be positive, got {diameter_pixels} px")
    n_pixels = np.pi * (diameter_pixels / 2.0) ** 2
    return float(zero_point - 2.5 * np.log10(snr * sigma_sky_per_pixel * np.sqrt(n_pixels)))


def image_header(path):
    """The header of the image HDU (primary, or the first extension of a .fz)."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.header.get("NAXIS", 0) >= 2 or hdu.header.get("ZNAXIS", 0) >= 2:
                return hdu.header
    raise ValueError(f"{path}: no image HDU")


def candidates(images_dir):
    """Images whose header has every card of REQUIRED_CARDS."""
    keep = []
    for path in sorted(find_fits_files(str(images_dir))):
        header = image_header(path)
        if all(card in header for card in REQUIRED_CARDS):
            keep.append(Path(path))
    return keep


def check_image(path):
    header = image_header(path)
    info = load_image(str(path), None, TIME_REFERENCE, DATE_OBS, OBSCODES_JSON, read_data=True)
    measurements = measure_image(info)
    zp = float(header["ZP"])
    # The coded limit is the 2xFWHM one (header FWHM); "native_limit" below is the
    # 3" limit of commit 65c38bf, recomputed here with the same pixel noise.
    result = calculate_native_limiting_magnitude(info, measurements, zp, SNR)
    sigma_pix = float(measurements.noise)
    native_3arcsec = aperture_limit(zp, sigma_pix, NATIVE_APERTURE_DIAMETER_ARCSEC / float(info.pixel_scale), SNR)
    if info.exptime is None:
        raise ValueError(f"{path.name}: no exposure time")
    t_exp = float(info.exptime.to_value("s"))
    row = {
        "image": path.name, "filter": info.filter_name, "exptime [s]": t_exp,
        "fwhm [arcsec]": header.get("HIERARCH OAJ PRO FWHMSEXT", np.nan),
        "image_unit_kind": info.image_unit_kind, "ZP": zp,
        "MAG3ARC": float(header["MAG3ARC"]), "MAGLIM": float(header["MAGLIM"]),
        "sigma_sky_per_pixel": sigma_pix,
        "native_limit": native_3arcsec,
        "coded_limit": result.value, "coded_aperture": result.aperture,
        "unavailable_reason": result.unavailable_reason,
    }
    fwhm_px = {
        "header": info.header_fwhm,                     # FWHMSEXT normalised to px
        "used": measurements.fwhm_pixels,               # what a full run uses
        "measured": measurements.measured_fwhm_pixels,  # from the image's stars
    }
    for name in FWHM_CHOICES:
        value = fwhm_px[name]
        row[f"fwhm_{name} [px]"] = np.nan if value is None else float(value)
    for name in FWHM_CHOICES:
        value = row[f"fwhm_{name} [px]"]
        if np.isfinite(value):
            lim = aperture_limit(zp, sigma_pix, 2.0 * value, SNR)
            row[f"lim2fwhm_{name}"] = lim
            row[f"2fwhm_{name} - MAGLIM"] = lim - row["MAGLIM"]
    if result.value is not None:
        # The coded limit must be the 2xFWHM one with the header FWHM.
        if result.aperture != "2FWHM" or abs(result.value - row["lim2fwhm_header"]) > 1e-9:
            raise AssertionError(f"{path.name}: coded {result.value} ({result.aperture}) "
                                 f"!= 2xFWHM header {row['lim2fwhm_header']}")
        row["coded - MAGLIM"] = result.value - row["MAGLIM"]
    row["native_limit_if_rate_zp"] = native_3arcsec + 2.5 * np.log10(t_exp)
    row["native - MAG3ARC"] = native_3arcsec - row["MAG3ARC"]
    row["native - MAGLIM"] = native_3arcsec - row["MAGLIM"]
    row["rate_zp - MAG3ARC"] = row["native_limit_if_rate_zp"] - row["MAG3ARC"]
    return row


def robust_sigma(values):
    values = np.asarray(values, dtype=float)
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def method_stats(ok, column):
    """Median, robust sigma, slope against FWHM [mag/arcsec] and worst |residual - median|."""
    data = ok[["fwhm [arcsec]", column]].astype(float).dropna()
    if len(data) < 3:
        return f"{column}: only {len(data)} images"
    residual = data[column].to_numpy()
    fwhm = data["fwhm [arcsec]"].to_numpy()
    median = np.median(residual)
    slope = np.polyfit(fwhm, residual, 1)[0] if np.ptp(fwhm) > 0 else np.nan
    return (f"{column:>22s} ({len(data)}): median {median:+.3f}  robust sigma {robust_sigma(residual):.3f}  "
            f"slope {slope:+.3f} mag/arcsec  max |r - median| {np.max(np.abs(residual - median)):.3f}  "
            f"range [{residual.min():+.3f}, {residual.max():+.3f}]")


def summary(table):
    ok = table
    n_coded = int(table["coded_limit"].notna().sum())
    lines = [f"{n_coded} of {len(table)} images have the coded (2xFWHM, header FWHM) limit "
             f"({len(table) - n_coded} unavailable: see unavailable_reason). "
             "'native' below is the 3-arcsec limit of commit 65c38bf."]
    if not len(ok):
        return "\n".join(lines)
    lines.append("\nBy exposure time: median and robust sigma [mag]")
    for t_exp, group in ok.groupby("exptime [s]"):
        parts = [f"  t = {t_exp:g} s ({len(group)} images):"]
        for column in ("native - MAG3ARC", "rate_zp - MAG3ARC", "native - MAGLIM"):
            parts.append(f"{column} {group[column].median():+.2f} ({robust_sigma(group[column]):.2f})")
        lines.append("   ".join(parts))
    medians = ok.groupby("exptime [s]")["native - MAG3ARC"].median()
    if len(medians) >= 2:
        t_short, t_long = medians.index.min(), medians.index.max()
        step = medians[t_long] - medians[t_short]
        expected_rate = -2.5 * np.log10(t_long / t_short)
        lines.append(
            f"\nStep of median (native - MAG3ARC) from {t_short:g} s to {t_long:g} s: {step:+.2f} mag. "
            f"Per-exposure ZP predicts 0; per-second ZP predicts {expected_rate:+.2f}.")
    fwhm = ok["fwhm [arcsec]"].astype(float)
    if fwhm.notna().sum() >= 3 and fwhm.nunique() > 1:
        slope = np.polyfit(fwhm[fwhm.notna()], ok.loc[fwhm.notna(), "native - MAG3ARC"], 1)[0]
        lines.append(f"Slope of (native - MAG3ARC) against FWHM: {slope:+.2f} mag per arcsec.")
    lines.append("\nComputed limit against MAGLIM (dept2fwhm), all exposure times. "
                 "FWHM range of the sample: "
                 f"{fwhm.min():.2f}-{fwhm.max():.2f} arcsec.")
    for column in ["native - MAGLIM", "coded - MAGLIM"] + [f"2fwhm_{name} - MAGLIM" for name in FWHM_CHOICES]:
        if column in ok:
            lines.append("  " + method_stats(ok, column))
    if {"fwhm_header [px]", "fwhm_measured [px]"} <= set(ok):
        ratio = (ok["fwhm_measured [px]"] / ok["fwhm_header [px]"]).dropna()
        if len(ratio):
            lines.append(f"  measured / header FWHM: median {ratio.median():.3f}, "
                         f"range {ratio.min():.3f}-{ratio.max():.3f} ({len(ratio)} images)")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--dir", type=Path, required=True, help="Folder of the FITS images")
    parser.add_argument("--n", type=int, required=True, help="Number of images to check (random subset)")
    parser.add_argument("--seed", type=int, required=True, help="Seed of the random subset")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV, one row per image")
    args = parser.parse_args(argv)

    pool = candidates(args.dir)
    if not pool:
        raise SystemExit(f"no image in {args.dir} has all of {REQUIRED_CARDS}")
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(len(pool), size=min(args.n, len(pool)), replace=False))
    print(f"{len(pool)} images with {', '.join(REQUIRED_CARDS)}; checking {len(chosen)} (seed {args.seed}).")
    rows = []
    for k, index in enumerate(chosen, start=1):
        path = pool[index]
        print(f"[{k}/{len(chosen)}] {path.name}", flush=True)
        rows.append(check_image(path))
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    text = summary(table)
    print("\n" + text)
    args.out.with_suffix(".txt").write_text(text + "\n")
    print(f"\nTable: {args.out}; summary: {args.out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
