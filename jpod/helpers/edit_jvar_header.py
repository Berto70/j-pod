from astropy.io import fits
from pathlib import Path
import pandas as pd

j_var_dir = Path("/media/gbertinelli/wd-gbertine/jvar/rSDSS/dr1").expanduser()
csv_path = j_var_dir / "jvar_t80cam_calibrated_images.csv"

# MAGLIM is the 5-sigma depth in a 2xFWHM aperture (dept2fwhm). It follows the
# 50% completeness of point sources at every seeing; the 3" depth drifts by ~1 mag
# between FWHM 1" and 3" (J-PLUS DR4 coadds, M50S vs depths, 2026-12-14). The 3"
# depth is kept in MAG3ARC. MAGLIMAP names the aperture of MAGLIM, so that j-pod
# can pick the matching calibration (config.MAGLIM_CALIBRATION) and refuse a MAGLIM
# written by an older version of this script (the 3" depth).
MAGLIM_SOURCE_COLUMN = "dept2fwhm"
MAGLIM_APERTURE = "2FWHM"

header_map = {
    MAGLIM_SOURCE_COLUMN: ("MAGLIM", "5-sigma point-source depth, 2xFWHM aperture"),
    "depth3arc5s": ("MAG3ARC", "5-sigma point-source depth, 3 arcsec aperture"),
    "zp": ("ZP", "Photometric zero point"),
    "fwhm_arcsec": ("OAJ PRO FWHMSEXT", "Full width at half maximum in arcseconds"),
    "exptime_s": ("TEXPTIME", "Exposure time in seconds"),
}


def apply_calibration(header, row, image_label=""):
    """Write one calibration-CSV row into an image header (in place).

    Also used by fetch_jvar_headers.py on header-only files."""
    # Update the photometric header keywords
    for col_name, (fits_key, comment) in header_map.items():
        val = row[col_name]

        # Skip NaN/missing values
        if pd.notna(val):
            header[fits_key] = (val, comment)

    # MAGLIM and its aperture go together. Without dept2fwhm, remove a MAGLIM
    # left by an earlier run (it would be the 3" depth) instead of keeping it.
    if pd.notna(row[MAGLIM_SOURCE_COLUMN]):
        header["MAGLIMAP"] = (MAGLIM_APERTURE, "aperture of MAGLIM")
    else:
        for stale in ("MAGLIM", "MAGLIMAP"):
            if stale in header:
                del header[stale]
                print(f"{image_label}: no {MAGLIM_SOURCE_COLUMN}; removed {stale}")


def main():
    df = pd.read_csv(csv_path)

    df_r = df.loc[df['filter'] == 'rSDSS']

    for _, row in df_r.iterrows():
        filename = f'{row["namered"]}.fz'
        image_path = j_var_dir / filename

        if not image_path.exists():
            print(f"File {image_path} does not exist. Skipping.")
            continue

        with fits.open(image_path, mode="update") as hdul:

            # Ensure HDU[1] is named IMAGE
            if len(hdul) > 1:
                hdul[1].header["EXTNAME"] = "IMAGE"

            # Retrieve HDU[1] directly instead of searching by name
            apply_calibration(hdul[1].header, row, image_path)

        print(f"Updated header for {image_path}")


if __name__ == "__main__":
    main()
