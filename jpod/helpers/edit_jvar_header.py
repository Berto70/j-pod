from astropy.io import fits
from pathlib import Path
import pandas as pd

j_var_dir = Path("/media/gbertinelli/wd-gbertine/jvar/rSDSS/dr1").expanduser()
csv_path = j_var_dir / "jvar_t80cam_calibrated_images.csv"
df = pd.read_csv(csv_path)

df_r = df.loc[df['filter'] == 'rSDSS']

header_map = {
    "depth3arc5s": ("MAGLIM", "5-sigma point-source limiting magnitude"),
    "zp": ("ZP", "Photometric zero point"),
    "fwhm_arcsec": ("OAJ PRO FWHMSEXT", "Full width at half maximum in arcseconds"),
    "exptime_s": ("TEXPTIME", "Exposure time in seconds"),
}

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
        header = hdul[1].header

        # Update the photometric header keywords
        for col_name, (fits_key, comment) in header_map.items():
            val = row[col_name]

            # Skip NaN/missing values
            if pd.notna(val):
                header[fits_key] = (val, comment)

    print(f"Updated header for {image_path}")