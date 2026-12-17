"""Compare one J-POD object track with topocentric JPL Horizons ephemerides.

Run from the repository root:
    python -m jpod.compare_object_ephemerides

The script uses the Horizons HTTP API directly, so it does not require the
optional astroquery dependency. It compares both exposure endpoints and plots
the two tracks on the native-pixel FITS cutout.
"""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import Angle, SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
USER_AGENT = "jpod-ephemeris-compare/1.0"


def parse_horizons_response(payload):
    """Parse two Horizons observer-table rows into UTC and ICRF coordinates."""
    if "error" in payload:
        raise RuntimeError(f"JPL Horizons returned an error: {payload['error']}")
    text = payload.get("result")
    if not isinstance(text, str):
        raise ValueError("JPL Horizons response has no textual result.")
    if "$$SOE" not in text or "$$EOE" not in text:
        raise ValueError(
            "JPL Horizons response contains no ephemeris rows. "
            f"Response excerpt: {text[-1200:]}"
        )

    table_text = text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()
    rows = [next(csv.reader([line])) for line in table_text.splitlines() if line.strip()]
    if len(rows) != 2:
        raise ValueError(
            f"Expected two JPL endpoint rows, but received {len(rows)}."
        )

    parsed = []
    for row in rows:
        if len(row) < 5:
            raise ValueError(
                f"Unexpected JPL observer row with {len(row)} columns: {row}"
            )
        try:
            time_utc = row[0].strip()
            ra = Angle(row[3].strip(), unit=u.hourangle).degree
            dec = Angle(row[4].strip(), unit=u.deg).degree
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Could not parse JPL observer row: {row}") from exc
        if not np.isfinite(ra) or not np.isfinite(dec):
            raise ValueError(f"JPL returned non-finite coordinates: {row}")
        parsed.append({"time_utc": time_utc, "ra_deg": ra, "dec_deg": dec})
    return parsed


def query_horizons(designation, observatory, epochs):
    """Fetch topocentric ICRF RA/Dec for the two UTC exposure endpoints."""
    epochs = Time(epochs, scale="utc")
    parameters = {
        "format": "json",
        "COMMAND": f"'{designation}'",
        "OBJ_DATA": "YES",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "OBSERVER",
        "CENTER": observatory,
        "TLIST": ",".join(f"{jd:.12f}" for jd in epochs.jd),
        "QUANTITIES": "1",
        "CSV_FORMAT": "YES",
        "TIME_TYPE": "UT",
        "EXTRA_PREC": "YES",
    }
    request = Request(
        f"{HORIZONS_URL}?{urlencode(parameters)}",
        headers={"User-Agent": USER_AGENT},
    )
    with urlopen(request, timeout=60) as response:
        payload = json.load(response)
    positions = parse_horizons_response(payload)
    response_metadata = {
        "signature": payload.get("signature"),
        "target_solution_header": payload["result"].split("$$SOE", 1)[0].strip(),
        "query": {
            "designation": designation,
            "observatory": observatory,
            "epochs_utc": [epoch.isot for epoch in epochs],
        },
        "positions": positions,
    }
    return positions, response_metadata


def _read_inputs(review_dir, tables_dir, name):
    """Read the selected cutout row and its corresponding J-POD result row."""
    review_dir = Path(review_dir)
    cutout_index = pd.read_csv(review_dir / "cutouts" / "cutouts_index.csv")
    selected = cutout_index[cutout_index["Name"].astype(str) == str(name)]
    if len(selected) != 1:
        raise ValueError(
            f"Expected exactly one cutout for {name}, found {len(selected)}."
        )
    cutout = selected.iloc[0]
    result_path = Path(tables_dir) / f"{Path(cutout['image']).stem}_results.csv"
    if not result_path.is_file():
        raise FileNotFoundError(f"Missing J-POD image result table: {result_path}")
    result_table = pd.read_csv(result_path)
    result_rows = result_table[result_table["Name"].astype(str) == str(name)]
    if len(result_rows) != 1:
        raise ValueError(
            f"Expected exactly one J-POD row for {name} in {result_path}, "
            f"found {len(result_rows)}."
        )
    cutout_path = review_dir / "cutouts" / str(cutout["fits"])
    if not cutout_path.is_file():
        raise FileNotFoundError(f"Missing native-pixel FITS cutout: {cutout_path}")
    return cutout, result_rows.iloc[0], cutout_path, result_path


def compare_positions(result, jpl_positions, wcs, tolerance_arcsec):
    """Compute endpoint angular and detector-pixel residuals."""
    endpoints = (
        ("start", "RA [deg]", "DEC [deg]"),
        ("end", "RA_end [deg]", "DEC_end [deg]"),
    )
    records = []
    for index, (label, ra_key, dec_key) in enumerate(endpoints):
        jpod = SkyCoord(
            float(result[ra_key]) * u.deg,
            float(result[dec_key]) * u.deg,
            frame="icrs",
        )
        jpl = SkyCoord(
            jpl_positions[index]["ra_deg"] * u.deg,
            jpl_positions[index]["dec_deg"] * u.deg,
            frame="icrs",
        )
        separation = float(jpod.separation(jpl).to_value(u.arcsec))
        jpod_x, jpod_y = wcs.world_to_pixel(jpod)
        jpl_x, jpl_y = wcs.world_to_pixel(jpl)
        jpod_x, jpod_y = float(jpod_x), float(jpod_y)
        jpl_x, jpl_y = float(jpl_x), float(jpl_y)
        records.append(
            {
                "endpoint": label,
                "time_utc": jpl_positions[index]["time_utc"],
                "jpod_ra_deg": float(result[ra_key]),
                "jpod_dec_deg": float(result[dec_key]),
                "jpl_ra_deg": float(jpl_positions[index]["ra_deg"]),
                "jpl_dec_deg": float(jpl_positions[index]["dec_deg"]),
                "separation_arcsec": separation,
                "jpod_x_cutout_px": jpod_x,
                "jpod_y_cutout_px": jpod_y,
                "jpl_x_cutout_px": jpl_x,
                "jpl_y_cutout_px": jpl_y,
                "delta_x_jpl_minus_jpod_px": jpl_x - jpod_x,
                "delta_y_jpl_minus_jpod_px": jpl_y - jpod_y,
                "within_tolerance": separation <= tolerance_arcsec,
            }
        )
    pixel_scale = float(np.mean(proj_plane_pixel_scales(wcs.celestial)) * 3600.0)
    return records, pixel_scale


def _display_crop(data, records, margin):
    """Crop around both predicted tracks, retaining room for a displaced source."""
    x_values = [
        record[key]
        for record in records
        for key in ("jpod_x_cutout_px", "jpl_x_cutout_px")
    ]
    y_values = [
        record[key]
        for record in records
        for key in ("jpod_y_cutout_px", "jpl_y_cutout_px")
    ]
    x0 = max(0, int(np.floor(min(x_values) - margin)))
    x1 = min(data.shape[1], int(np.ceil(max(x_values) + margin)) + 1)
    y0 = max(0, int(np.floor(min(y_values) - margin)))
    y1 = min(data.shape[0], int(np.ceil(max(y_values) + margin)) + 1)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("J-POD and JPL positions are outside the FITS cutout.")
    crop = np.asarray(data[y0:y1, x0:x1], dtype=float)
    finite = crop[np.isfinite(crop)]
    if finite.size < 10:
        raise ValueError("The plot crop contains too few finite image pixels.")
    low, high = np.percentile(finite, (5.0, 99.7))
    if not high > low:
        raise ValueError("The image crop has no usable display contrast.")
    return crop, (x0, x1, y0, y1), float(low), float(high)


def _write_overlay(data, records, path, title, margin):
    crop, bounds, low, high = _display_crop(data, records, margin)
    x0, x1, y0, y1 = bounds
    fig, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    ax.imshow(
        crop,
        origin="lower",
        cmap="gray",
        vmin=low,
        vmax=high,
        interpolation="nearest",
        extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5),
    )
    starts = records[0]
    ends = records[1]
    ax.plot(
        [starts["jpod_x_cutout_px"], ends["jpod_x_cutout_px"]],
        [starts["jpod_y_cutout_px"], ends["jpod_y_cutout_px"]],
        color="#ff3030",
        linestyle="--",
        linewidth=1.8,
        marker="o",
        markersize=5,
        label="J-POD (start to end)",
    )
    ax.plot(
        [starts["jpl_x_cutout_px"], ends["jpl_x_cutout_px"]],
        [starts["jpl_y_cutout_px"], ends["jpl_y_cutout_px"]],
        color="#00e5ff",
        linestyle="-",
        linewidth=1.8,
        marker="s",
        markersize=5,
        label="JPL Horizons (start to end)",
    )
    ax.set(
        xlabel="Cutout x [pixel]",
        ylabel="Cutout y [pixel]",
        title=title,
        xlim=(x0 - 0.5, x1 - 0.5),
        ylim=(y0 - 0.5, y1 - 0.5),
    )
    ax.grid(alpha=0.15)
    ax.legend(loc="best")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyse(
    name,
    jpl_designation,
    observatory,
    review_dir,
    tables_dir,
    output_dir,
    tolerance_arcsec,
    crop_margin,
):
    """Query Horizons, compare endpoints and write a table and overlay plot."""
    if tolerance_arcsec < 0:
        raise ValueError("The angular tolerance must be >= 0 arcsec.")
    if crop_margin <= 0:
        raise ValueError("The plot crop margin must be > 0 pixels.")
    cutout, result, cutout_path, result_path = _read_inputs(
        review_dir, tables_dir, name
    )
    with fits.open(cutout_path, memmap=False) as hdul:
        image_hdu = next(
            (
                hdu
                for hdu in hdul
                if hdu.data is not None and np.ndim(hdu.data) == 2
            ),
            None,
        )
        if image_hdu is None:
            raise ValueError(f"No 2D image HDU in {cutout_path}")
        data = np.asarray(image_hdu.data, dtype=float)
        wcs = WCS(image_hdu.header).celestial
    epochs = [str(cutout["start_utc"]), str(cutout["end_utc"])]
    jpl_positions, response_metadata = query_horizons(
        jpl_designation, observatory, epochs
    )
    records, pixel_scale = compare_positions(
        result, jpl_positions, wcs, tolerance_arcsec
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(records)
    comparison.insert(0, "Name", str(name))
    comparison.insert(1, "observatory_code", observatory)
    comparison.insert(2, "tolerance_arcsec", tolerance_arcsec)
    comparison.to_csv(output_dir / "ephemeris_comparison.csv", index=False)
    (output_dir / "horizons_query.json").write_text(
        json.dumps(response_metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    max_separation = max(record["separation_arcsec"] for record in records)
    _write_overlay(
        data,
        records,
        output_dir / "ephemeris_overlay.png",
        (
            f"{name}: J-POD vs JPL Horizons at {observatory} "
            f"(max separation {max_separation:.2f}\")"
        ),
        crop_margin,
    )
    return records, pixel_scale, cutout_path, result_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare J-POD and topocentric JPL Horizons ephemerides for "
            "1999RB32 on its 2018 exposure."
        )
    )
    parser.add_argument("--name", default="1999RB32", help="J-POD object designation.")
    parser.add_argument(
        "--jpl-designation",
        default="1999 RB32",
        help="Designation passed to JPL Horizons (default: 1999 RB32).",
    )
    parser.add_argument(
        "--observatory",
        default="Z32",
        help="MPC observatory code for the observer ephemeris (default: Z32).",
    )
    parser.add_argument(
        "--review-dir",
        type=Path,
        default=Path("output/trailing_review"),
        help="Directory containing trailing_objects.csv and cutouts/.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("output/tables"),
        help="Directory containing the per-image J-POD result CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/trailing_review/jpl_1999RB32"),
        help="Directory for comparison CSV, query JSON and overlay PNG.",
    )
    parser.add_argument(
        "--tolerance-arcsec",
        type=float,
        default=1.0,
        help="Maximum endpoint separation considered coincident (default: 1 arcsec).",
    )
    parser.add_argument(
        "--crop-margin-px",
        type=float,
        default=100.0,
        help="Pixel margin around both tracks in the overlay (default: 100).",
    )
    args = parser.parse_args()
    records, pixel_scale, cutout_path, result_path = analyse(
        args.name,
        args.jpl_designation,
        args.observatory,
        args.review_dir,
        args.tables_dir,
        args.output_dir,
        args.tolerance_arcsec,
        args.crop_margin_px,
    )
    print(f"Compared J-POD and Horizons for {args.name} at MPC site {args.observatory}.")
    print(f"J-POD table: {result_path}")
    print(f"Native-pixel cutout: {cutout_path}")
    print(f"Local pixel scale: {pixel_scale:.4f} arcsec/pixel")
    print(
        pd.DataFrame(records)[
            [
                "endpoint",
                "time_utc",
                "separation_arcsec",
                "delta_x_jpl_minus_jpod_px",
                "delta_y_jpl_minus_jpod_px",
                "within_tolerance",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    if all(record["within_tolerance"] for record in records):
        print(f"Both endpoint positions agree within {args.tolerance_arcsec:.3f} arcsec.")
    else:
        print(
            "At least one endpoint exceeds the configured tolerance "
            f"of {args.tolerance_arcsec:.3f} arcsec."
        )
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
