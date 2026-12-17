"""Compare circular and trail-following aperture photometry on selected cutouts.

Run from the repository root with:
    python -m jpod.compare_trailing_apertures

The circular aperture has radius FWHM, matching J-POD's stellar aperture.
The trail aperture is the same circle swept along the predicted linear trail.
Their magnitude difference is a measured aperture-flux loss proxy, not a
standalone measurement of detection completeness.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import mad_std, sigma_clip
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

TRAILING_LOSSES = {
    "Shao et al. 2014": lambda x: 2.5 * np.log10(1.0 + x),
    "Jones (0.42, 0)": lambda x: 1.25 * np.log10(1.0 + 0.42 * x**2),
    "Jones (0.67, 1.16)": lambda x: 1.25
    * np.log10(1.0 + 0.67 * x**2 / (1.0 + 1.16 * x)),
}
MODEL_COLORS = {
    "Shao et al. 2014": "#1f77b4",
    "Jones (0.42, 0)": "#ff7f0e",
    "Jones (0.67, 1.16)": "#2ca02c",
}
OBJECTS = ("1999RB32", "2018KK1", "2019RH1", "2020HO8", "2020OK5", "2020YA1")
OBJECT_COLORS = dict(zip(OBJECTS, plt.get_cmap("tab10").colors))
OVERSAMPLE = 5


def _distance_to_segment(x, y, start, end):
    """Euclidean pixel distance from points to a closed line segment."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return np.hypot(x - start[0], y - start[1])
    fraction = np.clip(
        ((x - start[0]) * dx + (y - start[1]) * dy) / length_squared,
        0.0,
        1.0,
    )
    return np.hypot(x - (start[0] + fraction * dx), y - (start[1] + fraction * dy))


def _capsule_weights(x_grid, y_grid, start, end, radius, oversample):
    """Fractional pixel coverage by a circle swept along a line segment."""
    offsets = (np.arange(oversample, dtype=float) + 0.5) / oversample - 0.5
    weights = np.zeros(x_grid.shape, dtype=float)
    for y_offset in offsets:
        for x_offset in offsets:
            distance = _distance_to_segment(
                x_grid + x_offset, y_grid + y_offset, start, end
            )
            weights += distance <= radius
    return weights / oversample**2


def aperture_masks(shape, start, end, radius, fwhm, oversample=OVERSAMPLE):
    """Create point, trail and local-sky masks on a shared cropped region."""
    height, width = shape
    outer_sky_radius = radius + max(8.0 * fwhm, 12.0)
    pad = outer_sky_radius + 1.0
    x0 = max(0, int(np.floor(min(start[0], end[0]) - pad)))
    x1 = min(width, int(np.ceil(max(start[0], end[0]) + pad)) + 1)
    y0 = max(0, int(np.floor(min(start[1], end[1]) - pad)))
    y1 = min(height, int(np.ceil(max(start[1], end[1]) + pad)) + 1)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Predicted trail does not overlap the FITS cutout.")

    y_grid, x_grid = np.mgrid[y0:y1, x0:x1]
    trail_weights = _capsule_weights(
        x_grid, y_grid, start, end, radius, oversample
    )
    midpoint = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    point_weights = _capsule_weights(
        x_grid, y_grid, midpoint, midpoint, radius, oversample
    )
    distance = _distance_to_segment(x_grid, y_grid, start, end)
    sky_mask = (
        (distance >= radius + 2.0 * fwhm)
        & (distance <= outer_sky_radius)
    )
    return (slice(y0, y1), slice(x0, x1)), point_weights, trail_weights, sky_mask


def _local_background(values):
    """Robust local sky level and pixel noise from the trail's surrounding annulus."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 30:
        raise ValueError(
            f"Only {values.size} usable pixels in the local sky annulus; need 30."
        )
    clipped = sigma_clip(
        values,
        sigma=3.0,
        maxiters=5,
        cenfunc="median",
        stdfunc=mad_std,
        masked=True,
    )
    samples = clipped.compressed()
    if samples.size < 30:
        raise ValueError(
            f"Only {samples.size} sky pixels remain after clipping; need 30."
        )
    sky = float(np.median(samples))
    noise = float(mad_std(samples))
    if not np.isfinite(noise) or noise <= 0:
        noise = float(np.std(samples, ddof=1))
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError("Could not estimate a positive local pixel noise.")
    return sky, noise, int(samples.size)


def _poisson_variance(signal, header):
    """Approximate source Poisson variance where FITS units make it unambiguous."""
    unit = str(header.get("BUNIT", "")).strip().lower().replace(" ", "")
    exposure = header.get("EXPTIME", header.get("TEXPTIME"))
    gain = header.get("GAIN", header.get("EGAIN"))

    if "electron" in unit or unit in {"e-", "e"}:
        divisor = 1.0
    elif any(token in unit for token in ("adu", "dn")):
        try:
            gain = float(gain)
        except (TypeError, ValueError):
            return np.zeros_like(signal, dtype=float), "sky-noise only (no gain)"
        if not np.isfinite(gain) or gain <= 0:
            return np.zeros_like(signal, dtype=float), "sky-noise only (invalid gain)"
        divisor = gain
    else:
        return np.zeros_like(signal, dtype=float), "sky-noise only (unsupported BUNIT)"

    if "/s" in unit or "s-1" in unit:
        try:
            exposure = float(exposure)
        except (TypeError, ValueError):
            return np.zeros_like(signal, dtype=float), "sky-noise only (no exposure time)"
        if not np.isfinite(exposure) or exposure <= 0:
            return np.zeros_like(signal, dtype=float), "sky-noise only (invalid exposure time)"
        divisor *= exposure
    return np.maximum(signal, 0.0) / divisor, "sky noise + source Poisson"


def _measure_pair(data, header, start, end, fwhm):
    """Measure circular and trail-aperture fluxes, with shared-noise covariance."""
    radius = float(fwhm)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError(f"FWHM-derived aperture radius must be positive, got {radius}.")
    region, point_weights, trail_weights, sky_mask = aperture_masks(
        data.shape, start, end, radius, fwhm
    )
    image = np.asarray(data[region], dtype=float)
    finite = np.isfinite(image)
    sky, sky_noise, n_sky = _local_background(image[sky_mask & finite])
    point_area = float(point_weights.sum())
    trail_area = float(trail_weights.sum())
    point_coverage = float(point_weights[finite].sum() / point_area)
    trail_coverage = float(trail_weights[finite].sum() / trail_area)
    if min(point_coverage, trail_coverage) < 0.99:
        raise ValueError(
            "One or both apertures are partly outside the image "
            f"(coverage: point={point_coverage:.3f}, trail={trail_coverage:.3f})."
        )

    signal = np.where(finite, image - sky, 0.0)
    point_flux = float(np.sum(point_weights * signal))
    trail_flux = float(np.sum(trail_weights * signal))
    poisson_variance, noise_model = _poisson_variance(signal, header)
    variance_map = sky_noise**2 + poisson_variance
    variance_map[~finite] = 0.0
    point_variance = float(np.sum(point_weights**2 * variance_map))
    trail_variance = float(np.sum(trail_weights**2 * variance_map))
    covariance = float(np.sum(point_weights * trail_weights * variance_map))
    point_error = np.sqrt(point_variance)
    trail_error = np.sqrt(trail_variance)

    if point_flux <= 0 or trail_flux <= 0:
        delta_mag = np.nan
        delta_mag_error = np.nan
        status = "nonpositive aperture flux"
    else:
        delta_mag = float(2.5 * np.log10(trail_flux / point_flux))
        log_factor = 2.5 / np.log(10.0)
        variance_log_ratio = (
            point_variance / point_flux**2
            + trail_variance / trail_flux**2
            - 2.0 * covariance / (point_flux * trail_flux)
        )
        delta_mag_error = float(
            log_factor * np.sqrt(max(variance_log_ratio, 0.0))
        )
        status = "ok"

    return {
        "aperture_radius [px]": radius,
        "point_flux [image units]": point_flux,
        "point_flux_error [image units]": float(point_error),
        "trail_flux [image units]": trail_flux,
        "trail_flux_error [image units]": float(trail_error),
        "point_to_trail_flux_ratio": (
            float(point_flux / trail_flux) if trail_flux != 0 else np.nan
        ),
        "delta_mag_apertures [mag]": delta_mag,
        "delta_mag_error_sky_poisson [mag]": delta_mag_error,
        "point_aperture_area [px^2]": point_area,
        "trail_aperture_area [px^2]": trail_area,
        "point_aperture_coverage": point_coverage,
        "trail_aperture_coverage": trail_coverage,
        "local_sky [image units/pixel]": sky,
        "local_noise [image units/pixel]": sky_noise,
        "local_sky_pixels": n_sky,
        "noise_model": noise_model,
        "point_snr": float(point_flux / point_error) if point_error > 0 else np.nan,
        "trail_snr": float(trail_flux / trail_error) if trail_error > 0 else np.nan,
        "photometry_status": status,
        "_region": region,
        "_point_weights": point_weights,
        "_trail_weights": trail_weights,
    }


def _image_stem(value):
    return Path(str(value)).stem


def _load_rows(input_dir, object_names):
    table_path = input_dir / "trailing_objects.csv"
    index_path = input_dir / "cutouts" / "cutouts_index.csv"
    if not table_path.is_file():
        raise FileNotFoundError(f"Missing comparison table: {table_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing cutout index: {index_path}")
    table = pd.read_csv(table_path)
    index = pd.read_csv(index_path)
    table["image_key"] = table["image"].map(_image_stem)
    index["image_key"] = index["image"].map(_image_stem)
    selected_table = table[table["Name"].astype(str).isin(object_names)]
    selected_index = index[index["Name"].astype(str).isin(object_names)]
    merged = selected_index.merge(
        selected_table,
        on=["Name", "image_key"],
        how="left",
        suffixes=("_cutout", ""),
        validate="one_to_one",
    )
    merged = merged[merged["fits"].notna()].copy()
    if merged.empty:
        raise ValueError(
            f"No generated FITS cutouts found for objects: {', '.join(object_names)}"
        )
    missing = merged["trail_length / FWHM"].isna()
    if missing.any():
        rows = merged.loc[missing, ["Name", "image_cutout"]]
        raise ValueError(
            "Cutout rows are missing matching trailing-object records: "
            + ", ".join(f"{r.Name}/{r.image_cutout}" for r in rows.itertuples())
        )
    return merged


def analyse(input_dir, output_dir, object_names):
    """Run aperture comparison and write CSV plus diagnostic figures."""
    input_dir = Path(input_dir)
    cutout_dir = input_dir / "cutouts"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(input_dir, object_names)
    records = []
    plot_data = []

    for _, row in rows.iterrows():
        fits_path = cutout_dir / row["fits"]
        with fits.open(fits_path, memmap=False) as hdul:
            hdu = next(
                (
                    candidate
                    for candidate in hdul
                    if candidate.data is not None and np.ndim(candidate.data) == 2
                ),
                None,
            )
            if hdu is None:
                raise ValueError(f"No two-dimensional image HDU in {fits_path}")
            data = np.asarray(hdu.data, dtype=float)
            header = hdu.header.copy()

        x0, y0 = float(row["x_origin [px]"]), float(row["y_origin [px]"])
        start = (
            float(row["x_start [px]"]) - x0,
            float(row["y_start [px]"]) - y0,
        )
        end = (
            float(row["x_end [px]"]) - x0,
            float(row["y_end [px]"]) - y0,
        )
        endpoint_length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        trail_length = float(row["trail_length [px]"])
        ratio = float(row["trail_length / FWHM"])
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError(
                f"Invalid trail/FWHM ratio for {row['Name']} "
                f"{row['image_cutout']}: {ratio}"
            )
        fwhm = trail_length / ratio
        measurement = _measure_pair(data, header, start, end, fwhm)
        point_weights = measurement.pop("_point_weights")
        trail_weights = measurement.pop("_trail_weights")
        region = measurement.pop("_region")
        model_x = ratio
        record = {
            "Name": str(row["Name"]),
            "image": _image_stem(row["image_cutout"]),
            "P_pos": float(row["P_pos"]),
            "P_mag_original_run": float(row["P_mag"]),
            "V_predicted [mag]": float(row["V [mag]"]),
            "limiting_magnitude [mag]": float(row["limiting_magnitude [mag]"]),
            "trail_length [px]": trail_length,
            "cutout_endpoint_trail_length [px]": endpoint_length,
            "FWHM [px]": fwhm,
            "trail_length / FWHM": ratio,
            **measurement,
        }
        for model_name, model in TRAILING_LOSSES.items():
            predicted = float(model(model_x))
            record[f"delta_V_{model_name} [mag]"] = predicted
            measured = record["delta_mag_apertures [mag]"]
            record[f"aperture_minus_{model_name} [mag]"] = (
                measured - predicted if np.isfinite(measured) else np.nan
            )
        records.append(record)
        plot_data.append((record, data[region], point_weights, trail_weights))

    results = pd.DataFrame(records)
    results.to_csv(output_dir / "aperture_comparison.csv", index=False)
    _write_comparison_plot(results, output_dir / "aperture_loss_comparison.png")
    _write_aperture_gallery(plot_data, output_dir / "aperture_masks.png")
    return results


def _write_comparison_plot(results, path):
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    x_curve = np.linspace(0.0, 10.0, 301)
    for name, function in TRAILING_LOSSES.items():
        ax.plot(
            x_curve,
            function(x_curve),
            color=MODEL_COLORS[name],
            linewidth=2,
            label=name,
        )

    for name, group in results.groupby("Name", sort=False):
        x = group["trail_length / FWHM"].to_numpy(dtype=float)
        y = group["delta_mag_apertures [mag]"].to_numpy(dtype=float)
        yerr = group["delta_mag_error_sky_poisson [mag]"].to_numpy(dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.any():
            ax.errorbar(
                x[finite],
                y[finite],
                yerr=yerr[finite],
                fmt="o",
                capsize=2,
                color=OBJECT_COLORS.get(name),
                label=name,
                alpha=0.85,
            )
    ax.set(
        xlabel="Trail length / FWHM",
        ylabel="Circular-aperture minus trail-aperture magnitude [mag]",
        xlim=(0.0, 10.0),
        title="Measured aperture-flux loss and trailing-loss prescriptions",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    ax.text(
        0.01,
        0.01,
        "Error bars include local sky and source Poisson noise where units permit.",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_aperture_gallery(plot_data, path):
    count = len(plot_data)
    columns = 4
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False
    )
    for ax, (record, image, point_weights, trail_weights) in zip(
        axes.flat, plot_data
    ):
        finite = image[np.isfinite(image)]
        if finite.size:
            low, high = np.percentile(finite, (5, 99.5))
            if not high > low:
                high = low + 1.0
            ax.imshow(
                image,
                origin="lower",
                cmap="gray",
                vmin=low,
                vmax=high,
                interpolation="nearest",
            )
            ax.contour(
                point_weights,
                levels=[0.5],
                colors=["yellow"],
                linewidths=0.9,
            )
            ax.contour(
                trail_weights,
                levels=[0.5],
                colors=["cyan"],
                linewidths=0.9,
            )
        ax.set_title(
            f"{record['Name']} | {record['image']}\n"
            f"FWHM={record['FWHM [px]']:.2f}px, "
            f"Δm={record['delta_mag_apertures [mag]']:.2f} mag",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[count:]:
        ax.axis("off")
    handles = [
        Circle(
            (0, 0),
            radius=1,
            fill=False,
            edgecolor="yellow",
            label="Circular aperture (radius = FWHM)",
        ),
        Line2D(
            [0],
            [0],
            color="cyan",
            label="Trail aperture (same radius swept along trail)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        fontsize=9,
    )
    fig.suptitle("Apertures over native-pixel FITS cutouts", y=1.025)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Measure the flux difference between a circular aperture and a "
            "trail-following aperture for the six selected asteroids."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("output/trailing_review"),
        help="Directory containing trailing_objects.csv and cutouts/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/trailing_review/aperture_comparison"),
        help="Directory for CSV and diagnostic PNG outputs.",
    )
    parser.add_argument(
        "--objects",
        nargs="+",
        default=list(OBJECTS),
        help="Object names to analyse (default: the six reviewed objects).",
    )
    args = parser.parse_args()
    results = analyse(args.input_dir, args.output_dir, args.objects)
    print(f"Analysed {len(results)} object-image cutouts.")
    print(f"CSV: {(args.output_dir / 'aperture_comparison.csv').resolve()}")
    print(f"Plot: {(args.output_dir / 'aperture_loss_comparison.png').resolve()}")
    print(f"Apertures: {(args.output_dir / 'aperture_masks.png').resolve()}")


if __name__ == "__main__":
    main()
