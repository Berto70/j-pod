"""Plot synthetic P_mag versus phase angle for one FITS image.

The object is assumed to be in the image (P_pos = 1); trailing is excluded.
Brightness levels are the expected native-filter magnitude relative to the
image's calibrated 50% completeness magnitude at zero phase.

Example:
    python -m jpod.phase_angle_pmag \
        --image output/trailing_review/cutouts/2019GD3/j02-20190702T230122-01_proc.fits
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    LIGHTCURVE_AMPLITUDE_MAG,
    LIGHTCURVE_PHASE_SLOPE_PER_DEG,
    LOGISTIC_TO_PROBIT,
    SIGMA_G,
    SIGMA_H_MAG,
    SIGMA_V_MINUS_FILTER,
    TAXON_FRACTIONS,
    V_MINUS_FILTER,
)
from .detection import (
    filter_colours,
    maglim_calibration,
    mixture_magnitude_probability,
    predicted_magnitude_sigma,
)
from .image_geometry import load_image
from .propagator.magnitude import hg_apparent_magnitude


def _parse_float_list(value: str) -> list[float]:
    """Parse comma-separated numeric CLI values."""
    try:
        return [float(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated numbers"
        ) from exc


def _image_metadata(image_path: Path):
    """Load the image header and validate the metadata needed for P_mag."""
    info = load_image(str(image_path), observatory_code="500", read_data=False)
    if info.header_lim_mag is None:
        raise ValueError(f"{image_path} has no MAGLIM value.")
    if info.header_lim_mag_aperture is None:
        raise ValueError(
            f"{image_path} has MAGLIM but no MAGLIMAP; select an image "
            "whose limiting-magnitude aperture is recorded in its header."
        )
    if info.filter_name is None:
        raise ValueError(f"{image_path} has no FILTER value.")
    if info.filter_name not in V_MINUS_FILTER:
        raise ValueError(
            f"No V - filter colour model for {info.filter_name!r}; "
            f"available filters: {', '.join(V_MINUS_FILTER)}."
        )
    maglim_calibration(info.header_lim_mag_aperture)
    return info


def phase_angle_curves(
    info,
    g_slope: float,
    phase_angles: np.ndarray,
    brightness_offsets: list[float],
    constant_sigmas: list[float],
):
    """Return P_mag data for fixed and phase-dependent magnitude uncertainty."""
    aperture = info.header_lim_mag_aperture
    m50_offset, logistic_width = maglim_calibration(aperture)
    m50 = float(info.header_lim_mag) + m50_offset
    colours, fractions = filter_colours(
        info.filter_name, V_MINUS_FILTER, TAXON_FRACTIONS
    )
    mean_colour = float(np.dot(colours, fractions))
    sigma_colour = SIGMA_V_MINUS_FILTER[info.filter_name]

    phase_magnitude = hg_apparent_magnitude(
        0.0, g_slope, 1.0, 1.0, phase_angles
    )
    model_sigmas = predicted_magnitude_sigma(
        np.full(phase_angles.shape, g_slope),
        phase_angles,
        SIGMA_H_MAG,
        SIGMA_G,
        LIGHTCURVE_AMPLITUDE_MAG,
        LIGHTCURVE_PHASE_SLOPE_PER_DEG,
        sigma_colour,
    )
    scenarios = [
        (f"constant sigma_V = {sigma:.2f} mag", np.full(phase_angles.shape, sigma))
        for sigma in constant_sigmas
    ]
    scenarios.append(("J-POD sigma_V model", model_sigmas))

    curves = []
    for brightness_offset in brightness_offsets:
        magnitude_at_zero = m50 + brightness_offset + mean_colour
        visual_magnitude = magnitude_at_zero + phase_magnitude
        for scenario_name, sigma_v in scenarios:
            total_sigma = np.hypot(LOGISTIC_TO_PROBIT * logistic_width, sigma_v)
            probabilities = mixture_magnitude_probability(
                visual_magnitude,
                m50,
                total_sigma,
                colours,
                fractions,
            )
            curves.append(
                {
                    "brightness_offset": brightness_offset,
                    "scenario": scenario_name,
                    "sigma_v": sigma_v,
                    "visual_magnitude": visual_magnitude,
                    "probability": probabilities,
                }
            )
    return m50, logistic_width, curves


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot synthetic P_mag versus phase angle for one FITS image, "
            "without positional probability or trailing loss."
        )
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Single FITS/FITS.FZ image with FILTER, MAGLIM and MAGLIMAP.",
    )
    parser.add_argument(
        "--g",
        type=float,
        default=0.15,
        help="H-G slope parameter G (default: 0.15).",
    )
    parser.add_argument(
        "--phase-max",
        type=float,
        default=120.0,
        help="Maximum phase angle in degrees (default: 120, H-G fitted range).",
    )
    parser.add_argument(
        "--phase-step",
        type=float,
        default=1.0,
        help="Phase-angle step in degrees (default: 1).",
    )
    parser.add_argument(
        "--brightness-offsets",
        type=_parse_float_list,
        default=[-1.0, 0.0, 1.0],
        help=(
            "Comma-separated expected image-filter magnitude(0)-m50 offsets "
            "(default: -1,0,1)."
        ),
    )
    parser.add_argument(
        "--sigma-values",
        type=_parse_float_list,
        default=[0.1, 0.2, 0.5],
        help=(
            "Comma-separated constant sigma_V values in magnitudes "
            "(default: 0.1,0.2,0.5); also plots the J-POD model."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/phase_angle"),
        help="Directory for PNG and CSV outputs (default: output/phase_angle).",
    )
    args = parser.parse_args()

    if not np.isfinite(args.g) or not 0.0 <= args.g <= 1.0:
        parser.error("--g must be finite and in [0, 1].")
    if not np.isfinite(args.phase_max) or not 0.0 < args.phase_max <= 120.0:
        parser.error("--phase-max must be finite and in (0, 120].")
    if not np.isfinite(args.phase_step) or args.phase_step <= 0:
        parser.error("--phase-step must be finite and positive.")
    if not args.brightness_offsets or not np.all(
        np.isfinite(args.brightness_offsets)
    ):
        parser.error("--brightness-offsets must contain finite values.")
    if not args.sigma_values or not np.all(
        np.isfinite(args.sigma_values) & (np.asarray(args.sigma_values) > 0)
    ):
        parser.error("--sigma-values must contain positive finite values.")

    info = _image_metadata(args.image)
    phase_angles = np.arange(
        0.0, args.phase_max + args.phase_step * 0.5, args.phase_step
    )
    phase_angles = phase_angles[phase_angles <= args.phase_max]
    m50, logistic_width, curves = phase_angle_curves(
        info,
        args.g,
        phase_angles,
        args.brightness_offsets,
        args.sigma_values,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_stem = args.image.stem
    output = args.output_dir / f"{image_stem}_phase_angle_pmag.png"
    csv_output = args.output_dir / f"{image_stem}_phase_angle_pmag.csv"

    fig, axes = plt.subplots(
        1,
        len(args.brightness_offsets),
        figsize=(5 * len(args.brightness_offsets), 4.5),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for ax, brightness_offset in zip(axes.flat, args.brightness_offsets):
        scenario_curves = [
            curve
            for curve in curves
            if curve["brightness_offset"] == brightness_offset
        ]
        for curve in scenario_curves:
            is_model = curve["scenario"] == "J-POD sigma_V model"
            ax.plot(
                phase_angles,
                curve["probability"],
                linewidth=2.2 if is_model else 1.6,
                linestyle="--" if is_model else "-",
                label=curve["scenario"],
            )
        ax.set_title(f"E[m_filter(0)] - m50 = {brightness_offset:+.1f} mag")
        ax.set_xlim(0.0, args.phase_max)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Phase angle [deg]")
    axes[0, 0].set_ylabel("P_mag (= P_det if P_pos = 1)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fwhm_text = (
        f"FWHM={info.header_fwhm * info.pixel_scale:.2f}\""
        if info.header_fwhm is not None
        else "FWHM not stored in header"
    )
    fig.suptitle(
        f"{image_stem}: {info.filter_name}, {fwhm_text}; "
        f"MAGLIM={info.header_lim_mag:.2f} ({info.header_lim_mag_aperture}), "
        f"m50={m50:.2f}, width={logistic_width:.2f} mag; G={args.g:.2f}",
        fontsize=10,
    )
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 0.90))
    fig.savefig(output, dpi=160)
    plt.close(fig)

    records = []
    for curve in curves:
        for index, phase_angle in enumerate(phase_angles):
            records.append(
                {
                    "phase_angle [deg]": phase_angle,
                    "brightness_offset_mean_filter_minus_m50 [mag]": curve[
                        "brightness_offset"
                    ],
                    "sigma_V_model": curve["scenario"],
                    "sigma_V [mag]": curve["sigma_v"][index],
                    "V(0) [mag]": curve["visual_magnitude"][0],
                    "V [mag]": curve["visual_magnitude"][index],
                    "P_mag": curve["probability"][index],
                    "P_det_if_P_pos_1": curve["probability"][index],
                }
            )
    pd.DataFrame(records).to_csv(csv_output, index=False)

    print(f"Image: {args.image.resolve()}")
    print(
        f"Filter: {info.filter_name}; MAGLIM: "
        f"{info.header_lim_mag:.2f} ({info.header_lim_mag_aperture}); m50: {m50:.2f}"
    )
    if info.header_fwhm is None:
        print("FWHM is not stored in this FITS header.")
    else:
        print(f"FWHM: {info.header_fwhm * info.pixel_scale:.2f} arcsec")
    print(
        "P_det is conditional on the object being in the image: "
        "P_det = P_mag when P_pos = 1."
    )
    print(
        "Brightness offsets are relative to m50 in the image filter, "
        "after applying the weighted mean V-filter colour."
    )
    print(f"Plot: {output.resolve()}")
    print(f"CSV: {csv_output.resolve()}")


if __name__ == "__main__":
    main()
