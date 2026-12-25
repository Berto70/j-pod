"""Compare synthetic P_mag values for the trailing-loss prescriptions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import (
    LOGISTIC_TO_PROBIT,
    TAXON_FRACTIONS,
    V_MINUS_FILTER,
)
from .detection import (
    filter_colours,
    magnitude_probability,
    maglim_calibration,
    mixture_magnitude_probability,
)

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


def get_p_mag(
    magnitude: float,
    sigma_v: float,
    limit_mode: str,
) -> float:
    """Evaluate the same P_mag branches as add_detection_probability."""
    if limit_mode == "v":
        return float(magnitude_probability(magnitude, 0.0, sigma_v))

    colours, fractions = filter_colours(
        "rSDSS", V_MINUS_FILTER, TAXON_FRACTIONS
    )
    if limit_mode == "header":
        m50_offset, width = maglim_calibration("2FWHM", "rSDSS")
        total_sigma = np.hypot(LOGISTIC_TO_PROBIT * width, sigma_v)
        return float(
            mixture_magnitude_probability(
                magnitude,
                m50_offset,
                total_sigma,
                colours,
                fractions,
            )
        )

    return float(
        mixture_magnitude_probability(
            magnitude, 0.0, sigma_v, colours, fractions
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot synthetic P_mag curves for three trailing-loss laws."
    )
    parser.add_argument(
        "--limit-mode",
        choices=("header", "calculated", "v"),
        default="header",
        help="P_mag branch to reproduce (default: calibrated rSDSS header MAGLIM).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("pmag_sensitivity.png"),
        help="PNG output path (default: ./pmag_sensitivity.png).",
    )
    args = parser.parse_args()

    margins = (-1.0, 0.0, 1.0)
    sigmas_v = (0.2, 0.5)
    trail_ratios = np.linspace(0.0, 10.0, 301)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)

    for row, sigma_v in enumerate(sigmas_v):
        for col, margin in enumerate(margins):
            ax = axes[row, col]
            for name, loss in TRAILING_LOSSES.items():
                probabilities = [
                    get_p_mag(
                        margin + float(loss(x)),
                        sigma_v,
                        args.limit_mode,
                    )
                    for x in trail_ratios
                ]
                ax.plot(
                    trail_ratios,
                    probabilities,
                    color=MODEL_COLORS[name],
                    linewidth=2,
                    label=name,
                )

            ax.set_title(f"V - limit = {margin:+.1f} mag")
            ax.set_xlim(0.0, 10.0)
            ax.set_ylim(0.0, 1.0)
            ax.grid(True, alpha=0.3)
            if col == 0:
                ax.set_ylabel(f"P_mag (sigma_V = {sigma_v:.1f} mag)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"P_mag vs trail/FWHM ({args.limit_mode}, rSDSS)", y=0.99)
    fig.supxlabel("Trail length / FWHM", y=0.02)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.12,
        top=0.80,
        wspace=0.08,
        hspace=0.28,
    )
    fig.savefig(args.output, dpi=160)
    print(f"Saved figure to {args.output.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()
