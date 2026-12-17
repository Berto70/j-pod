"""Fit the Jones-form trailing-loss law to object-level aperture measurements.

Run from the repository root with:
    python -m jpod.fit_trailing_loss

Repeated exposures are summarized once per object. The model prediction for an
object is the median of its predictions at the individual observed trail/FWHM
values, so x is not averaged before applying the nonlinear function.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from matplotlib.lines import Line2D

from .compare_trailing_apertures import MODEL_COLORS, TRAILING_LOSSES

FIT_COLOR = "#222222"
INITIAL_GUESSES = (
    (0.1, 0.0),
    (0.42, 0.0),
    (0.67, 1.16),
    (1.0, 1.0),
    (3.0, 5.0),
)


def jones_loss(x, a, b):
    """Jones-form trailing loss in magnitudes."""
    x = np.asarray(x, dtype=float)
    if a <= 0 or b < 0:
        raise ValueError("The fit requires a > 0 and b >= 0.")
    return 1.25 * np.log10(1.0 + a * x**2 / (1.0 + b * x))


def aggregate_by_object(measurements):
    """Return one robust observed loss and the actual x values per object."""
    valid = measurements[
        np.isfinite(measurements["trail_length / FWHM"])
        & np.isfinite(measurements["delta_mag_apertures [mag]"])
        & (measurements["trail_length / FWHM"] >= 0)
    ]
    objects = []
    for name, group in valid.groupby("Name", sort=True):
        x_values = group["trail_length / FWHM"].to_numpy(dtype=float)
        y_values = group["delta_mag_apertures [mag]"].to_numpy(dtype=float)
        if "delta_mag_error_sky_poisson [mag]" in group:
            y_errors = group["delta_mag_error_sky_poisson [mag]"].to_numpy(
                dtype=float
            )
        else:
            y_errors = np.full(y_values.shape, np.nan)
        objects.append(
            {
                "Name": str(name),
                "n_exposures": int(len(group)),
                "x_values": x_values,
                "y_values": y_values,
                "y_errors": y_errors,
                "x_median": float(np.median(x_values)),
                "delta_V_median [mag]": float(np.median(y_values)),
                "delta_V_min [mag]": float(np.min(y_values)),
                "delta_V_max [mag]": float(np.max(y_values)),
            }
        )
    return objects


def _object_model_values(objects, a, b):
    """Evaluate the model per exposure, then aggregate predictions per object."""
    return np.asarray(
        [
            np.median(jones_loss(obj["x_values"], a, b))
            for obj in objects
        ],
        dtype=float,
    )


def fit_objects(objects):
    """Fit a,b with equal weight per object using bounded nonlinear least squares."""
    if len(objects) < 3:
        raise ValueError(
            f"Need at least three objects with positive aperture fluxes; found {len(objects)}."
        )
    observed = np.asarray(
        [obj["delta_V_median [mag]"] for obj in objects], dtype=float
    )

    def residual(parameters):
        return _object_model_values(objects, *parameters) - observed

    solutions = [
        least_squares(
            residual,
            initial,
            bounds=([1e-10, 0.0], [np.inf, np.inf]),
            x_scale="jac",
            max_nfev=100_000,
        )
        for initial in INITIAL_GUESSES
    ]
    best = min(solutions, key=lambda solution: solution.cost)
    if not best.success:
        raise RuntimeError(f"Nonlinear fit failed: {best.message}")
    return best


def _fixed_model_rmse(objects, model):
    observed = np.asarray(
        [obj["delta_V_median [mag]"] for obj in objects], dtype=float
    )
    predicted = np.asarray(
        [np.median(model(obj["x_values"])) for obj in objects], dtype=float
    )
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def _write_object_summary(objects, parameters, path):
    predicted = _object_model_values(objects, *parameters)
    rows = []
    for obj, fitted in zip(objects, predicted):
        rows.append(
            {
                "Name": obj["Name"],
                "n_exposures": obj["n_exposures"],
                "trail_length / FWHM median": obj["x_median"],
                "delta_V median [mag]": obj["delta_V_median [mag]"],
                "delta_V min [mag]": obj["delta_V_min [mag]"],
                "delta_V max [mag]": obj["delta_V_max [mag]"],
                "fitted_delta_V [mag]": float(fitted),
                "residual_observed_minus_fitted [mag]": (
                    obj["delta_V_median [mag]"] - fitted
                ),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_leave_one_out(objects, path):
    rows = []
    for held_out in objects:
        training = [obj for obj in objects if obj["Name"] != held_out["Name"]]
        solution = fit_objects(training)
        held_out_prediction = float(
            np.median(jones_loss(held_out["x_values"], *solution.x))
        )
        training_observed = np.asarray(
            [obj["delta_V_median [mag]"] for obj in training]
        )
        training_predicted = _object_model_values(training, *solution.x)
        rows.append(
            {
                "left_out_object": held_out["Name"],
                "a": float(solution.x[0]),
                "b": float(solution.x[1]),
                "training_objects": len(training),
                "training_RMSE [mag]": float(
                    np.sqrt(np.mean((training_observed - training_predicted) ** 2))
                ),
                "held_out_observed_delta_V [mag]": held_out[
                    "delta_V_median [mag]"
                ],
                "held_out_predicted_delta_V [mag]": held_out_prediction,
                "held_out_residual [mag]": (
                    held_out["delta_V_median [mag]"] - held_out_prediction
                ),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_fit_plot(objects, parameters, path):
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    x_curve = np.linspace(0.0, 10.0, 400)
    for name, function in TRAILING_LOSSES.items():
        ax.plot(
            x_curve,
            function(x_curve),
            color=MODEL_COLORS[name],
            linewidth=1.8,
            label=name,
        )
    a, b = parameters
    ax.plot(
        x_curve,
        jones_loss(x_curve, a, b),
        color=FIT_COLOR,
        linestyle="--",
        linewidth=2.2,
        label=f"Object-level fit: a={a:.3g}, b={b:.3g}",
    )
    sorted_names = sorted(obj["Name"] for obj in objects)
    colors = {
        name: plt.get_cmap("tab10")(index)
        for index, name in enumerate(sorted_names)
    }
    for obj in objects:
        color = colors[obj["Name"]]
        y_errors = obj["y_errors"]
        finite_errors = np.isfinite(y_errors) & (y_errors >= 0)
        if finite_errors.any():
            ax.errorbar(
                obj["x_values"][finite_errors],
                obj["y_values"][finite_errors],
                yerr=y_errors[finite_errors],
                fmt="o",
                markersize=4,
                capsize=2,
                color=color,
                alpha=0.4,
                label="_nolegend_",
                zorder=2,
            )
        missing_errors = ~finite_errors
        if missing_errors.any():
            ax.scatter(
                obj["x_values"][missing_errors],
                obj["y_values"][missing_errors],
                color=color,
                alpha=0.4,
                s=24,
                zorder=2,
            )
        ax.scatter(
            obj["x_median"],
            obj["delta_V_median [mag]"],
            color=color,
            edgecolor="black",
            linewidth=0.5,
            s=55,
            label=obj["Name"],
            zorder=3,
        )
    ax.add_line(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color="gray",
            alpha=0.4,
            markersize=5,
            label="Individual exposures",
        )
    )
    ax.add_line(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="gray",
            markeredgecolor="black",
            label="Per-object median (fit data)",
        )
    )
    ax.set(
        xlabel="Trail length / FWHM",
        ylabel="Aperture-loss proxy [mag]",
        xlim=(0.0, 10.0),
        title="Jones-form fit to object-level median aperture losses",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    ax.text(
        0.01,
        0.01,
        "Faint points/bars: individual exposures and approximate 1σ errors; "
        "large points: per-object medians.",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyse(input_csv, output_dir):
    """Fit the selected objects and save aggregate, fit and diagnostic outputs."""
    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    if not input_csv.is_file():
        raise FileNotFoundError(f"Missing aperture measurement CSV: {input_csv}")
    output_dir.mkdir(parents=True, exist_ok=True)
    measurements = pd.read_csv(input_csv)
    objects = aggregate_by_object(measurements)
    solution = fit_objects(objects)
    a, b = map(float, solution.x)
    observed = np.asarray(
        [obj["delta_V_median [mag]"] for obj in objects], dtype=float
    )
    predicted = _object_model_values(objects, a, b)

    model_rows = [
        {
            "model": "Fitted Jones form",
            "a": a,
            "b": b,
            "object_level_RMSE [mag]": float(
                np.sqrt(np.mean((observed - predicted) ** 2))
            ),
            "object_level_MAE [mag]": float(np.mean(np.abs(observed - predicted))),
        }
    ]
    for name, model in TRAILING_LOSSES.items():
        rmse = _fixed_model_rmse(objects, model)
        model_rows.append(
            {
                "model": name,
                "a": np.nan,
                "b": np.nan,
                "object_level_RMSE [mag]": rmse,
                "object_level_MAE [mag]": float(
                    np.mean(
                        [
                            abs(
                                obj["delta_V_median [mag]"]
                                - np.median(model(obj["x_values"]))
                            )
                            for obj in objects
                        ]
                    )
                ),
            }
        )
    pd.DataFrame(model_rows).to_csv(output_dir / "fit_comparison.csv", index=False)
    _write_object_summary(
        objects, solution.x, output_dir / "object_level_data.csv"
    )
    _write_leave_one_out(objects, output_dir / "leave_one_object_out.csv")
    _write_fit_plot(objects, solution.x, output_dir / "fit_comparison.png")
    return solution, objects, model_rows


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fit DeltaV = 1.25 log10(1 + a*x^2/(1+b*x)) to aperture-loss "
            "measurements, giving each object one statistical vote."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path(
            "output/trailing_review/aperture_comparison/aperture_comparison.csv"
        ),
        help="Per-exposure aperture photometry CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/trailing_review/aperture_comparison/model_fit"),
        help="Directory for object aggregates, fit diagnostics and plot.",
    )
    args = parser.parse_args()
    solution, objects, comparisons = analyse(args.input_csv, args.output_dir)
    a, b = solution.x
    fit_rmse = comparisons[0]["object_level_RMSE [mag]"]
    print(f"Objects fitted: {len(objects)}")
    print(f"Best-fit parameters (equal weight per object): a={a:.6g}, b={b:.6g}")
    print(f"Object-level RMSE: {fit_rmse:.3f} mag")
    print(f"Outputs: {args.output_dir.resolve()}")
    print("Leave-one-object-out results are in leave_one_object_out.csv.")


if __name__ == "__main__":
    main()
