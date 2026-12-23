"""Explore weighted P_det curves and prepare a visual-inspection sample.

From the repository root:
    python -m jpod.helpers.inspect_detection_weighting \
        --tables output/tables --out output/detection_weighting_review \
        --images /path/to/original/fits
    python -m jpod.helpers.inspect_detection_weighting \
        --model mag-power --tables output/tables --images /path/to/original/fits

The FITS directory is optional: without it, the script still writes the curve
plot and a CSV of selected object-image pairs. With it, the script also writes
annotated and plain cutouts plus full-frame, unannotated PNGs.
The mag-power model selects objects with high P_pos and varied P_mag by default.
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.visualization import AsinhStretch, ImageNormalize, ZScaleInterval

from ..cutouts import image_files_by_prefix, run as make_cutouts
from ..image_geometry import load_image

RESULT_SUFFIX = "_results.csv"
WEIGHTS_FOR_CSV = tuple(np.round(np.arange(0.1, 1.0, 0.1), 1))
GAMMAS_FOR_CSV = tuple(np.arange(1.0, 5.01, 0.5))
INVERSE_MODEL = "inverse-weight"
MAG_POWER_MODEL = "mag-power"


def weighted_detection_probability(p_pos, p_mag, w):
    """Return P_pos**(1/w) * P_mag**(1/(1-w)); w is the P_mag weight."""
    if not np.isfinite(w) or not 0.1 <= w <= 0.9:
        raise ValueError(f"w must be in [0.1, 0.9], got {w}")
    p_pos = np.asarray(p_pos, dtype=float)
    p_mag = np.asarray(p_mag, dtype=float)
    if np.any(~np.isfinite(p_pos)) or np.any(~np.isfinite(p_mag)):
        raise ValueError("P_pos and P_mag must be finite")
    if np.any((p_pos < 0) | (p_pos > 1)) or np.any((p_mag < 0) | (p_mag > 1)):
        raise ValueError("P_pos and P_mag must be in [0, 1]")
    return np.power(p_pos, 1.0 / w) * np.power(p_mag, 1.0 / (1.0 - w))


def mag_power_detection_probability(p_pos, p_mag, gamma):
    """Return P_pos * P_mag**gamma for gamma in [1, 5]."""
    if not np.isfinite(gamma) or not 1.0 <= gamma <= 5.0:
        raise ValueError(f"gamma must be in [1, 5], got {gamma}")
    p_pos = np.asarray(p_pos, dtype=float)
    p_mag = np.asarray(p_mag, dtype=float)
    if np.any(~np.isfinite(p_pos)) or np.any(~np.isfinite(p_mag)):
        raise ValueError("P_pos and P_mag must be finite")
    if np.any((p_pos < 0) | (p_pos > 1)) or np.any((p_mag < 0) | (p_mag > 1)):
        raise ValueError("P_pos and P_mag must be in [0, 1]")
    return p_pos * np.power(p_mag, gamma)


def add_model_probability_columns(table, model):
    """Add weighted P_det columns for the selected model."""
    old_columns = [
        column
        for column in table
        if column.startswith(("P_det_w_", "P_det_gamma_"))
    ]
    result = table.drop(columns=old_columns).copy()
    if model == INVERSE_MODEL:
        for w in WEIGHTS_FOR_CSV:
            result[f"P_det_w_{w:g}"] = weighted_detection_probability(
                result["P_pos"], result["P_mag"], w
            )
    elif model == MAG_POWER_MODEL:
        for gamma in GAMMAS_FOR_CSV:
            result[f"P_det_gamma_{gamma:g}"] = mag_power_detection_probability(
                result["P_pos"], result["P_mag"], gamma
            )
    else:
        raise ValueError(f"Unknown model: {model}")
    return result


def append_supplemental_objects(table, csv_path, names):
    """Append the highest-P_det row for each new object in a supplemental CSV."""
    supplemental = pd.read_csv(csv_path, dtype={"Name": str, "name": str})
    if "Name" not in supplemental:
        if "name" not in supplemental:
            raise KeyError(f"{csv_path}: expected a 'Name' or 'name' column")
        supplemental["Name"] = supplemental["name"]
    elif "name" in supplemental:
        supplemental["Name"] = supplemental["Name"].fillna(supplemental["name"])

    required = {"Name", "P_pos", "P_mag", "P_det"}
    missing = required - set(supplemental.columns)
    if missing:
        raise KeyError(f"{csv_path}: missing required columns {sorted(missing)}")
    for column in ("P_pos", "P_mag", "P_det"):
        supplemental[column] = pd.to_numeric(supplemental[column], errors="coerce")
    valid = (
        supplemental["Name"].notna()
        & supplemental[["P_pos", "P_mag", "P_det"]].notna().all(axis=1)
        & np.isfinite(supplemental[["P_pos", "P_mag", "P_det"]]).all(axis=1)
        & supplemental["P_pos"].between(0.0, 1.0)
        & supplemental["P_mag"].between(0.0, 1.0)
        & supplemental["P_det"].between(0.0, 1.0)
    )
    supplemental = supplemental.loc[valid].copy()
    supplemental = supplemental.loc[supplemental["Name"].isin(names)]
    existing_names = set(table["Name"].astype(str))
    supplemental = (
        supplemental.loc[~supplemental["Name"].isin(existing_names)]
        .sort_values(["P_det", "Name"], ascending=[False, True])
        .drop_duplicates("Name")
    )
    if supplemental.empty:
        return table

    rows = []
    next_rank = (
        int(pd.to_numeric(table["selection_rank"], errors="coerce").max()) + 1
        if "selection_rank" in table and table["selection_rank"].notna().any()
        else len(table) + 1
    )
    for offset, (_, source_row) in enumerate(supplemental.iterrows()):
        row = {column: np.nan for column in table.columns}
        row.update(
            {
                "Name": source_row["Name"],
                "P_pos": source_row["P_pos"],
                "P_mag": source_row["P_mag"],
                "P_det": source_row["P_det"],
                "selection_rank": next_rank + offset,
                "image": (
                    Path(str(source_row["filename"])).stem
                    if "filename" in source_row and pd.notna(source_row["filename"])
                    else ""
                ),
                "supplemental_source": str(Path(csv_path).resolve()),
            }
        )
        rows.append(row)
    result = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
    return result


def _read_candidates(
    tables_dir,
    min_pdet,
    count,
    available_image_stems=None,
    model=INVERSE_MODEL,
    min_p_pos=0.8,
    names=None,
):
    files = sorted(Path(tables_dir).glob(f"*{RESULT_SUFFIX}"))
    if not files:
        raise FileNotFoundError(f"No *{RESULT_SUFFIX} files in {tables_dir}")

    frames = []
    requested_names = list(dict.fromkeys(names or []))
    required = {"Name", "P_pos", "P_mag", "P_det"}
    for path in files:
        table = pd.read_csv(path, dtype={"Name": str})
        missing = required - set(table.columns)
        if missing:
            raise KeyError(f"{path}: missing required columns {sorted(missing)}")
        for column in ("P_pos", "P_mag", "P_det"):
            table[column] = pd.to_numeric(table[column], errors="coerce")
        valid = (
            table["Name"].notna()
            & table[["P_pos", "P_mag", "P_det"]].notna().all(axis=1)
            & np.isfinite(table[["P_pos", "P_mag", "P_det"]]).all(axis=1)
            & table["P_pos"].between(0.0, 1.0)
            & table["P_mag"].between(0.0, 1.0)
            & table["P_det"].between(min_pdet, 1.0)
        )
        if requested_names:
            valid &= table["Name"].isin(requested_names)
        if model == MAG_POWER_MODEL:
            valid &= table["P_pos"] >= min_p_pos
        image_stem = path.name[: -len(RESULT_SUFFIX)]
        if available_image_stems is not None:
            valid &= image_stem in available_image_stems
        table = table.loc[valid].copy()
        if not table.empty:
            table["_source_table"] = str(path.resolve())
            table["_source_row"] = table.index
            table["_image_stem"] = image_stem
            frames.append(table)

    if not frames:
        raise ValueError(f"No valid result rows have P_det >= {min_pdet:g}")
    candidates = pd.concat(frames, ignore_index=True)
    # Keep each object once, using its highest-current-probability image as its
    # representative; subsequent choices spread across the P_pos/P_mag plane.
    candidates = (
        candidates.sort_values(["P_det", "Name"], ascending=[False, True])
        .drop_duplicates("Name")
        .reset_index(drop=True)
    )
    if requested_names:
        found_names = set(candidates["Name"])
        missing_names = [name for name in requested_names if name not in found_names]
        if missing_names:
            print(
                "Warning: requested objects have no result row meeting the selection "
                f"criteria: {', '.join(missing_names)}."
            )
        if not found_names:
            raise ValueError("None of the requested objects meet the selection criteria")
        candidates["_request_order"] = candidates["Name"].map(
            {name: index for index, name in enumerate(requested_names)}
        )
        result = (
            candidates.sort_values("_request_order")
            .drop(columns="_request_order")
            .reset_index(drop=True)
        )
        result.insert(0, "selection_rank", np.arange(1, len(result) + 1))
        result.insert(1, "image", result["_image_stem"])
        return result

    if len(candidates) < count:
        raise ValueError(
            f"Only {len(candidates)} distinct objects meet the selection criteria; "
            f"cannot select {count}"
        )

    components = ["P_mag"] if model == MAG_POWER_MODEL else ["P_pos", "P_mag"]
    points = candidates[components].to_numpy(dtype=float)
    scores = candidates["P_det"].to_numpy(dtype=float)
    selected = [int(np.argmax(scores))]
    min_distances = np.linalg.norm(points - points[selected[0]], axis=1)
    while len(selected) < count:
        # Favor high-current-P_det candidates while spreading the sample over
        # the two component probabilities.
        diversity_score = min_distances * np.sqrt(scores)
        diversity_score[selected] = -1.0
        next_index = int(np.argmax(diversity_score))
        selected.append(next_index)
        distances = np.linalg.norm(points - points[next_index], axis=1)
        min_distances = np.minimum(min_distances, distances)

    result = candidates.iloc[selected].copy().reset_index(drop=True)
    result.insert(0, "selection_rank", np.arange(1, count + 1))
    result.insert(1, "image", result["_image_stem"])
    return result


def _save_curve_plot(selected, output_path, model):
    if model == INVERSE_MODEL:
        parameters = np.linspace(0.1, 0.9, 81)
        parameter_label = "w (weight of P_mag)"
        formula = r"$P_{pos}^{1/w} P_{mag}^{1/(1-w)}$"
    elif model == MAG_POWER_MODEL:
        parameters = np.linspace(1.0, 5.0, 101)
        parameter_label = r"$\gamma$"
        formula = r"$P_{pos} P_{mag}^{\gamma}$"
    else:
        raise ValueError(f"Unknown model: {model}")

    fig, ax = plt.subplots(figsize=(11, 8))
    colors = plt.get_cmap("turbo")(np.linspace(0.03, 0.97, len(selected)))
    for color, row in zip(colors, selected.itertuples(index=False)):
        if model == INVERSE_MODEL:
            probabilities = np.array(
                [
                    weighted_detection_probability(row.P_pos, row.P_mag, float(w))
                    for w in parameters
                ]
            )
        else:
            probabilities = np.array(
                [
                    mag_power_detection_probability(
                        row.P_pos, row.P_mag, float(gamma)
                    )
                    for gamma in parameters
                ]
            )
        label = f"{row.Name}: P_pos={row.P_pos:.3g}, P_mag={row.P_mag:.3g}"
        ax.plot(
            parameters,
            np.maximum(probabilities, 1e-12),
            color=color,
            label=label,
        )
        ax.axhline(row.P_det, color=color, linestyle=":", linewidth=0.8, alpha=0.65)

    ax.set_yscale("log")
    ax.set_xlim(parameters[0], parameters[-1])
    ax.set_ylim(1e-2, 1.0)
    ax.set_xlabel(parameter_label)
    ax.set_ylabel(formula)
    ax.set_title(f"{model} P_det; dotted lines = actual P_det")
    ax.grid(True, which="both", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(0.79, 0.5),
    )
    fig.tight_layout(rect=(0.0, 0.0, 0.78, 1.0))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_original_frames(selected, images_dir, output_dir):
    files = image_files_by_prefix(images_dir)
    stems = set(selected["_image_stem"])
    missing = sorted(stems - set(files))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} selected FITS images are missing from {images_dir}: "
            + ", ".join(missing[:20])
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for _, row in selected.iterrows():
        image_path = files[row["_image_stem"]]
        info = load_image(str(image_path), read_data=True)
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(
            info.data,
            origin="lower",
            cmap="gray_r",
            norm=ImageNormalize(info.data, interval=ZScaleInterval(), stretch=AsinhStretch()),
            interpolation="nearest",
        )
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        output_path = output_dir / f"{row['Name']}__{image_path.stem}.png"
        fig.savefig(output_path, dpi=120, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        print(f"Saved unannotated original image: {output_path}")


def _make_selected_cutouts(selected, images_dir, tables_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jpod_weighting_tables_") as temporary:
        temp_tables = Path(temporary)
        for source, rows in selected.groupby("_source_table", sort=False):
            source_path = Path(source)
            source_table = pd.read_csv(source_path, dtype={"Name": str})
            selected_rows = rows["_source_row"].astype(int).tolist()
            source_table.loc[selected_rows].to_csv(
                temp_tables / source_path.name, index=False
            )
        make_cutouts(
            temp_tables,
            images_dir,
            output_dir,
            pmin=0.0,
            names=selected["Name"].astype(str).tolist(),
            draw_ellipse=True,
            draw_nominal=True,
            types=("png", "annotated", "fits"),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path("output/tables"))
    parser.add_argument("--images", type=Path, help="Directory containing the original FITS files")
    parser.add_argument(
        "--model",
        choices=(INVERSE_MODEL, MAG_POWER_MODEL),
        default=INVERSE_MODEL,
        help="P_det weighting model (default: inverse-weight)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory (defaults to a model-specific folder)",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate only the curve figure from selected_objects.csv in --out",
    )
    parser.add_argument(
        "--supplemental-csv",
        type=Path,
        help="Append new objects from a CSV with Name/name, P_pos, P_mag and P_det (plot-only)",
    )
    parser.add_argument(
        "--supplemental-names",
        nargs="+",
        help="Object names to read from --supplemental-csv",
    )
    parser.add_argument(
        "--update-weights-only",
        action="store_true",
        help="Add weighted P_det columns to the existing selected_objects.csv in --out",
    )
    parser.add_argument("--count", type=int, default=10, help="Number of distinct objects to select")
    parser.add_argument(
        "--names",
        nargs="+",
        help="Evaluate these object designations instead of selecting a diverse sample",
    )
    parser.add_argument(
        "--min-pdet",
        type=float,
        default=0.3,
        help="Minimum current P_det for the sample (default: 0.3)",
    )
    parser.add_argument(
        "--min-ppos",
        type=float,
        default=0.8,
        help="Minimum P_pos for mag-power object selection (default: 0.8)",
    )
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = Path(
            "output/detection_weighting_review_mag_power"
            if args.model == MAG_POWER_MODEL
            else "output/detection_weighting_review"
        )
    if args.count < 1:
        parser.error("--count must be at least 1")
    if not 0.0 <= args.min_pdet <= 1.0:
        parser.error("--min-pdet must be in [0, 1]")
    if not 0.0 <= args.min_ppos <= 1.0:
        parser.error("--min-ppos must be in [0, 1]")
    if args.plot_only and args.update_weights_only:
        parser.error("--plot-only and --update-weights-only cannot be combined")
    if args.supplemental_csv is not None and not args.plot_only:
        parser.error("--supplemental-csv requires --plot-only")
    if args.supplemental_csv is not None and not args.supplemental_names:
        parser.error("--supplemental-csv requires --supplemental-names")
    if args.supplemental_names and args.supplemental_csv is None:
        parser.error("--supplemental-names requires --supplemental-csv")
    if (args.plot_only or args.update_weights_only) and args.images is not None:
        parser.error("--plot-only/--update-weights-only cannot be combined with --images")

    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        manifest_path = args.out / "selected_objects.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot regenerate the figure without the existing selection: {manifest_path}"
            )
        selected = pd.read_csv(manifest_path, dtype={"Name": str})
        required = {"Name", "P_pos", "P_mag", "P_det"}
        missing = required - set(selected.columns)
        if missing:
            raise KeyError(f"{manifest_path}: missing required columns {sorted(missing)}")
        for column in ("P_pos", "P_mag", "P_det"):
            selected[column] = pd.to_numeric(selected[column], errors="raise")
        if args.supplemental_csv is not None:
            selected = append_supplemental_objects(
                selected, args.supplemental_csv, args.supplemental_names
            )
            selected = add_model_probability_columns(selected, args.model)
            selected.to_csv(manifest_path, index=False)
        _save_curve_plot(selected, args.out / "pdet_weighting_curves.png", args.model)
        print(f"Saved curves to {(args.out / 'pdet_weighting_curves.png').resolve()}")
        return

    if args.update_weights_only:
        manifest_path = args.out / "selected_objects.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot update weighted probabilities without the selection: {manifest_path}"
            )
        selected = pd.read_csv(manifest_path, dtype={"Name": str})
        required = {"P_pos", "P_mag"}
        missing = required - set(selected.columns)
        if missing:
            raise KeyError(f"{manifest_path}: missing required columns {sorted(missing)}")
        for column in ("P_pos", "P_mag"):
            selected[column] = pd.to_numeric(selected[column], errors="raise")
        selected = add_model_probability_columns(selected, args.model)
        selected.to_csv(manifest_path, index=False)
        print(f"Updated weighted P_det columns in {manifest_path.resolve()}")
        return

    available_image_stems = None
    if args.images is not None:
        available_image_stems = set(image_files_by_prefix(args.images))
        all_stems = {
            path.name[: -len(RESULT_SUFFIX)]
            for path in Path(args.tables).glob(f"*{RESULT_SUFFIX}")
        }
        missing_stems = all_stems - available_image_stems
        if missing_stems:
            print(
                f"Ignoring {len(missing_stems)} result tables without a FITS file "
                f"in {args.images}."
            )
    selected = _read_candidates(
        args.tables,
        args.min_pdet,
        args.count,
        available_image_stems=available_image_stems,
        model=args.model,
        min_p_pos=args.min_ppos,
        names=args.names,
    )
    _save_curve_plot(selected, args.out / "pdet_weighting_curves.png", args.model)
    manifest = selected.drop(
        columns=["_source_table", "_source_row", "_image_stem"], errors="ignore"
    )
    manifest = add_model_probability_columns(manifest, args.model)
    manifest.to_csv(args.out / "selected_objects.csv", index=False)
    print(f"Saved curves to {(args.out / 'pdet_weighting_curves.png').resolve()}")
    print(f"Saved selected object-image pairs to {(args.out / 'selected_objects.csv').resolve()}")
    print(f"Model: {args.model}")
    print(
        selected[
            ["selection_rank", "Name", "P_pos", "P_mag", "P_det", "image"]
        ].to_string(index=False)
    )

    if args.images is not None:
        _save_original_frames(selected, args.images, args.out / "original_images")
        _make_selected_cutouts(selected, args.images, args.tables, args.out / "cutouts")


if __name__ == "__main__":
    main()
