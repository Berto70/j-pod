"""Summarize a j-pod detection run, and optionally compare it with another run.

    j-pod-summary --tables output/tables --out summary/
    j-pod-summary --tables output/tables --compare output_v2/tables \\
        --exclude images_without_maglim.txt --out summary/

Reads every <image>_results.csv in --tables and writes to --out:

* all_pairs.csv   every object-image row, with an "image" column (and the
                  image conditions FWHM, exptime, trail_duration, m_lim, m50,
                  m_lim_source that j-pod writes in each table)
* per_object.csv  per NEA: number of images, expected detections (sum of
                  P_det), largest P_det, and P(at least one detection) =
                  1 - prod(1 - P_det), which assumes the images are independent
* per_image.csv   per image: number of overlapping NEAs, expected detections

and prints the totals and the objects that contribute most. --exclude takes a
file with one image name per line, or a CSV with an "image" column such as
j-pod's skipped_images.csv (names with or without .fz/.fits); those images are
left out of the totals and the comparison.
--compare gives the totals of a second run over the same images, and the
objects whose expected detections differ most.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SUFFIX = "_results.csv"


def load_run(tables_dir, exclude):
    files = sorted(Path(tables_dir).glob(f"*{SUFFIX}"))
    if not files:
        raise FileNotFoundError(f"No *{SUFFIX} files in {tables_dir}")
    parts = []
    for path in files:
        image = path.name[: -len(SUFFIX)]
        if image in exclude:
            continue
        # Names as text in every table: a table holding only numbered objects would
        # otherwise parse 66391 as an integer, and groupby would split that object
        # in two (one row per type) in per_object.csv.
        table = pd.read_csv(path, dtype={"Name": str})
        # Tables written before the column was dropped from OUTPUT_COLUMNS
        # still have the orbit source; it is not useful in all_pairs.csv.
        table = table.drop(columns=["source"], errors="ignore")
        table.insert(0, "image", image)
        parts.append(table)
    pairs = pd.concat(parts, ignore_index=True)
    for column in ("Name", "P_det"):
        if column not in pairs.columns:
            raise KeyError(f"column {column!r} missing from the result tables in {tables_dir}")
    if pairs["P_det"].isna().any():
        raise ValueError(f"{int(pairs['P_det'].isna().sum())} rows in {tables_dir} have no P_det")
    return pairs, len(files)


def per_object(pairs):
    grouped = pairs.groupby("Name")
    table = pd.DataFrame({
        "sub_class": grouped["sub-class"].first() if "sub-class" in pairs else "",
        "H": grouped["H [mag]"].first() if "H [mag]" in pairs else np.nan,
        "n_images": grouped.size(),
        "expected_detections": grouped["P_det"].sum(),
        "max_P_det": grouped["P_det"].max(),
        # P(at least one detection), assuming independent images
        "P_at_least_one": grouped["P_det"].apply(lambda p: 1.0 - np.prod(1.0 - p.to_numpy())),
    })
    return table.sort_values("expected_detections", ascending=False)


def per_image(pairs):
    grouped = pairs.groupby("image")
    return pd.DataFrame({
        "n_overlapping": grouped.size(),
        "expected_detections": grouped["P_det"].sum(),
        "max_P_det": grouped["P_det"].max(),
    }).sort_values("expected_detections", ascending=False)


def read_exclude(path):
    """Image names to leave out: one per line, or the 'image' column of a CSV
    (such as j-pod's skipped_images.csv); with or without .fz/.fits."""
    if path is None:
        return set()
    path = Path(path)
    if path.suffix == ".csv":
        names = pd.read_csv(path, dtype={"image": str})["image"].tolist()
    else:
        names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return {name.removesuffix(".fz").removesuffix(".fits") for name in names}


def report(label, pairs, objects, n_files, n_excluded):
    print(f"\n=== {label}: {n_files} result tables, {n_excluded} excluded")
    print(f"object-image pairs: {len(pairs)}; images with overlapping NEAs: {pairs['image'].nunique()}; "
          f"distinct NEAs: {len(objects)}")
    print(f"expected detections: {pairs['P_det'].sum():.2f}")
    print(f"NEAs with P(at least one detection) > 0.5: {(objects['P_at_least_one'] > 0.5).sum()}; "
          f"> 0.9: {(objects['P_at_least_one'] > 0.9).sum()}")
    print(f"pairs with P_det > 0.5: {(pairs['P_det'] > 0.5).sum()}")
    print("\nNEAs contributing most:")
    print(objects.head(15).to_string(float_format=lambda v: f"{v:.3g}"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--tables", type=Path, required=True, help="Folder of <image>_results.csv")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the summary files")
    parser.add_argument("--compare", type=Path, default=None, help="Tables folder of a second run")
    parser.add_argument("--exclude", type=Path, default=None, help="File listing images to leave out")
    args = parser.parse_args(argv)

    exclude = read_exclude(args.exclude)
    pairs, n_files = load_run(args.tables, exclude)
    objects, images = per_object(pairs), per_image(pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.out / "all_pairs.csv", index=False)
    objects.to_csv(args.out / "per_object.csv")
    images.to_csv(args.out / "per_image.csv")
    report(str(args.tables), pairs, objects, n_files, len(exclude))

    if args.compare is not None:
        other, n_other = load_run(args.compare, exclude)
        other_objects = per_object(other)
        report(str(args.compare), other, other_objects, n_other, len(exclude))
        print("\n=== comparison (first run minus second run)")
        print(f"expected detections: {pairs['P_det'].sum():.2f} - {other['P_det'].sum():.2f} = "
              f"{pairs['P_det'].sum() - other['P_det'].sum():+.2f}")
        only_first = set(pairs["image"]) - set(other["image"])
        only_second = set(other["image"]) - set(pairs["image"])
        print(f"images with overlapping NEAs only in the first run: {len(only_first)}, "
              f"only in the second: {len(only_second)}")
        only_first_objects = objects.index.difference(other_objects.index)
        only_second_objects = other_objects.index.difference(objects.index)
        diff = (objects["expected_detections"].rename("first").to_frame()
                .join(other_objects["expected_detections"].rename("second"), how="outer")
                .fillna(0.0))  # an object absent from a run has no expected detections there
        diff["difference"] = diff["first"] - diff["second"]
        diff = diff.reindex(diff["difference"].abs().sort_values(ascending=False).index)
        diff.to_csv(args.out / "comparison_per_object.csv")
        print(f"NEAs only in the first run: {len(only_first_objects)}, "
              f"only in the second: {len(only_second_objects)}")
        print("\nNEAs with the largest difference in expected detections:")
        print(diff.head(10).to_string(float_format=lambda v: f"{v:.3g}"))
    print(f"\nWrote all_pairs.csv, per_object.csv, per_image.csv"
          f"{', comparison_per_object.csv' if args.compare else ''} to {args.out}")


if __name__ == "__main__":
    main()
