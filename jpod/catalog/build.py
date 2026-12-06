"""Build the NEA orbit catalog (parquet) from a folder of NEOCC .ke1 files.

    j-pod-catalog --ke1-dir neocc_ke1/ --out catalog/nea_catalog.parquet

Each row holds the heliocentric ecliptic-J2000 Cartesian state [au, au/d] at
the file's TT epoch, its covariance (6 + n_fitted)^2 as a flat row-major list,
H, G, the non-gravitational model and parameters, and provenance. Files the
pipeline cannot represent (no covariance, unsupported non-grav models) stop the
build, with the full list printed, unless --skip-unsupported is given. In that
case they are written to <out>.rejected.csv and left out.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .neocc import (
    MU_SUN_AU3_D2,
    OEF_A2_UNIT_AU_D2,
    NeoccFormatError,
    cartesian_state_and_covariance,
    read_ke1,
)

STATE_COLUMNS = ("x", "y", "z", "vx", "vy", "vz")  # catalog state columns, in this order

# OrbFit nmod = 1: NGR = (A/M [m^2/t], A2 [1e-10 au/d^2]); LSP fitted index 2 = A2.
_NMOD_RAD_YARKO = 1
_A2_INDEX = 2


def _unsupported_reason(orbit):
    """Why the propagation stage cannot represent this orbit, or None."""
    if orbit.covariance is None:
        return "no covariance (COV) record"
    if orbit.nongrav_model == 0:
        return None
    if orbit.nongrav_model != _NMOD_RAD_YARKO:
        return f"non-grav model nmod={orbit.nongrav_model} (only nmod=1 Yarkovsky A2 is supported)"
    area_to_mass = orbit.nongrav_params[0]
    if area_to_mass != 0.0:
        return f"direct radiation pressure A/M={area_to_mass} is not implemented"
    if any(index != _A2_INDEX for index in orbit.fitted_params):
        return f"fitted dynamical parameters {orbit.fitted_params} (only A2 supported)"
    return None


def orbit_to_record(orbit):
    state, covariance = cartesian_state_and_covariance(orbit, MU_SUN_AU3_D2)
    a2_au_d2 = 0.0
    if orbit.nongrav_model == _NMOD_RAD_YARKO:
        a2_au_d2 = float(orbit.nongrav_params[1]) * OEF_A2_UNIT_AU_D2
    designation = orbit.designation.strip()
    return {
        "designation": designation,
        "epoch_mjd_tt": orbit.epoch_mjd_tt,
        **dict(zip(STATE_COLUMNS, state)),
        "H": orbit.H,
        "G": orbit.G,
        "orbit_type": orbit.orbit_type,
        "pha": orbit.pha,
        "nongrav_model": orbit.nongrav_model,
        "A2_au_d2": a2_au_d2,
        # Covariance parameters beyond the state, in the file's units; their
        # scale to ASSIST units is A2_param_scale (A2 [au/d^2] per file unit).
        "n_fitted": len(orbit.fitted_params),
        "A2_param_scale": OEF_A2_UNIT_AU_D2,
        "covariance": covariance.ravel().tolist(),
        "kep": orbit.kep.tolist(),
        "source_file": Path(orbit.source_file).name,
    }


def build_catalog(ke1_files, skip_unsupported):
    records, rejected = [], []
    for path in ke1_files:
        try:
            orbit = read_ke1(path)
        except NeoccFormatError as exc:
            rejected.append((Path(path).name, f"format: {exc}"))
            continue
        reason = _unsupported_reason(orbit)
        if reason is not None:
            rejected.append((Path(path).name, reason))
            continue
        records.append(orbit_to_record(orbit))

    if rejected and not skip_unsupported:
        lines = "\n".join(f"  {name}: {reason}" for name, reason in rejected)
        raise RuntimeError(
            f"{len(rejected)} of {len(ke1_files)} files cannot be used:\n{lines}\n"
            "Fix them, or rerun with --skip-unsupported to leave them out "
            "(they are then listed in <out>.rejected.csv)."
        )

    catalog = pd.DataFrame.from_records(records)
    duplicated = catalog["designation"].duplicated(keep=False)
    if duplicated.any():
        raise RuntimeError(
            "duplicate designations: "
            + ", ".join(sorted(catalog.loc[duplicated, "designation"].unique()))
        )
    return catalog, pd.DataFrame(rejected, columns=["file", "reason"])


def _files_digest(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).name.encode())
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--ke1-dir", type=Path, required=True, help="Folder of NEOCC .ke1 files")
    parser.add_argument("--out", type=Path, required=True, help="Output parquet file")
    parser.add_argument("--skip-unsupported", action="store_true",
                        help="Leave out files that cannot be propagated, and list them in <out>.rejected.csv")
    args = parser.parse_args(argv)

    files = sorted(args.ke1_dir.glob("*.ke1"))
    if not files:
        raise FileNotFoundError(f"No .ke1 files in {args.ke1_dir}")
    catalog, rejected = build_catalog(files, args.skip_unsupported)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    catalog.attrs = {
        "source_dir": str(args.ke1_dir.resolve()),
        "n_files": len(files),
        "files_sha256": _files_digest(files),
        "mu_au3_d2": MU_SUN_AU3_D2,
        "frame": "heliocentric ecliptic J2000 (ECLM J2000), au and au/day, TT epoch",
    }
    catalog.to_parquet(args.out)
    print(f"Wrote {len(catalog)} orbits to {args.out}")
    print(f"  with Yarkovsky A2: {(catalog['nongrav_model'] == _NMOD_RAD_YARKO).sum()}")
    epochs = np.unique(catalog["epoch_mjd_tt"])
    print(f"  catalog epochs (MJD TT): {epochs[:5]}{' ...' if epochs.size > 5 else ''}")
    if len(rejected):
        rejected_path = args.out.with_suffix(".rejected.csv")
        rejected.to_csv(rejected_path, index=False)
        print(f"  left out {len(rejected)} files (listed in {rejected_path})")


if __name__ == "__main__":
    main()
