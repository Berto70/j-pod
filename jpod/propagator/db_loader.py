"""Load the local orbit catalog and match provider designations."""

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd


DEFAULT_CATALOG_PATH = Path(__file__).with_name("unified_catalog.parquet")

CATALOG_COLUMNS = [
    "designation",
    "epoch_mjd_tdt",
    "H",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
] + [f"cov_cart_{i}{j}" for i in range(1, 7) for j in range(i, 7)]


def _clean_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "-", "--", "nan", "none"} else text


_FLOAT_INT_RE = re.compile(r"(\d+)\.0+")

def normalize_designation(value) -> str:
    """Normalize spaces and punctuation used around MPC designations."""

    text = re.sub(r"[\s'()]", "", _clean_text(value)).upper()
    # Example: "671.0" -> "671" (numbers saved as float), without touching other things like "2021 AB1"
    m = _FLOAT_INT_RE.fullmatch(text)
    return m.group(1) if m else text

def _candidate_designation(number, name, catalog_index, equivalents=None) -> str | None:
    equivalents = equivalents or {}
    number_text = _clean_text(number)
    number_key = None
    if re.fullmatch(r"\d+(?:\.0+)?", number_text):
        number_key = number_text.split(".", 1)[0]
        if number_key in catalog_index:
            return number_key

    name_text = _clean_text(name)
    name_key = normalize_designation(name_text)
    if name_key in catalog_index:
        return name_key
    # The same object can have different designations in the catalog and in the provider table, so check for known equivalents.
    for key in (number_key, name_key):
        alias = equivalents.get(key) if key else None
        if alias is not None and alias in catalog_index:
            return alias
     
    if re.fullmatch(r"\d{4}\s+[A-Z]{1,2}\d*[A-Z]?", name_text, re.IGNORECASE):
        return None

    match = re.match(r"^\(?\s*(\d+)\s*\)?(?=\s|$)", name_text)
    if match and match.group(1) in catalog_index:
        return match.group(1)
    return None


class AsteroidDatabase:
    def __init__(self, project_root: str | Path | None = None):
        # The catalog filename is fixed; a checkout root only locates that file.
        path = DEFAULT_CATALOG_PATH
        if project_root is not None:
            checkout_catalog = (
                Path(project_root)
                / "jpod"
                / "propagator"
                / "unified_catalog.parquet"
            )
            if checkout_catalog.is_file():
                path = checkout_catalog
        if not path.is_file():
            raise FileNotFoundError(
                f"Fixed orbit catalog not found: {path}. Run from the project "
                "checkout or use --workdir to point to its root."
            )

        if path.suffix.lower() == ".parquet":
            self.df = pd.read_parquet(path, columns=CATALOG_COLUMNS)
        elif path.suffix.lower() == ".csv":
            self.df = pd.read_csv(path, usecols=CATALOG_COLUMNS)
        else:
            raise ValueError(
                f"Unsupported orbit catalog format {path.suffix!r}; "
                "expected .parquet or .csv"
            )

        self.df["designation"] = (
            self.df["designation"].astype(str)
            .str.replace(r"[\s'()]", "", regex=True)
            .str.upper()
            )
        duplicate_mask = self.df["designation"].duplicated(keep=False)

        if duplicate_mask.any():
            duplicates = self.df.loc[duplicate_mask, "designation"].unique()
            #################
            dups = self.df[duplicate_mask].sort_values("designation")
            print(dups[["designation", "epoch_mjd_tdt", "H"]].head(20))
            #############
            raise ValueError(
                f"Orbit catalog has {len(duplicates)} duplicate normalized "
                "designations"
            )
        self.df.set_index("designation", inplace=True, verify_integrity=True)
        self._known = frozenset(self.df.index)
        self._equivalents = self._load_equivalents(path.with_name("designation_map.parquet"))

    def _load_equivalents(self, map_path: Path):
        if not map_path.is_file():
            print(f"Note: {map_path.name} not found.")
            return {}
        m = pd.read_parquet(map_path, columns=["number", "provisional"])
        num_in = m["number"].isin(self._known)
        prov_in = m["provisional"].isin(self._known)
        both = (num_in & prov_in).sum()
        if both:
            print(f"Warning: {both} objects appear in the catalog, both as numbered and provisional designations.")
        a = m[num_in & ~prov_in] # the catalog contains the numbered designation: provisional -> number
        b = m[prov_in & ~num_in] # the catalog contains the provisional designation: number -> provisional
        eq = dict(zip(a["provisional"], a["number"]))
        eq.update(zip(b["number"], b["provisional"]))
        return eq


    def match_from_skybot(self, skybot_table):
        """Return matched orbit rows and their source indices in a provider table."""
        skybot_mapping: dict[str, list[int]] = {}
        unmatched = []
        for row_index, row in enumerate(skybot_table):
            candidate = _candidate_designation(
                row["Number"], row["Name"], self._known, self._equivalents
            )
            if candidate is not None:
                skybot_mapping.setdefault(candidate, []).append(row_index)
            else:
                unmatched.append((row["Number"], row["Name"]))
        print(f"Unmatched ({len(unmatched)})")
        for num, name in unmatched:
            print(f"  Number={num!r} Name={name!r}")

        if not skybot_mapping:
            return pd.DataFrame(columns=self.df.columns), {}

        matched_df = self.df.loc[list(skybot_mapping)].copy()
        return matched_df, skybot_mapping


@lru_cache(maxsize=1)
def get_asteroid_database(project_root: str | Path | None = None):
    """Load the catalog once per process, even when multiple images are run."""
    return AsteroidDatabase(project_root)
