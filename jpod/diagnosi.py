import pandas as pd
from jpod.propagator.db_loader import normalize_designation

PROJECT_ROOT = "/Users/vanessavichi/Desktop/j-pod"
UNIFIED = f"{PROJECT_ROOT}/jpod/propagator/unified_catalog.parquet"
CATALOGS = [
    f"{PROJECT_ROOT}/jpod/propagator/data/singopp_cart.csv",
    f"{PROJECT_ROOT}/jpod/propagator/data/ufitobs_cart.csv",
    f"{PROJECT_ROOT}/jpod/propagator/data/allnum_cart.csv",
    f"{PROJECT_ROOT}/jpod/propagator/data/neas_cart.csv",
]
STATE = ["x", "y", "z", "vx", "vy", "vz"]

names = ["2026 RW99", "2026 OT13", "2026 RC43", "2015 AD56", "2026 TC126", "2026 RK 117", "2006 KO28", "2025 NE488", "2026 TP132", "2026 RP28", "2008 TE245", "2025 PL188"]   # <-- aggiungi gli altri mancanti
targets = {normalize_designation(n) for n in names}

for path in CATALOGS:
    df = pd.read_csv(path, dtype={"designation": str}, usecols=["designation"] + STATE)
    df["designation"] = df["designation"].map(normalize_designation)
    sub = df[df["designation"].isin(targets)]
    nan_state = sub[sub[STATE].isna().any(axis=1)]
    print(f"{path.split('/')[-1]:18s} trovati={sorted(sub.designation)} "
          f"scartati per NaN={sorted(nan_state.designation)}")

uni = pd.read_parquet(UNIFIED, columns=["designation"])
print("Nel catalogo unificato:", sorted(set(uni.designation) & targets))