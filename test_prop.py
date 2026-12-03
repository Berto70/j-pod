"""Confronto delle efemeridi locali con JPL Horizons (posizioni astrometriche).

Esegue lo stesso campione di oggetti a piu' date e stampa una tabella per ciascuna.
"""

import re
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.time import Time
from astroquery.jplhorizons import Horizons

from jpod.propagator.db_loader import get_asteroid_database, normalize_designation
from jpod.propagator.propagation import propagate
from jpod.propagator.ephemeris import ASTEROID_PERTURBER_GM_KM3_S2

# ----------------------------- CONFIGURAZIONE -----------------------------
PROJECT_ROOT = "/Users/vanessavichi/Desktop/j-pod"
OBS_CODE = "Z32"
EXPOSURE_S = 60.0

# Date del test. None = epoca del catalogo di ciascun oggetto (nessuna integrazione).
# Aggiungi o togli voci a piacere.
DATES = {
    "catalogo": None,
    "2040-11-22": Time("2040-11-22T18:41:51", scale="utc"),
    # "2024-06-01": Time("2024-06-01T00:00:00", scale="utc"),
}

NAMES = None   # oppure lista, es. ["671", "1608"]
N_NUMBERED = 25
N_PROVISIONAL = 25
SEED = 1
SAVE_CSV = True
# ---------------------------------------------------------------------------

STATE = ["x", "y", "z", "vx", "vy", "vz"]
COV = [f"cov_cart_{i}{j}" for i in range(1, 7) for j in range(i, 7)]
PERTURBERS = {str(b - 2000000) for b in ASTEROID_PERTURBER_GM_KM3_S2}


def hz_id(des):
    return des if des.isdigit() else re.sub(r"^(\d{4})([A-Z])", r"\1 \2", des)


def hz_observer(des, jd_utc):
    """RA/DEC astrometrici (quantita' 1) di Horizons, ICRS."""
    eph = Horizons(id=hz_id(des), id_type="smallbody", location=OBS_CODE,
                   epochs=jd_utc).ephemerides(quantities="1")
    return float(eph["RA"][0]), float(eph["DEC"][0])


def hz_state(des, epoch_mjd_tt):
    jd_tdb = Time(epoch_mjd_tt, format="mjd", scale="tt").tdb.jd
    v = Horizons(id=hz_id(des), id_type="smallbody", location="500@10",
                 epochs=jd_tdb).vectors(refplane="ecliptic")
    pos = [float(v[c][0]) for c in ("x", "y", "z")]
    vel = [float(v[c][0]) * 365.25 for c in ("vx", "vy", "vz")]   # AU/d -> AU/yr
    return pos + vel


def offset_east_north(ra_ref, dec_ref, ra_other, dec_other):
    """Offset (other - ref) in arcsec: (verso est con cos(dec), verso nord)."""
    dra = ((ra_other - ra_ref + 180.0) % 360.0) - 180.0
    return dra * np.cos(np.radians(dec_ref)) * 3600.0, (dec_other - dec_ref) * 3600.0


def ellipse_metric(dx, dy, smaa, smia, pa_deg):
    """((a/SMAA)^2 + (b/SMIA)^2); <= 1 => offset dentro l'ellisse 3 sigma."""
    pa = np.radians(pa_deg)
    a = dy * np.cos(pa) + dx * np.sin(pa)
    b = -dy * np.sin(pa) + dx * np.cos(pa)
    return (a / smaa) ** 2 + (b / smia) ** 2


# ------------------------------ Campione -----------------------------------
db = get_asteroid_database(PROJECT_ROOT)
df = db.df

if NAMES is not None:
    NAMES = [normalize_designation(n) for n in NAMES]
    missing = [n for n in NAMES if n not in df.index]
    if missing:
        print("Non nel catalogo:", missing)
    NAMES = [n for n in NAMES if n in df.index]
else:
    rng = np.random.default_rng(SEED)
    idx = df.index.to_series()
    ok = ~idx.isin(PERTURBERS)
    numbered = idx[ok & idx.str.isdigit()]
    prov = idx[ok & ~idx.str.isdigit()]
    NAMES = (list(rng.choice(numbered, N_NUMBERED, replace=False)) +
             list(rng.choice(prov, N_PROVISIONAL, replace=False)))
print(f"{len(NAMES)} oggetti:", NAMES, "\n")

sample = df.loc[NAMES].copy()

# ------------------- Stati Horizons per il test B (una volta sola) ---------
# Lo stato all'epoca del catalogo non dipende dalla data del test.
dfb = sample.copy()
dfb[COV] = np.nan                  # niente covarianza: B misura solo la dinamica
failed = []
for des in NAMES:
    try:
        dfb.loc[des, STATE] = hz_state(des, dfb.loc[des, "epoch_mjd_tdt"])
    except Exception as exc:
        failed.append(des)
        print(f"[B] stato Horizons non disponibile per {des}: {exc}")
dfb = dfb.drop(index=failed)


def run_date(label, date):
    """Esegue test A e B a una data; date=None => epoca catalogo di ogni oggetto."""
    # Gruppi (data di valutazione, oggetti): per "catalogo" uno per ogni epoca.
    if date is None:
        groups = [(Time(float(ep), format="mjd", scale="tt"), list(sub.index))
                  for ep, sub in sample.groupby("epoch_mjd_tdt")]
    else:
        groups = [(date, list(sample.index))]

    rows = []
    for start, names in groups:
        epochs = (start, start, start + EXPOSURE_S * u.s)
        res_a = propagate(sample.loc[names].copy(), epochs, OBS_CODE, PROJECT_ROOT)
        names_b = [n for n in names if n in dfb.index]
        res_b = propagate(dfb.loc[names_b].copy(), epochs, OBS_CODE, PROJECT_ROOT) \
            if names_b else {}
        jd = start.utc.jd

        for des in names:
            try:
                ra_h, dec_h = hz_observer(des, jd)
            except Exception as exc:
                print(f"[Horizons] {des} ({label}): {exc}")
                continue
            ep_cat = float(sample.loc[des, "epoch_mjd_tdt"])
            row = {"des": des,
                   "dt_yr": float((start.tt.mjd - ep_cat) / 365.25)}   # distanza dall'epoca
            for tag, res in (("A", res_a), ("B", res_b)):
                if des not in res:
                    continue
                r = res[des]
                dx, dy = offset_east_north(r["RA"], r["DEC"], ra_h, dec_h)
                row[f"{tag}_off"] = float(np.hypot(dx, dy))
                if tag == "A" and r["SMAA_3sigma"] is not None:
                    m = ellipse_metric(dx, dy, r["SMAA_3sigma"], r["SMIA_3sigma"],
                                       r["LOV_PA"])
                    row.update({"dx_E": float(dx), "dy_N": float(dy),
                                "SMAA3s": float(r["SMAA_3sigma"]),
                                "SMIA3s": float(r["SMIA_3sigma"]),
                                "metric": float(m),
                                "n_sigma": float(3.0 * np.sqrt(m)),
                                "inside_3s": bool(m <= 1.0)})
            rows.append(row)
    return pd.DataFrame(rows).set_index("des")


pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", 200)

summary = []
for label, date in DATES.items():
    print("=" * 100)
    print(f"DATA: {label}")
    print("=" * 100)
    out = run_date(label, date)
    print(out.round(4))
    if SAVE_CSV:
        out.to_csv(f"test_horizons_{label}.csv")

    entry = {"data": label, "n": len(out),
             "A_med": out["A_off"].median(), "A_max": out["A_off"].max(),
             "B_med": out["B_off"].median(), "B_max": out["B_off"].max()}
    if "inside_3s" in out:
        valid = out["inside_3s"].dropna().astype(bool)
        entry["dentro_3s"] = f"{int(valid.sum())}/{len(valid)}"
        print(f"\nDentro l'ellisse 3-sigma: {entry['dentro_3s']}")
        print("Fuori:", list(valid.index[~valid]))
    summary.append(entry)
    print()

print("=" * 100)
print("RIEPILOGO (offset in arcsec)")
print("=" * 100)
print(pd.DataFrame(summary).set_index("data").round(4))