"""Check the A2 column of the state-transition matrix against finite
differences in A2 (synthetic Yarkovsky orbit built from the first
gravity-only catalog row).

    python validation/check_a2_variational.py DE440_BSP CATALOG
"""
import sys
import numpy as np
import pandas as pd
from astropy.time import Time
from jpod.propagator.assist_propagation import default_settings, make_ephem, propagate_states
from jpod.config import ASSIST_FORCES

de440, catalog_path = sys.argv[1:3]
settings = default_settings(de440, None, tuple(f for f in ASSIST_FORCES if f != "ASTEROIDS"))
ephem = make_ephem(settings)
catalog = pd.read_parquet(catalog_path)
record = catalog[catalog["n_fitted"] == 0].iloc[0].to_dict()  # a gravity-only orbit to add A2 to

A2 = -2.9e-14            # au/d^2 (Apophis-like)
SCALE = 1e-10            # covariance A2 unit (file units -> au/d^2)
SIGMA_A2_FILE = 0.02e-4  # 1-sigma of A2 in file units
cov6 = np.asarray(record["covariance"]).reshape(6, 6)
cov7 = np.zeros((7, 7)); cov7[:6, :6] = cov6; cov7[6, 6] = SIGMA_A2_FILE**2
record7 = dict(record, A2_au_d2=A2, n_fitted=1, A2_param_scale=SCALE, covariance=cov7.ravel())

times = Time(["2015-01-01", "2020-06-01", "2030-01-01"], scale="utc")
t_rel = np.sort(times.tdb.jd - ephem.jd_ref)
states, phi, _ = propagate_states(ephem, settings, record7, t_rel)
h = 1e-15  # au/d^2
plus, _, _ = propagate_states(ephem, settings, dict(record7, A2_au_d2=A2 + h), t_rel)
minus, _, _ = propagate_states(ephem, settings, dict(record7, A2_au_d2=A2 - h), t_rel)
fd = (plus - minus) / (2 * h) * SCALE  # per file unit, like phi[:, :, 6]
err = np.max(np.abs(fd - phi[:, :, 6])) / np.max(np.abs(phi[:, :, 6]))
print("A2 column max relative error vs finite differences:", f"{err:.2e}")
no_yarko, _, _ = propagate_states(ephem, settings, dict(record, A2_au_d2=0.0), t_rel)
print("Yarkovsky displacement [km] at", times.iso, ":",
      np.round(np.linalg.norm(states[:, :3] - no_yarko[:, :3], axis=1) * 1.495978707e8, 1))
assert err < 1e-4
