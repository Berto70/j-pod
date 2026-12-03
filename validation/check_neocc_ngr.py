"""Check the unit of A2 in NEOCC .ke1 files before propagating Yarkovsky orbits.

    python validation/check_neocc_ngr.py 99942.ke1 [101955.ke1 ...]

J-POD assumes OrbFit's convention: the NGR record holds A2 in units of
1e-10 au/d^2 (`jpod.catalog.neocc.OEF_A2_UNIT_AU_D2`). Compare the printed
values with published ones, e.g. (99942) Apophis A2 ~ -2.9e-14 au/d^2
(ASSIST's Apophis test: -2.901e-14) and (101955) Bennu A2 ~ -4.6e-14 au/d^2.
If they are off by a power of ten, change OEF_A2_UNIT_AU_D2 and rebuild the catalog.
"""

import sys

import numpy as np

from jpod.catalog.neocc import OEF_A2_UNIT_AU_D2, read_ke1

for path in sys.argv[1:]:
    orbit = read_ke1(path)
    if orbit.nongrav_model != 1:
        print(f"{orbit.designation}: no Yarkovsky model (nmod={orbit.nongrav_model})")
        continue
    a2_file = orbit.nongrav_params[1]
    nd = orbit.covariance.shape[0]
    sigma = np.sqrt(orbit.covariance[nd - 1, nd - 1]) if nd > 6 else float("nan")
    print(f"{orbit.designation}: NGR A2 = {a2_file:.6e} (file) -> "
          f"{a2_file * OEF_A2_UNIT_AU_D2:.4e} au/d^2, sigma {sigma * OEF_A2_UNIT_AU_D2:.2e} au/d^2; "
          f"LSP fitted {orbit.fitted_params}, covariance {nd}x{nd}")
