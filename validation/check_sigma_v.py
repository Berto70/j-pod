"""Checks of the per-pair predicted-magnitude uncertainty (--sigmav model).

    python validation/check_sigma_v.py

1. The phase-function term equals the analytic derivative of the H,G magnitude,
   |dV/dG| * SIGMA_G, to second order in SIGMA_G.
2. At zero phase angle the term vanishes (Phi1 = Phi2 = 1), so sigma_V reduces to
   sqrt(sigma_H^2 + (A0 / (2 sqrt 2))^2 + sigma_colour^2).
3. The lightcurve term matches the standard deviation of a sampled sinusoid.
4. With every term but sigma_H set to zero, P_mag equals the constant-sigma P_mag.
5. sigma_V grows monotonically with phase angle for G = 0.15.
6. Bad inputs raise instead of returning numbers.
Exits with status 1 on the first failure.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpod.detection import magnitude_probability, predicted_magnitude_sigma  # noqa: E402
from jpod.propagator.magnitude import _bowell_phi  # noqa: E402


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        sys.exit(1)


alpha = np.array([5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0])
G = np.full_like(alpha, 0.15)
sigma_g = 0.1

# 1. phase-function term vs analytic derivative
only_g = predicted_magnitude_sigma(G, alpha, 0.0, sigma_g, 0.0, 0.0, 0.0)
phi1 = _bowell_phi(np.radians(alpha), 0)
phi2 = _bowell_phi(np.radians(alpha), 1)
dv_dg = -2.5 / np.log(10) * (phi2 - phi1) / ((1 - G) * phi1 + G * phi2)
analytic = np.abs(dv_dg) * sigma_g
check("G term = |dV/dG| sigma_G", np.allclose(only_g, analytic, rtol=0.02, atol=1e-4),
      f"max rel diff {np.max(np.abs(only_g / analytic - 1)):.4f}; "
      f"values {np.round(only_g, 3).tolist()} at {alpha.tolist()} deg")

# 2. zero phase angle
s0 = predicted_magnitude_sigma(np.array([0.15]), np.array([0.0]), 0.3, sigma_g, 0.25, 0.03, 0.05)
expected0 = np.sqrt(0.3**2 + (0.25 / (2 * np.sqrt(2)))**2 + 0.05**2)
check("alpha = 0 limit", np.isclose(s0[0], expected0, rtol=1e-6), f"{s0[0]:.5f} vs {expected0:.5f}")

# 3. lightcurve term vs a sampled sinusoid of peak-to-peak amplitude A
rng = np.random.default_rng(20261214)
a_deg, A0, slope = 40.0, 0.25, 0.03
A = A0 * (1 + slope * a_deg)
samples = (A / 2) * np.sin(rng.uniform(0, 2 * np.pi, 400_000))
only_lc = predicted_magnitude_sigma(np.array([0.15]), np.array([a_deg]), 0.0, 0.0, A0, slope, 0.0)
check("lightcurve term = std of sinusoid", np.isclose(only_lc[0], samples.std(), rtol=0.01),
      f"{only_lc[0]:.4f} vs sampled {samples.std():.4f}")

# 4. reduces to the constant-sigma model
m = np.array([19.0, 20.5, 21.0, 21.7])
const = predicted_magnitude_sigma(np.full(4, 0.15), np.full(4, 30.0), 0.5, 0.0, 0.0, 0.0, 0.0)
check("constant limit", np.allclose(magnitude_probability(m, 21.0, const), norm.cdf((21.0 - m) / 0.5)))

# 5. monotonic in phase angle
grid = np.linspace(0, 120, 121)
s = predicted_magnitude_sigma(np.full_like(grid, 0.15), grid, 0.3, 0.1, 0.25, 0.03, 0.05)
check("monotonic in phase angle", np.all(np.diff(s) >= -1e-12),
      f"sigma_V = {s[0]:.3f} at 0 deg, {s[30]:.3f} at 30, {s[60]:.3f} at 60, {s[120]:.3f} at 120")

# 6. failures are loud
for label, args in (("negative sigma_h", (G, alpha, -0.1, 0.1, 0.25, 0.03, 0.0)),
                    ("shape mismatch", (G, alpha[:3], 0.3, 0.1, 0.25, 0.03, 0.0)),
                    ("alpha = 180 deg", (np.array([0.15]), np.array([180.0]), 0.3, 0.1, 0.25, 0.03, 0.0))):
    try:
        with np.errstate(all="ignore"):
            predicted_magnitude_sigma(*args)
    except ValueError:
        check(f"raises on {label}", True)
    else:
        check(f"raises on {label}", False)

nan_row = predicted_magnitude_sigma(np.array([np.nan, 0.15]), np.array([20.0, 20.0]), 0.3, 0.1, 0.25, 0.03, 0.0)
check("NaN G gives NaN (caller decides)", np.isnan(nan_row[0]) and np.isfinite(nan_row[1]))
print("all checks passed")
