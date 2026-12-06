"""Read NEOCC OEF2.0 Keplerian files (.ke1) and convert them to Cartesian states.

File conventions (verified against the OrbFit source, `orbit_elements.f90`,
which the NEOCC/Aegis files follow; see Section 2 of docs/pipeline_guide.md):

* ``refsys = ECLM J2000``: mean ecliptic and equinox of J2000.
* ``KEP``: heliocentric osculating a [au], e, i, Omega, omega, M [deg].
* ``MJD ... TDT``: epoch in Terrestrial Time (TDT = TT).
* ``MAG``: H and G of the IAU H,G system.
* ``LSP nmod ndp nd [list]``: non-gravitational model, number of dynamical
  parameters, dimension nd of the covariance (6 + number of fitted parameters).
* ``NGR``: dynamical-parameter vector when nmod > 0. For nmod = 1 it is
  (A/M [m^2/t], A2 [1e-10 au/d^2]).
* ``COV``: the nd(nd+1)/2 upper-triangle elements of the covariance, row by row,
  in the units of the elements as written (au, deg).
* ``COR``: correlation matrix in the same layout (not used).

The conversion to Cartesian uses the two-body Sun-only gravitational parameter
mu = k^2 (Gaussian constant), as OrbFit does for KEP elements.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Gaussian gravitational constant [au^{3/2} d^{-1} Msun^{-1/2}] (IAU 1976, OrbFit `gms`).
GAUSS_K = 0.01720209895
MU_SUN_AU3_D2 = GAUSS_K**2

# OrbFit writes the Yarkovsky A2 in NGR in units of 1e-10 au/d^2
# (`secacc = 1.d-10/rr**yark_exp * trans/trans_size` in yark_pert.f90).
# Checked with validation/check_neocc_ngr.py (2026-12): 101955_Bennu.ke1,
# NGR A2 = -4.604765e-04 -> -4.605e-14 au/d^2, and 99942_Apophis.ke1,
# NGR A2 = -2.900129e-04 -> -2.900e-14 au/d^2 (JPL solution 220: -2.901e-14).
OEF_A2_UNIT_AU_D2 = 1.0e-10

_ANGLE_SLOTS = (2, 3, 4, 5)  # elements written in degrees


class NeoccFormatError(ValueError):
    """The file does not follow the OEF2.0 conventions this reader supports."""


@dataclass(frozen=True)
class NeoccOrbit:
    designation: str
    source_file: str
    refsys: str
    epoch_mjd_tt: float
    kep: np.ndarray                 # a [au], e, i, Omega, omega, M [deg]
    H: float
    G: float
    nongrav_model: int              # OrbFit nmod
    nongrav_params: np.ndarray      # NGR vector as written (empty if nmod = 0)
    fitted_params: tuple[int, ...]  # LSP list of fitted dynamical parameters
    covariance: np.ndarray | None   # nd x nd, units of the elements as written
    orbit_type: str = ""            # '! ORB_TYPE' comment (Amor, Apollo, ...)
    pha: str = ""                   # '! PHA' comment (T/F)
    comments: dict = field(default_factory=dict)


def _floats(text, path, tag):
    try:
        return [float(token.replace("D", "E").replace("d", "e")) for token in text.split()]
    except ValueError as exc:
        raise NeoccFormatError(f"{path}: cannot parse {tag} values {text!r}") from exc


def read_ke1(path) -> NeoccOrbit:
    """Parse one NEOCC OEF2.0 Keplerian file."""
    path = Path(path)
    lines = path.read_text().splitlines()

    header = {}
    body_start = None
    for index, line in enumerate(lines):
        if line.strip() == "END_OF_HEADER":
            body_start = index + 1
            break
        if "=" in line:
            key, value = line.split("=", 1)
            header[key.strip()] = value.split("!", 1)[0].strip().strip("'").strip()
    if body_start is None:
        raise NeoccFormatError(f"{path}: END_OF_HEADER not found")
    if header.get("format") != "OEF2.0":
        raise NeoccFormatError(f"{path}: unsupported format {header.get('format')!r}")
    refsys = " ".join(header.get("refsys", "").split())
    if refsys != "ECLM J2000":
        raise NeoccFormatError(f"{path}: unsupported reference system {refsys!r}")

    designation = None
    records: dict[str, list[str]] = {}
    comments = {}
    for line in lines[body_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("!"):
            parts = stripped[1:].split(None, 1)
            if parts:
                comments[parts[0]] = parts[1].strip() if len(parts) > 1 else ""
            continue
        tag = stripped.split(None, 1)[0]
        if designation is None and tag not in {"KEP", "EQU", "CAR", "COM"}:
            designation = stripped
            continue
        records.setdefault(tag, []).append(stripped[len(tag):].strip())

    if designation is None:
        raise NeoccFormatError(f"{path}: designation line not found")
    if "KEP" not in records:
        raise NeoccFormatError(f"{path}: no KEP record (only Keplerian files are supported)")
    if len(records["KEP"]) != 1 or len(records.get("MJD", [])) != 1:
        raise NeoccFormatError(f"{path}: expected exactly one KEP and one MJD record (single orbit)")

    kep = np.array(_floats(records["KEP"][0], path, "KEP"), dtype=float)
    if kep.shape != (6,):
        raise NeoccFormatError(f"{path}: KEP must have 6 values, got {kep.size}")

    mjd_tokens = records["MJD"][0].split()
    if len(mjd_tokens) != 2 or mjd_tokens[1].upper() not in {"TDT", "TT"}:
        raise NeoccFormatError(f"{path}: epoch must be 'MJD <value> TDT', got {records['MJD'][0]!r}")
    epoch_mjd_tt = float(mjd_tokens[0])

    if len(records.get("MAG", [])) != 1:
        raise NeoccFormatError(f"{path}: expected one MAG record (H G)")
    mag = _floats(records["MAG"][0], path, "MAG")
    if len(mag) != 2:
        raise NeoccFormatError(f"{path}: MAG must contain H and G, got {mag}")
    H, G = mag

    if len(records.get("LSP", [])) != 1:
        raise NeoccFormatError(f"{path}: expected one LSP record")
    lsp = [int(token) for token in records["LSP"][0].split()]
    if len(lsp) < 3:
        raise NeoccFormatError(f"{path}: LSP must contain nmod, ndp, nd")
    nmod, ndp, nd = lsp[:3]
    fitted = tuple(lsp[3:])
    if nd != 6 + len(fitted):
        raise NeoccFormatError(
            f"{path}: LSP covariance dimension {nd} != 6 + {len(fitted)} fitted parameters"
        )

    if nmod > 0:
        if len(records.get("NGR", [])) != 1:
            raise NeoccFormatError(f"{path}: nmod={nmod} but no single NGR record")
        ngr = np.array(_floats(records["NGR"][0], path, "NGR"), dtype=float)
        if ngr.size != ndp:
            raise NeoccFormatError(f"{path}: NGR has {ngr.size} values, LSP says {ndp}")
    else:
        if "NGR" in records:
            raise NeoccFormatError(f"{path}: NGR record present with nmod=0")
        ngr = np.zeros(0)

    covariance = None
    if "COV" in records:
        values = np.array(
            [value for line in records["COV"] for value in _floats(line, path, "COV")],
            dtype=float,
        )
        expected = nd * (nd + 1) // 2
        if values.size != expected:
            raise NeoccFormatError(
                f"{path}: {values.size} COV values, expected {expected} for nd={nd}"
            )
        covariance = np.zeros((nd, nd))
        covariance[np.triu_indices(nd)] = values  # row-major upper triangle
        covariance = covariance + covariance.T - np.diag(np.diag(covariance))
        _check_covariance(covariance, path)
        if "RMS" in comments:
            rms = np.array(_floats(comments["RMS"], path, "RMS"))
            n_rms = min(rms.size, nd)
            # The RMS comment is printed with 6 significant digits.
            if not np.allclose(np.sqrt(np.diag(covariance))[:n_rms], rms[:n_rms], rtol=1e-4):
                raise NeoccFormatError(
                    f"{path}: sqrt(diag(COV)) disagrees with the RMS comment; "
                    "the COV ordering is not the expected upper triangle"
                )

    return NeoccOrbit(
        designation=designation,
        source_file=str(path),
        refsys=refsys,
        epoch_mjd_tt=epoch_mjd_tt,
        kep=kep,
        H=float(H),
        G=float(G),
        nongrav_model=nmod,
        nongrav_params=ngr,
        fitted_params=fitted,
        covariance=covariance,
        orbit_type=comments.get("ORB_TYPE", "").strip(),
        pha=comments.get("PHA", "").strip(),
        comments=comments,
    )


def _check_covariance(covariance, path):
    if not np.all(np.isfinite(covariance)):
        raise NeoccFormatError(f"{path}: covariance has non-finite values")
    eigenvalues = np.linalg.eigvalsh(covariance)
    scale = np.max(np.abs(eigenvalues))
    # Allow round-off of the 16-digit file values; anything larger is a real problem.
    if eigenvalues[0] < -1e-10 * scale:
        raise NeoccFormatError(
            f"{path}: covariance is not positive semidefinite "
            f"(min eigenvalue {eigenvalues[0]:.3e}, max {scale:.3e})"
        )


# ---------------------------------------------------------------------------
# Keplerian -> Cartesian (heliocentric, ecliptic J2000) and its Jacobian
# ---------------------------------------------------------------------------

def _solve_kepler(mean_anomaly, e):
    """Eccentric anomaly for elliptic orbits; works for complex input (complex step).

    M is first reduced to (-pi, pi] (subtracting a real multiple of 2 pi keeps
    the complex-step part intact), and Newton starts from Danby's guess
    E0 = M + 0.85 e sign(sin M), which converges for all M and 0 <= e < 1. The
    stopping threshold is a few ulps of E: Newton steps cannot get smaller than
    the round-off of E itself.
    """
    turns = np.round(np.real(mean_anomaly) / (2.0 * np.pi))
    M = mean_anomaly - turns * 2.0 * np.pi
    E = M + 0.85 * e * np.sign(np.sin(np.real(M)))
    tolerance = 4.0 * np.finfo(float).eps * np.pi
    for _ in range(50):
        delta = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - delta
        if abs(delta) <= tolerance:
            return E + turns * 2.0 * np.pi
    raise RuntimeError(f"Kepler's equation did not converge (M={mean_anomaly}, e={e})")


def keplerian_to_cartesian(kep_deg, mu):
    """Heliocentric ecliptic state [au, au/d] from (a, e, i, Omega, omega, M[deg]).

    Written with complex-safe operations so that `kepler_jacobian` can use the
    complex-step derivative.
    """
    a, e = kep_deg[0], kep_deg[1]
    if not (np.real(a) > 0 and 0 <= np.real(e) < 1):
        raise ValueError(f"only elliptic orbits are supported (a={a}, e={e})")
    inc, node, peri, mean_anomaly = (kep_deg[k] * np.pi / 180.0 for k in _ANGLE_SLOTS)

    E = _solve_kepler(mean_anomaly, e)
    b_over_a = np.sqrt(1.0 - e * e)
    # Position and velocity in the perifocal frame.
    x_pf = a * (np.cos(E) - e)
    y_pf = a * b_over_a * np.sin(E)
    r = a * (1.0 - e * np.cos(E))
    vx_pf = -np.sqrt(mu * a) / r * np.sin(E)
    vy_pf = np.sqrt(mu * a) / r * b_over_a * np.cos(E)

    cO, sO = np.cos(node), np.sin(node)
    cw, sw = np.cos(peri), np.sin(peri)
    ci, si = np.cos(inc), np.sin(inc)
    P = np.array([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si])
    Q = np.array([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si])
    position = x_pf * P + y_pf * Q
    velocity = vx_pf * P + vy_pf * Q
    return np.concatenate([position, velocity])


def kepler_jacobian(kep_deg, mu):
    """d(x, y, z, vx, vy, vz)/d(a, e, i, Omega, omega, M[deg]) by complex step."""
    kep_deg = np.asarray(kep_deg, dtype=float)
    jacobian = np.empty((6, 6))
    for k in range(6):
        h = 1e-20 * max(1.0, abs(kep_deg[k]))
        perturbed = kep_deg.astype(complex)
        perturbed[k] += 1j * h
        jacobian[:, k] = keplerian_to_cartesian(perturbed, mu).imag / h
    return jacobian


def cartesian_state_and_covariance(orbit: NeoccOrbit, mu=MU_SUN_AU3_D2):
    """Heliocentric ecliptic-J2000 state [au, au/d] and its covariance.

    The returned covariance has dimension 6 + n_fitted. The non-gravitational
    rows and columns are carried unchanged in the units of the file.
    """
    state = keplerian_to_cartesian(orbit.kep, mu).real
    if orbit.covariance is None:
        return state, None
    nd = orbit.covariance.shape[0]
    transform = np.eye(nd)
    transform[:6, :6] = kepler_jacobian(orbit.kep, mu)
    covariance = transform @ orbit.covariance @ transform.T
    covariance = 0.5 * (covariance + covariance.T)
    return state, covariance
