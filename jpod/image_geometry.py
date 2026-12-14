"""Image loading and geometry: WCS, orientation, ellipse angles, overlap filter."""

import warnings
from dataclasses import dataclass

import astropy.units as u
from astropy.table import Column
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from .fits_header.obscodes import load_obscodes_safe
from .fits_header.metadata import ImageUnitKind, resolve_header_metadata


@dataclass
class ImageInfo:
    """Everything we need to know about the FITS image."""
    data: np.ndarray | None   # None when loaded with read_data=False
    wcs: WCS
    nx: int
    ny: int
    center: SkyCoord          # sky position of the image center
    corners: SkyCoord         # sky positions of the 4 corners
    pixel_scale: float        # arcsec/pixel (square pixels assumed)
    observatory_code: str     # MPC observatory code
    obs_code_source: str      # where the code was found
    date_obs: Time            # time written in the header
    start_obs: Time           # start of the exposure (UTC)
    end_obs: Time             # end of the exposure (UTC)
    exptime: u.Quantity | None
    time_source: str          # where the time was found
    header_fwhm: float | None # Header FWHM normalized to pixels
    header_lim_mag: float | None # Header limiting magnitude (in the image's native filter)
    header_lim_mag_aperture: str | None # aperture of MAGLIM (MAGLIMAP card), e.g. "2FWHM"
    header_zero_points: tuple[tuple[str, float], ...]
    header_saturation: float | None
    header_gain_e_per_adu: float | None
    filter_name: str | None
    image_unit_kind: ImageUnitKind = "unknown"
    bunit: str | None = None
    image_unit_source: str | None = None
    image_unit_reason: str | None = None
    texptime: u.Quantity | None = None
    texptime_source: str | None = None
    observation_duration: u.Quantity | None = None
    trail_duration: u.Quantity | None = None
    trail_duration_source: str | None = None
    header_fwhm_value: float | None = None
    header_fwhm_unit: str | None = None
    header_fwhm_source: str | None = None
    header_profile: str = "generic"
    header: fits.Header | None = None   # copy of the image HDU's header


def build_wcs(header):
    """WCS of an image header, without two known, harmless astropy notices.

    * RADECSYS is the deprecated name of RADESYS. When both are present, WCSLIB
      uses RADESYS (for T80Cam: 'ICRS', written by SCAMP with the astrometric
      solution) and only warns about RADECSYS ('FK5'), so RADECSYS is dropped
      from a copy of the header. With RADECSYS alone, the header is unchanged
      and the warning still shows.
    * 'datfix' only reports that MJD-OBS/MJD-END were derived from DATE-OBS/
      DATE-END inside the WCS object; J-POD takes its times from
      fits_header.metadata, never from the WCS. Only this notice is silenced;
      every other FITSFixedWarning still shows.
    """
    wcs_header = header.copy()
    if "RADESYS" in wcs_header and "RADECSYS" in wcs_header:
        wcs_header.remove("RADECSYS", remove_all=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="'datfix' made the change", category=FITSFixedWarning)
        return WCS(wcs_header)


def load_image(fits_file: str, observatory_code = None, time_reference = None, date_obs = None, obscodes_json = None, read_data: bool = True)-> ImageInfo:
    """Read the FITS file and return an ImageInfo.
    observatory_code : fallback code used only if neither the header nor
        obscodes_json provides a code; otherwise it defaults to geocentric 500
    time_reference : None (automatic) or 'start', 'mid', 'end' to force what the time in the header means
    obscodes_json: path of the MPC JSON list of observatory codes
    date_obs: force the observation time (UTC string); if None it is taken from the header
    read_data: if False, only the header is read (data=None); used by the image index of the
        propagation stage, which needs WCS and times but not pixels
    """
    with fits.open(fits_file) as hdul:
        image_hdu = hdul[0] if hdul[0].header.get("NAXIS", 0) >= 2 else None
        if image_hdu is None:
            image_hdus = [
                hdu for hdu in hdul[1:]
                if hdu.is_image and hdu.header.get("NAXIS", 0) >= 2
            ]
            image_hdu = next(
                (
                    hdu for hdu in image_hdus
                    if str(hdu.header.get("EXTNAME", "")).strip().upper() == "IMAGE"
                ),
                image_hdus[0] if image_hdus else None,
            )
        if image_hdu is None:
            raise ValueError(f"No image HDU found in FITS file: {fits_file}")

        header = image_hdu.header.copy()
        if read_data:
            image_data = image_hdu.data
            if image_data is None:
                raise ValueError(f"Image HDU contains no data in FITS file: {fits_file}")
            data = image_data.copy()
        else:
            data = None

    nx, ny = header["NAXIS1"], header["NAXIS2"]
    w = build_wcs(header)

    center = SkyCoord.from_pixel((nx - 1) / 2, (ny - 1) / 2, w)
    corners = SkyCoord.from_pixel(
        np.array([0, nx - 1, nx - 1, 0]),
        np.array([0, 0, ny - 1, ny - 1]),
        w,
    )
    scale = proj_plane_pixel_scales(w.celestial)[0] * 3600
    obscodes = load_obscodes_safe(obscodes_json)
    metadata = resolve_header_metadata(
        header,
        float(scale),
        observatory_code,
        obscodes,
        time_reference,
        date_obs,
    )

    return ImageInfo(
        data=data,
        wcs=w,
        nx=nx,
        ny=ny,
        center=center,
        corners=corners,
        pixel_scale=float(scale),
        observatory_code=metadata.observatory_code,
        obs_code_source=metadata.obs_code_source,
        date_obs=metadata.date_obs,
        start_obs=metadata.start_obs,
        end_obs=metadata.end_obs,
        exptime=metadata.exptime,
        texptime=metadata.texptime,
        texptime_source=metadata.texptime_source,
        time_source=metadata.time_source,
        header_fwhm=metadata.header_fwhm_pixels,
        header_lim_mag=metadata.header_lim_mag,
        header_lim_mag_aperture=metadata.header_lim_mag_aperture,
        header_zero_points=metadata.header_zero_points,
        header_saturation=metadata.header_saturation,
        header_gain_e_per_adu=metadata.header_gain_e_per_adu,
        filter_name=metadata.filter_name,
        image_unit_kind=metadata.image_unit_kind,
        bunit=metadata.bunit,
        image_unit_source=metadata.image_unit_source,
        image_unit_reason=metadata.image_unit_reason,
        observation_duration=metadata.observation_duration,
        trail_duration=metadata.trail_duration,
        trail_duration_source=metadata.trail_duration_source,
        header_fwhm_value=metadata.header_fwhm_value,
        header_fwhm_unit=metadata.header_fwhm_unit,
        header_fwhm_source=metadata.header_fwhm_source,
        header_profile=metadata.profile_name,
        header=header,
    )


def describe_time(info: ImageInfo) -> list[str]:
    """Lines describing the observation time, for the terminal."""
    lines = [f"Time in header: {info.date_obs.isot} UTC ({info.time_source})"]
    if info.exptime is not None:
        lines.append(
            f"Exposure-time value (photometry): "
            f"{info.exptime.to_value(u.s):.3f} s."
        )
    if info.texptime is not None:
        lines.append(
            f"Total exposure time: {info.texptime.to_value(u.s):.3f} s "
            f"({info.texptime_source})."
        )
    if info.observation_duration is not None:
        lines.append(
            f"Observation interval: {info.start_obs.isot} to {info.end_obs.isot} "
            f"UTC ({info.observation_duration.to_value(u.s):.3f} s)."
        )
    if info.trail_duration is not None:
        lines.append(
            f"Trail duration used: {info.trail_duration.to_value(u.s):.3f} s "
            f"({info.trail_duration_source}; "
            f"{info.header_profile} profile preference)."
        )
    return lines


def describe_units(info: ImageInfo) -> list[str]:
    """Lines describing image pixel units and the units of header FWHM."""
    unit_label = {
        "adu": "integrated ADU/DN",
        "electron": "integrated electrons",
        "adu_per_second": "ADU/DN per second",
        "electron_per_second": "electrons per second",
        "unknown": "unknown",
    }[info.image_unit_kind]
    details = []
    if info.bunit:
        details.append(f"BUNIT={info.bunit!r}")
    if info.image_unit_source:
        details.append(f"evidence: {info.image_unit_source}")
    suffix = f" ({'; '.join(details)})" if details else ""
    lines = [f"Image pixel units: {unit_label}{suffix}."]
    if info.image_unit_kind == "unknown":
        lines.append(
            f"Unit note: {info.image_unit_reason}. Automatic V_lim and "
            "catalog-based zero-point calibration require recognized units."
        )
    return lines


def sky_direction_angle(w: WCS, coords, position_angle, step=10 * u.arcsec):
    """Angle in the image of a sky direction, at one or many positions.

    position_angle is measured from North through East (0 = N, 90 = E).
    The result is in degrees, counterclockwise from the +x axis
    (0 = right, 90 = up), assuming y increases upward in the image.
    """
    x0, y0 = w.world_to_pixel(coords)                             # starting pixel
    shifted = coords.directional_offset_by(position_angle, step)  # small step on the sky
    x1, y1 = w.world_to_pixel(shifted)                            # back to pixels
    return np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 360.0


def image_orientation(w: WCS, coords):
    """Angle of North and East in the image, and the parity of the image.

    parity = +1 if East is counterclockwise from North, -1 if mirrored.
    """
    angle_north = sky_direction_angle(w, coords, 0 * u.deg)
    angle_east = sky_direction_angle(w, coords, 90 * u.deg)
    parity = 1 if ((angle_east - angle_north) % 360.0) < 180.0 else -1
    return angle_north, angle_east, parity


# The distortion terms of a WCS (TPV, SIP) are fitted over the image only, and
# astropy cannot invert them far from it: for a T80Cam TPV solution
# world_to_pixel departs from the plain projection by ~140 px at 1.5 deg and ~340 px
# at 2 deg from the centre (the polynomial is extrapolated there), and returns NaN
# beyond ~4 deg. An object with a large 3-sigma ellipse can be that far away and
# still overlap the image, so sky positions farther than FAR_FIELD_RADII image
# radii (centre to corner) from the centre are projected with the WCS without
# its non-linear distortion terms (undistorted_wcs).
FAR_FIELD_RADII = 1.5


def undistorted_wcs(info: ImageInfo) -> WCS:
    """The image's celestial WCS without its non-linear distortion terms.

    For TAN (with or without SIP) and TPV headers it is a plain TAN WCS with the
    same reference point. TPV keeps its constant and linear terms (PVi_0, PVi_1,
    PVi_2; PV1_1 is ~1.002 for T80Cam), folded into CD and CRPIX. Astropy
    translates TPV to TAN with a hidden polynomial, so the WCS is rebuilt rather
    than copied. Any other projection is returned as it is.
    """
    w = info.wcs.celestial
    header = info.header if info.header is not None else w.to_header()
    ctype = [str(header.get(f"CTYPE{i}", c)) for i, c in zip((1, 2), w.wcs.ctype)]
    projections = {c[5:8] for c in ctype}
    if not projections <= {"TAN", "TPV"}:
        return w
    cd = w.pixel_scale_matrix
    crpix = np.array(w.wcs.crpix, dtype=float)
    if projections == {"TPV"}:
        def pv(i, m, default=0.0):
            return float(header.get(f"PV{i}_{m}", default))
        # TPV: xi' = PV1_0 + PV1_1 xi + PV1_2 eta + ..., eta' = PV2_0 + PV2_1 eta + PV2_2 xi + ...
        linear = np.array([[pv(1, 1, 1.0), pv(1, 2)], [pv(2, 2), pv(2, 1, 1.0)]])
        offset = np.array([pv(1, 0), pv(2, 0)])
        cd = linear @ cd
        crpix = crpix - np.linalg.solve(cd, offset)
    lin = WCS(naxis=2)
    lin.wcs.ctype = [c[:5] + "TAN" for c in ctype]
    lin.wcs.crval = w.wcs.crval
    lin.wcs.crpix = crpix
    lin.wcs.cd = cd
    lin.wcs.radesys = w.wcs.radesys
    if np.isfinite(w.wcs.equinox):
        lin.wcs.equinox = w.wcs.equinox
    lin.wcs.set()
    return lin


def far_from_image(info: ImageInfo, coords) -> np.ndarray:
    """True where a sky position is farther than FAR_FIELD_RADII image radii
    from the image centre (projected with undistorted_wcs)."""
    radius = info.corners.separation(info.center).max()
    return np.atleast_1d(coords.separation(info.center) > FAR_FIELD_RADII * radius)


def add_ellipse_image_angle(table, info: ImageInfo):
    """Add 'ellipse_angle': orientation of the uncertainty ellipse's major
    axis in the image (deg, CCW from +x, 0 = right, 90 = up), in [0, 180).
    Far from the image (far_from_image) it is measured with the undistorted WCS."""
    angles = np.full(len(table), np.nan)

    pa = u.Quantity(table["LOV_PA"]).to(u.deg)
    ok = np.flatnonzero(np.isfinite(pa.value))
    if ok.size:
        coords = SkyCoord(
            u.Quantity(table["RA"]).to(u.deg)[ok],
            u.Quantity(table["DEC"]).to(u.deg)[ok],
            frame="icrs",
        )
        far = far_from_image(info, coords)
        # Both ends of the 10" step use the WCS chosen for the object's position.
        for rows, w in ((~far, info.wcs), (far, None)):
            if rows.any():
                w = w if w is not None else undistorted_wcs(info)
                # An ellipse is symmetric under a 180 deg rotation.
                angles[ok[rows]] = sky_direction_angle(w, coords[rows], pa[ok][rows]) % 180.0

    table["ellipse_angle"] = angles * u.deg


def sky_to_pixel(info: ImageInfo, coords):
    """Pixel positions of sky positions (arrays); those far from the image
    (far_from_image) through the undistorted WCS."""
    x = np.full(len(coords), np.nan)
    y = np.full(len(coords), np.nan)
    far = far_from_image(info, coords)
    for rows, w in ((~far, info.wcs), (far, None)):
        if rows.any():
            w = w if w is not None else undistorted_wcs(info)
            x[rows], y[rows] = w.world_to_pixel(coords[rows])
    return x, y


def ellipse_overlaps_image(x, y, a, b, angle_deg, nx, ny, n_samples=720)-> bool:
    """True if the ellipse (center x,y; semi-axes a,b in pixels; major axis at
    angle_deg CCW from +x) overlaps the image rectangle."""
    xmin, xmax, ymin, ymax = -0.5, nx - 0.5, -0.5, ny - 0.5

    def inside(px, py):
        return (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)

    # 1. center inside the image
    if inside(x, y):
        return True

    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)

    # 2. some point of the outline inside the image
    t = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    ex = x + a * np.cos(t) * c - b * np.sin(t) * s
    ey = y + a * np.cos(t) * s + b * np.sin(t) * c
    if np.any(inside(ex, ey)):
        return True

    # 3. ellipse containing the image: some corner inside the ellipse. A
    #    degenerate ellipse (zero minor axis: a needle, as for very elongated
    #    covariances) has no area and cannot contain a corner.
    if a == 0 or b == 0:
        return False
    cx = np.array([xmin, xmax, xmax, xmin]) - x
    cy = np.array([ymin, ymin, ymax, ymax]) - y
    u_ = cx * c + cy * s
    v_ = -cx * s + cy * c
    return bool(np.any((u_ / a) ** 2 + (v_ / b) ** 2 <= 1))


def filter_in_image(table, info: ImageInfo):
    """Keep objects whose 3-sigma ellipse, at the start or at the end of the
    exposure, overlaps the image. Adds the columns 'x_pix', 'y_pix' (pixel
    position at the start of the exposure) and 'x_pix_end', 'y_pix_end'.
    Positions far from the image use the undistorted WCS (sky_to_pixel).
    """
    nx, ny, scale = info.nx, info.ny, info.pixel_scale
    def to_pixel(ra_name, dec_name):
        coords = SkyCoord(u.Quantity(table[ra_name]).to(u.deg),
                          u.Quantity(table[dec_name]).to(u.deg), frame = "icrs")
        return sky_to_pixel(info, coords)
    
    x, y = to_pixel("RA", "DEC")
    x_end, y_end = to_pixel("RA_end", "DEC_end")

    a = u.Quantity(table["SMAA_3sigma"]).to_value(u.arcsec) / scale
    b = u.Quantity(table["SMIA_3sigma"]).to_value(u.arcsec) / scale
    ang = u.Quantity(table["ellipse_angle"]).to_value(u.deg)
    # Every catalog orbit has a covariance, so every object has an ellipse.
    finite = np.isfinite(a) & np.isfinite(b) & np.isfinite(ang)
    if not finite.all():
        raise ValueError(f"no uncertainty ellipse for: {', '.join(map(str, table['Name'][~finite]))}")

    keep = np.array([ellipse_overlaps_image(x[i], y[i], a[i], b[i], ang[i], nx, ny)
                     or ellipse_overlaps_image(x_end[i], y_end[i], a[i], b[i], ang[i], nx, ny)
                     for i in range(len(table))], dtype=bool)

    table["x_pix"] = x
    table["y_pix"] = y
    table["x_pix_end"] = x_end
    table["y_pix_end"] = y_end
    return table[keep]

def compute_trail_length(info: ImageInfo, table):
    """Add the trail length during the exposure, in arcsec ('trail_length') and
    pixels ('trail_length [px]'): sky_speed times the trail duration chosen from
    the header (TEXPTIME, the observation interval or EXPTIME; see metadata.py).
    NaN when no duration is known.
    """
    exposure_duration = (
        info.trail_duration
        if info.trail_duration is not None
        else (
            info.observation_duration
            if info.observation_duration is not None
            else info.exptime
        )
    )
    if exposure_duration is None:
        table["trail_length"] = np.full(len(table), np.nan) * u.arcsec
        _set_pixel_trail_column(table, np.full(len(table), np.nan))
        return

    sky_speed = table["sky_speed"] # already in arcsec/hour
    exptime = exposure_duration.to(u.s)
    pixel_scale = info.pixel_scale * u.arcsec / u.pixel
    trail_length = (sky_speed * exptime).to(u.arcsec)
    table["trail_length"] = trail_length
    pixel_trail = (trail_length / pixel_scale).to_value(u.pixel)
    _set_pixel_trail_column(table, pixel_trail)


def _set_pixel_trail_column(table, values):
    """Set the plain numeric pixel column with an explicit Astropy name."""
    column = Column(np.asarray(values), name="trail_length [px]")
    if "trail_length [px]" in table.colnames:
        table.replace_column("trail_length [px]", column)
    else:
        table.add_column(column)
