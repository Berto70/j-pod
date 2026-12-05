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
from .fits_header.metadata import (
    ImageUnitKind,
    _classify_image_units,
    resolve_header_metadata,
)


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


def search_radius(info: ImageInfo, margin=0 * u.arcmin):
    """Radius of the circle containing the whole image, plus a margin."""
    distances = info.center.separation(info.corners)
    return np.max(distances).deg * u.deg + margin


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


def add_ellipse_image_angle(table, w: WCS):
    """Add 'ellipse_angle': orientation of the uncertainty ellipse's major
    axis in the image (deg, CCW from +x, 0 = right, 90 = up), in [0, 180)."""
    angles = np.full(len(table), np.nan)

    pa = u.Quantity(table["LOV_PA"]).to(u.deg)
    ok = np.isfinite(pa.value)
    if ok.any():
        coords = SkyCoord(
            u.Quantity(table["RA"]).to(u.deg)[ok],
            u.Quantity(table["DEC"]).to(u.deg)[ok],
            frame="icrs",
        )
        # An ellipse is symmetric under a 180 deg rotation.
        angles[ok] = sky_direction_angle(w, coords, pa[ok]) % 180.0

    table["ellipse_angle"] = angles * u.deg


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
    """Keep objects whose position or uncertainty ellipse overlaps the image.
    Adds the columns 'x_pix' and 'y_pix' (pixel position of each object at the start of the exposure)
    and 'x_pix_end', 'y_pix_end'. Without the columns RA_end, DEC_end the two positions are the same.
    """
    nx, ny, scale = info.nx, info.ny, info.pixel_scale
    def to_pixel(ra_name, dec_name):
        coords = SkyCoord(u.Quantity(table[ra_name]).to(u.deg),
                          u.Quantity(table[dec_name]).to(u.deg), frame = "icrs")
        return info.wcs.world_to_pixel(coords)
    
    x, y = to_pixel("RA", "DEC")
    if "RA_end" in table.colnames:
        x_end, y_end = to_pixel("RA_end", "DEC_end")
    else:
        x_end, y_end = x, y

    a = u.Quantity(table["SMAA_3sigma"]).to_value(u.arcsec) / scale
    b = u.Quantity(table["SMIA_3sigma"]).to_value(u.arcsec) / scale
    ang = u.Quantity(table["ellipse_angle"]).to_value(u.deg)
    p = u.Quantity(table["posunc"]).to_value(u.arcsec) / scale

    def overlaps(i, xi, yi):
        if np.all(np.isfinite([a[i], b[i], ang[i]])):
            return ellipse_overlaps_image(xi, yi, a[i], b[i], ang[i], nx, ny)
        # Without a Horizons ellipse, use the provider's positional uncertainty.
        r = max(p[i] if np.isfinite(p[i]) else 0.0, 1e-6)
        return ellipse_overlaps_image(xi, yi, r, r, 0.0, nx, ny)

    keep = np.array([overlaps(i,x[i],y[i]) or overlaps(i, x_end[i], y_end[i])
                    for i in range(len(table))], dtype=bool)
    
    table["x_pix"] = x
    table["y_pix"] = y
    table["x_pix_end"] = x_end
    table["y_pix_end"] = y_end
    return table[keep]

def compute_trail_length(info: ImageInfo, table):
    """Compute the length (in pixels and arcseconds) of the trail produced by an object during the exposure. 
    It can be computed in two ways: 
    1) by using the starting and ending pixels, computing their distance and converting it to arcseconds using pixel_scale
    2) by multiplying sky_speed * exp_time and converting it to arcseconds and then to pixels. 
    We prefer the second way. 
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
