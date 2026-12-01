"""Asteroid discovery using the IMCCE SkyBoT cone-search service."""

import numpy as np
import astropy.units as u
from astropy.time import Time
from astroquery.imcce import Skybot

from io import BytesIO

from astropy.coordinates import SkyCoord
from astropy.table import QTable

from .schema import make_provider_table
from .errors import ProviderResponseError

from xml.etree import ElementTree as ET

def _read_skybot_response(response):
    xml = response.content
    status = getattr(response, "status_code", None)
    content_type = getattr(response, "headers", {}).get("Content-Type", "unknown")
    excerpt = xml[:500].decode("utf-8", errors="replace").replace("\n", " ")

    def response_details():
        return (
            f"HTTP status={status!r}, content-type={content_type!r}, "
            f"body excerpt={excerpt!r}"
        )

    if status is not None and status >= 400:
        raise RuntimeError(f"SkyBoT HTTP error: {response_details()}")

    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise RuntimeError(
            f"SkyBoT returned malformed or non-XML content: {response_details()}"
        ) from exc

    def local_name(element):
        return element.tag.rsplit("}", 1)[-1].upper()

    elements = list(root.iter())
    query_status = next(
        (
            element
            for element in elements
            if local_name(element) == "INFO"
            and element.attrib.get("name", "").upper() == "QUERY_STATUS"
        ),
        None,
    )

    if query_status is not None and query_status.attrib.get("value", "").upper() == "ERROR":
        message = " ".join("".join(query_status.itertext()).split())
        raise ProviderResponseError(
            f"SkyBoT reported QUERY_STATUS=ERROR: {message!r}; "
            f"{response_details()}"
        )

    if not any(local_name(element) == "TABLE" for element in elements):
        raise RuntimeError(
            f"SkyBoT response contains no VOTable TABLE element: {response_details()}"
        )

    if b"<vot:VOTABLE" in xml:
        xml = (
            xml.replace(b"<vot:", b"<")
            .replace(b"</vot:", b"</")
            .replace(b"xmlns:vot=", b"xmlns=")
        )

    results = QTable.read(BytesIO(xml), format="votable")

    field_names = {
        "num": "Number",
        "name": "Name",
        "ra": "RA",
        "de": "DEC",
        "class": "Type",
        "magV": "V",
        "errpos": "posunc",
        "dracosdec": "RA_rate",
        "ddec": "DEC_rate",
    }
    for source, target in field_names.items():
        if source in results.colnames:
            results.rename_column(source, target)

    coords = SkyCoord(
        ra=results["RA"],
        dec=results["DEC"],
        unit=(u.hourangle, u.deg),
        frame="icrs",
    )
    results.replace_column("RA", coords.ra)
    results.replace_column("DEC", coords.dec)
    return results

def _split_type(values):
    standalone_classes = {
        "Trojan": ("Trojan", ""),
        "Mars-Crosser": ("MC", ""),
        "Hungaria": ("MB", "Hungaria"),
        "Comet": ("Comet", ""),
    }
    classes = []
    subclasses = []
    unknown_types = set()

    for value in values:
        if value is None or np.ma.is_masked(value) or str(value).strip() == "":
            classes.append("")
            subclasses.append("")
            continue
        object_type = str(value).strip()
        if ">" in object_type:
            main_class, subclass = object_type.split(">", 1)
        elif object_type in standalone_classes:
            main_class, subclass = standalone_classes[object_type]
        else:
            main_class, subclass = object_type, ""
            unknown_types.add(object_type)
        classes.append(main_class)
        subclasses.append(subclass)

    if unknown_types:
        print("\nUnmapped standalone dynamical classes:")
        for value in sorted(unknown_types):
            print(f" - {value}")
        print()
    return classes, subclasses


def _rate_column(table):
    for name in ("RAcosD_rate", "RA_rate"):
        if name in table.colnames:
            return name
    raise KeyError("SkyBoT result has no RA motion-rate column")


def query_skybot(field, radius, epoch, observatory_code):
    """Query asteroids and comets and normalize them to the shared schema."""
    epoch = Time(epoch).utc
    response = Skybot.cone_search_async(
    field,
    u.Quantity(radius).to(u.arcsec),
    epoch,
    location=observatory_code,
    find_planets=False,
    find_asteroids=True,
    find_comets=True,
    position_error=0 * u.arcsec,
    )
    results = _read_skybot_response(response)
    classes, subclasses = _split_type(
        results["Type"] if "Type" in results.colnames else [""] * len(results)
    )
    numbers = [
        "" if np.ma.is_masked(value) or str(value).strip() in {"", "-1", "-"}
        else str(value).strip()
        for value in results["Number"]
    ]

    table = make_provider_table(
        names=results["Name"],
        numbers=numbers,
        ra=results["RA"],
        dec=results["DEC"],
        ra_cosdec_rate=results[_rate_column(results)],
        dec_rate=results["DEC_rate"],
        magnitudes=results["V"],
        position_uncertainties=results["posunc"],
        classes=classes,
        subclasses=subclasses,
        provider="SkyBoT",
        epoch=epoch,
    )
    print(f"SkyBoT found {len(table)} small bodies.", flush=True)
    return table
