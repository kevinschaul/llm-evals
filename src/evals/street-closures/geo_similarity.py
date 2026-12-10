"""Measure how closely one GeoJSON of street lines matches another.

Both inputs are buffered by a tolerance. Recall is the share of the reference
lines that lie within the tolerance of the candidate's lines; precision is the
share of the candidate's lines that lie within the tolerance of the reference.
"""

import math

from shapely.geometry import LineString, shape
from shapely.ops import unary_union

LAT0 = 38.89
M_PER_DEG_LAT = 110574.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))


def _to_meters(lon: float, lat: float) -> tuple[float, float]:
    return (lon * M_PER_DEG_LON, lat * M_PER_DEG_LAT)


def _lines(data: dict) -> list[LineString]:
    """Every LineString in a FeatureCollection/Feature/geometry, in meters.
    Polygons contribute their boundaries; points and bad geometry are skipped."""
    if not isinstance(data, dict):
        return []
    if data.get("type") == "FeatureCollection":
        geoms = [f.get("geometry") for f in data.get("features") or [] if isinstance(f, dict)]
    elif data.get("type") == "Feature":
        geoms = [data.get("geometry")]
    else:
        geoms = [data]

    out: list[LineString] = []

    def add(g):
        if g.is_empty:
            return
        if g.geom_type == "LineString":
            out.append(g)
        elif g.geom_type in ("MultiLineString", "GeometryCollection", "MultiPolygon"):
            for part in g.geoms:
                add(part)
        elif g.geom_type == "Polygon":
            add(g.boundary)

    for geom in geoms:
        if not isinstance(geom, dict):
            continue
        try:
            g = shape(geom)
        except Exception:
            continue
        add(g)

    projected = []
    for ls in out:
        try:
            coords = [_to_meters(x, y) for x, y, *_ in ls.coords]
        except (TypeError, ValueError):
            continue
        if len(coords) >= 2:
            projected.append(LineString(coords))
    return projected


def _length(lines) -> float:
    return sum(ln.length for ln in lines)


def _covered(lines: list[LineString], zone) -> float:
    """Length of `lines` that falls inside `zone`."""
    if zone is None or zone.is_empty:
        return 0.0
    return sum(ln.intersection(zone).length for ln in lines)


def compare_geojson(candidate: dict, reference: dict, tolerance_m: float = 25.0) -> dict:
    """Precision, recall and F1 of `candidate` lines against `reference` lines.

    Returns lengths in meters too, so callers can say how much was matched.
    A candidate with no usable lines scores 0 on everything.
    """
    cand = _lines(candidate)
    ref = _lines(reference)
    cand_len, ref_len = _length(cand), _length(ref)

    cand_zone = unary_union(cand).buffer(tolerance_m) if cand else None
    ref_zone = unary_union(ref).buffer(tolerance_m) if ref else None

    recall = _covered(ref, cand_zone) / ref_len if ref_len else 0.0
    precision = _covered(cand, ref_zone) / cand_len if cand_len else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "candidate_length_m": cand_len,
        "reference_length_m": ref_len,
        "tolerance_m": tolerance_m,
    }
