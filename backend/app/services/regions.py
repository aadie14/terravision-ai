"""Indian administrative regions: boundaries, lookup and scope validation.

Boundaries: Survey of India layers (see ``source`` in the data files), built by scripts/build_boundaries.py and
simplified to about 100 m. 36 States / Union Territories, 742 districts, 4723 sub-districts (the sub-district
layer is incomplete in places). For identification and display only, not for legal or survey use.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

from pyproj import Geod
from shapely.geometry import Polygon, box, shape
from shapely.strtree import STRtree

from backend.app.errors import AppError

DATA = Path(__file__).resolve().parents[1] / "data"
ATTRIBUTION = "Boundaries: Survey of India, via the ramSeraph/indian_admin_boundaries mirror, simplified"
DISPUTED = "Disputed area"
_GEOD = Geod(ellps="WGS84")
TOLERANCE_DEG = 0.01  # about 1 km, to absorb boundary simplification at coasts
PRIORITY = (
    "Karnataka", "Maharashtra", "Gujarat", "Rajasthan", "Kerala", "Tamil Nadu", "Telangana", "Andhra Pradesh",
    "Odisha", "Assam", "West Bengal", "Uttarakhand", "Himachal Pradesh", "Madhya Pradesh", "Uttar Pradesh", "Delhi",
)


@lru_cache
def _layer(level: str) -> tuple:
    """(features, geometries, spatial index) of one boundary level."""
    with gzip.open(DATA / f"india_{level}.geojson.gz", "rt", encoding="utf-8") as fh:
        features = json.load(fh)["features"]
    geoms = [shape(f["geometry"]) for f in features]
    return features, geoms, STRtree(geoms)


@lru_cache
def state_features() -> tuple:
    """The 36 States / Union Territories as (feature, slightly buffered geometry)."""
    features, geoms, _ = _layer("states")
    return tuple((f, g.buffer(TOLERANCE_DEG)) for f, g in zip(features, geoms, strict=True)
                 if f["properties"]["name"] != DISPUTED)


@lru_cache
def district_features() -> tuple:
    return tuple(f for f in _layer("districts")[0] if f["properties"]["state"] != DISPUTED)


def state_names() -> list[str]:
    return sorted(f["properties"]["name"] for f, _ in state_features())


def district_names(state: str | None) -> list[str]:
    return sorted({f["properties"]["name"] for f in district_features() if f["properties"]["state"] == state})


def _area(geometry) -> float:
    """Geodesic area in m² of a (multi)polygon in longitude/latitude."""
    parts = getattr(geometry, "geoms", [geometry])
    return sum(abs(_GEOD.geometry_area_perimeter(p)[0]) for p in parts if p.geom_type == "Polygon")


def _shares(level: str, footprint: Polygon, total: float) -> list[dict]:
    features, geoms, tree = _layer(level)
    found = []
    for i in tree.query(footprint, predicate="intersects"):
        percent = 100.0 * _area(geoms[i].intersection(footprint)) / total
        if percent >= 0.01:
            p = features[i]["properties"]
            item = {"name": p.get("name") or "Unnamed in source", "percent": round(min(percent, 100.0), 2)}
            item.update({k: p[k] for k in ("state", "district") if k in p and level != "states"})
            found.append(item)
    return sorted(found, key=lambda x: -x["percent"])


def footprint_location(ring: list[tuple[float, float]]) -> dict:
    """Administrative units covered by a georeferenced footprint given as (lon, lat) vertices."""
    footprint = Polygon(ring)
    total = _area(footprint)
    states = _shares("states", footprint, total)
    districts = _shares("districts", footprint, total)
    subdistricts = _shares("subdistricts", footprint, total)
    centre = footprint.centroid
    west, south, east, north = footprint.bounds
    return {
        "source": "image georeferencing",
        "boundary_data": ATTRIBUTION,
        "centre": {"lon": round(centre.x, 6), "lat": round(centre.y, 6)},
        "bbox": {"west": round(west, 6), "south": round(south, 6), "east": round(east, 6), "north": round(north, 6)},
        "footprint_area_m2": total,
        "inside_india_percent": round(min(100.0, sum(s["percent"] for s in states)), 2),
        "states": states, "districts": districts, "subdistricts": subdistricts,
        "primary_state": states[0]["name"] if states else None,
        "primary_district": districts[0]["name"] if districts else None,
        "primary_subdistrict": subdistricts[0]["name"] if subdistricts else None,
    }


def locate(bbox: tuple[float, float, float, float]) -> dict:
    """Which states a (west, south, east, north) WGS84 box touches, and whether it lies inside India."""
    area = box(*bbox)
    features, geoms, tree = _layer("states")
    shares, inside = [], []
    for i in tree.query(area.buffer(TOLERANCE_DEG), predicate="intersects"):
        geom = geoms[i].buffer(TOLERANCE_DEG) if not geoms[i].contains(area) else geoms[i]
        inter = geom.intersection(area)
        if inter.area > 0:
            inside.append(inter)
            if features[i]["properties"]["name"] != DISPUTED:
                shares.append((inter.area / area.area, features[i]["properties"]["name"]))
    shares.sort(reverse=True)
    covered = 0.0
    if inside:
        union = inside[0]
        for part in inside[1:]:
            union = union.union(part)
        covered = union.area / area.area
    return {"inside_india": covered >= 0.5, "india_share": round(min(covered, 1.0), 4),
            "state": shares[0][1] if shares else None, "states": [n for _, n in shares]}

def require_india(bbox: tuple[float, float, float, float], selected_state: str | None = None) -> dict:
    """Reject an area outside India, or outside the state the user selected."""
    found = locate(bbox)
    if not found["inside_india"]:
        raise AppError("OUTSIDE_INDIA", "TerraVision AI is scoped to India; this area lies outside it",
                       status=422, details={"india_share": found["india_share"]})
    if selected_state:
        if selected_state not in state_names():
            raise AppError("UNKNOWN_REGION", f"'{selected_state}' is not an Indian state or Union Territory",
                           status=422)
        if selected_state not in found["states"]:
            raise AppError("REGION_MISMATCH", f"This area is in {found['state']}, not {selected_state}",
                           status=422, details={"found": found["states"]})
    return found
