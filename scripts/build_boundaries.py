"""Build the local boundary layers from Survey of India files.

Accepts GeoJSON-lines, GeoJSON or a zip holding one of them, so either the National Water Data Portal downloads
or the GitHub mirror (ramSeraph/indian_admin_boundaries, releases "states", "districts", "subdistricts",
unpacked) can be used. Files must be in WGS84 longitude/latitude.

    python scripts/build_boundaries.py --states S --districts D --subdistricts T --source "text for attribution"
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import zipfile
from pathlib import Path

import shapely
from shapely.geometry import mapping, shape

OUT = Path(__file__).resolve().parents[1] / "backend" / "app" / "data"
UNION_TERRITORIES = {"Andaman & Nicobar", "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu", "Delhi",
                     "Jammu & Kashmir", "Ladakh", "Lakshadweep", "Puducherry"}
STATES = sorted(UNION_TERRITORIES | {
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal"})


def _key(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower().replace("&", "and"))


_ALIASES = {_key(n): n for n in STATES} | {"andamanandnicobarislands": "Andaman & Nicobar", "chhatisgarh": "Chhattisgarh", "orissa": "Odisha", "pondicherry": "Puducherry"}


def state_name(raw: str) -> str:
    """Canonical state / UT name; areas the source marks as disputed keep that label."""
    if "disputed" in raw.lower():
        return "Disputed area"
    return _ALIASES[_key(raw)]


def _value(props: dict, *keys: str) -> str:
    lower = {k.lower(): v for k, v in props.items()}
    for key in keys:
        if str(lower.get(key) or "").strip():
            return " ".join(str(lower[key]).split())
    return ""


def polygonal(geom):
    """Only the area parts: repairing a polygon can leave stray lines that maps cannot draw."""
    parts = [p for p in shapely.get_parts(shapely.get_parts(geom)) if p.geom_type == "Polygon"]
    return shapely.MultiPolygon(parts) if len(parts) != 1 else parts[0]


def features(path: Path):
    data = path.read_bytes()
    if path.suffix == ".zip":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            data = z.read(next(n for n in z.namelist() if n.lower().endswith(("json", "jsonl"))))
    text = data.decode("utf-8")
    if text.lstrip().startswith('{"type":"FeatureCollection"') or '"FeatureCollection"' in text[:200]:
        yield from json.loads(text)["features"]
    else:
        yield from (json.loads(line) for line in text.splitlines() if line.strip())


def build(path: Path, level: str, source: str) -> int:
    out = []
    for feature in features(path):
        props = feature["properties"]
        state = state_name(_value(props, "state_c", "state", "st_nm"))
        item = {"state": state}
        if level == "states":
            item = {"name": state, "type": "Union Territory" if state in UNION_TERRITORIES else "State"}
        else:
            district = _value(props, "district_c", "district", "dtname").title()
            if level == "districts":
                item["name"] = district
            else:
                item.update(district=district, name=_value(props, "tehsil_c", "tehsil", "sdtname", "subdist").title())
        geom = shapely.make_valid(shape(feature["geometry"]))
        geom = shapely.set_precision(geom.simplify(0.0008, preserve_topology=True), 0.00001)
        geom = polygonal(geom)
        if geom.is_empty:
            continue
        item["bbox"] = [round(v, 4) for v in geom.bounds]
        out.append({"type": "Feature", "properties": item, "geometry": mapping(geom)})
    body = json.dumps({"type": "FeatureCollection", "source": source, "features": out}, separators=(",", ":"))
    target = OUT / f"india_{level}.geojson.gz"
    target.write_bytes(gzip.compress(body.encode("utf-8"), 9, mtime=0))
    print(f"{target.name}: {len(out)} features, {target.stat().st_size / 1e6:.1f} MB")
    return len(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for level in ("states", "districts", "subdistricts"):
        parser.add_argument(f"--{level}", type=Path, required=True)
    parser.add_argument("--source", required=True, help="attribution stored with the layers")
    args = parser.parse_args()
    for level in ("states", "districts", "subdistricts"):
        build(getattr(args, level), level, args.source)


if __name__ == "__main__":
    main()
