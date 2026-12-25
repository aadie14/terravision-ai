"""PDF report for one completed analysis, built from its stored artefacts (matplotlib, no extra dependency).

Every number comes from the stored analysis, or from the measured test metrics of the model that ran it.
"""
# ruff: noqa: RUF001 - typographic dashes and multiplication signs are intentional in report text

from __future__ import annotations

import io
import json
import textwrap
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from backend.app.services import artifacts

W, H = 8.27, 11.69  # A4, inches
LEFT, RIGHT, TOP, BOTTOM = 0.75, 7.52, 10.85, 0.9  # text frame, inches
NAVY, TEAL, GREY = "#0f3d5c", "#0f766e", "#5b6770"
LINE = 0.165
DOMAINS = {"vhr": "0.5 m aerial RGB (LEVIR-CD)", "sentinel2": "10 m Sentinel-2 true colour (OSCD)"}
TRAINING = {
    "OSCD": "OSCD Sentinel-2 urban change; its 11 training cities include one Indian city (Mumbai)",
    "LEVIR-CD": "LEVIR-CD aerial imagery from Texas, USA; no Indian samples",
}
CITATIONS = [
    "H. Chen and Z. Shi, 'A spatial-temporal attention-based method and a new dataset for remote sensing image "
    "change detection', Remote Sensing 12(10):1662, 2020 (LEVIR-CD).",
    "R. Caye Daudt, B. Le Saux, A. Boulch and Y. Gousseau, 'Urban change detection for multispectral Earth "
    "observation using convolutional neural networks', IGARSS 2018 (OSCD).",
    "R. Caye Daudt, B. Le Saux and A. Boulch, 'Fully convolutional siamese networks for change detection', ICIP 2018.",
    "Z. Liu et al., 'Swin Transformer V2: scaling up capacity and resolution', CVPR 2022.",
]


def area_text(m2: float) -> str:
    return f"{m2 / 1e4:,.2f} ha = {m2 / 1e6:,.4f} km²"


class _Doc:
    """A4 pages with a flowing cursor; headers and page numbers are added when saved."""

    def __init__(self) -> None:
        self.pages: list[Figure] = []
        self.y = 0.0

    def new_page(self) -> None:
        self.pages.append(Figure(figsize=(W, H)))
        self.y = TOP

    @property
    def fig(self) -> Figure:
        return self.pages[-1]

    def need(self, height: float) -> None:
        if not self.pages or self.y - height < BOTTOM:
            self.new_page()

    def text(self, x: float, y: float, value: str, **kw) -> None:
        self.fig.text(x / W, y / H, value, va="top", parse_math=False, **{"fontsize": 9, **kw})

    def heading(self, value: str, keep: float = 0.9) -> None:
        self.need(keep)
        self.y -= 0.1
        self.text(LEFT, self.y, value, fontsize=12.5, weight="bold", color=NAVY)
        self.y -= 0.3

    def paragraph(self, value: str, *, bullet: bool = False, color: str = "#222222", size: float = 9) -> None:
        lines = textwrap.wrap(value, 100 if size >= 9 else 116) or [""]
        self.need(len(lines) * LINE)
        for i, line in enumerate(lines):
            prefix = ("•  " if i == 0 else "    ") if bullet else ""
            self.text(LEFT, self.y, prefix + line, color=color, fontsize=size)
            self.y -= LINE
        self.y -= 0.05

    def table(self, rows: list[list[str]], widths: list[float], *, header: bool = False) -> None:
        total = sum(widths)
        for r, row in enumerate(rows):
            cells = [textwrap.wrap(str(c), max(6, int(w * 14.5))) or ["-"] for c, w in zip(row, widths, strict=True)]
            height = max(len(c) for c in cells) * LINE + 0.08
            if self.y - height < BOTTOM:
                self.new_page()
                if header and r:
                    self._row([textwrap.wrap(c, int(w * 14.5)) for c, w in zip(rows[0], widths, strict=True)],
                              widths, total, LINE + 0.08, True)
            self._row(cells, widths, total, height, header and r == 0)
        self.y -= 0.14

    def _row(self, cells, widths, total, height, is_header) -> None:
        self.fig.add_artist(Rectangle((LEFT / W, (self.y - height) / H), total / W, height / H,
                                      transform=self.fig.transFigure, fill=is_header, facecolor="#dbeafe",
                                      edgecolor="#c4ccd4", linewidth=0.6))
        x = LEFT
        for lines, width in zip(cells, widths, strict=True):
            for i, line in enumerate(lines):
                self.text(x + 0.07, self.y - 0.05 - i * LINE, line, weight="bold" if is_header else "normal",
                          fontsize=8.5)
            x += width
        self.y -= height

    def images(self, items: list[tuple[np.ndarray, str]]) -> None:
        """Two equal images side by side, keeping their aspect ratio."""
        width = (RIGHT - LEFT - 0.25) / 2
        aspect = items[0][0].shape[0] / items[0][0].shape[1]
        height = min(width * aspect, 3.6)
        self.need(height + 0.45)
        for k, (array, title) in enumerate(items):
            x = LEFT + k * (width + 0.25)
            ax = self.fig.add_axes([x / W, (self.y - 0.2 - height) / H, width / W, height / H])
            ax.imshow(array, interpolation="nearest")
            ax.axis("off")
            self.text(x, self.y, title, fontsize=9, weight="bold", color=TEAL)
        self.y -= height + 0.45

    def save(self, analysis_id: str) -> bytes:
        buffer = io.BytesIO()
        with PdfPages(buffer, metadata={"Title": "TerraVision AI change detection report"}) as pdf:
            for number, fig in enumerate(self.pages, 1):
                if number > 1:
                    fig.text(LEFT / W, 11.25 / H, "TerraVision AI  |  Change detection report", fontsize=8, color=GREY)
                    fig.text(RIGHT / W, 11.25 / H, f"Analysis {analysis_id[:8]}", fontsize=8, color=GREY, ha="right")
                fig.text(0.5, 0.45 / H, f"Page {number} of {len(self.pages)}", fontsize=8, color=GREY, ha="center")
                pdf.savefig(fig)
        return buffer.getvalue()


def _load(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((1200, 1200), Image.NEAREST)
        return np.asarray(img)


def _gray(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("L"))


def _shares(items: list[dict]) -> str:
    return ", ".join(f"{i['name']} ({i['percent']:.1f}%)" for i in items) or "not available in the boundary data"


def build_report(row, folder: Path, reports_dir: Path | None = None, location: dict | None = None) -> bytes:
    results, inputs = row.results, row.inputs or {}
    stats, model = results["statistics"], results["model"]
    geo, metrics = results.get("geospatial"), results.get("metrics")
    ckpt, declared = model["checkpoint"], inputs.get("location") or {}
    location = location or results.get("location")
    size = inputs.get("pixel_size_m")
    if geo:
        changed_m2 = geo["changed_area_m2"]
        valid_m2 = geo.get("valid_area_m2", geo["footprint_area_m2"])
    else:
        changed_m2 = stats["changed_pixels"] * size**2 if size else None
        valid_m2 = stats["total_pixels"] * size**2 if size else None

    doc = _Doc()
    # ---------------------------------------------------------------- cover
    doc.new_page()
    doc.fig.add_artist(Rectangle((0, 8.4 / H), 1, (H - 8.4) / H, transform=doc.fig.transFigure, color=NAVY, zorder=0))
    doc.text(LEFT, 10.6, "TerraVision AI", fontsize=30, weight="bold", color="white")
    doc.text(LEFT, 9.95, "Satellite change detection report", fontsize=15, color="#cbe3f0")
    doc.text(LEFT, 9.35, row.name[:80], fontsize=10, color="#cbe3f0")
    doc.y = 8.0
    where = (f"{location['primary_district']}, {location['primary_state']}" if location and location["primary_district"]
             else "Not identified from the imagery")
    doc.table([["Analysis ID", row.id], ["Report generated", datetime.now(UTC).strftime("%d %B %Y, %H:%M UTC")],
               ["Analysis run", row.created_at.strftime("%d %B %Y, %H:%M UTC")], ["Primary location", where],
               ["Before / after dates", f"{inputs.get('t1_date') or 'not supplied'}  /  "
                                        f"{inputs.get('t2_date') or 'not supplied'}"]], [1.9, 4.87])
    area_share = geo.get("changed_area_percent", stats["changed_percent"]) if geo else stats["changed_percent"]
    doc.heading("Result at a glance")
    doc.table([["Changed area", "Share of analysed area", "Detected regions", "Mean predicted probability"],
               [area_text(changed_m2) if changed_m2 is not None else "not computable",
                f"{area_share:.2f} %",
                f"{stats['region_count']:,}",
                f"{stats['mean_probability_in_change']:.1%}" if stats["mean_probability_in_change"] is not None
                else "no change predicted"]], [2.35, 1.5, 1.22, 1.7], header=True)
    share = stats["changed_percent"]
    doc.paragraph(f"In plain words: the model compared the two images pixel by pixel and marked {share:.1f}% of the "
                  "analysed pixels as changed. This is a prediction by software, not a ground survey, and it should "
                  "be checked before any decision relies on it.")

    # ---------------------------------------------------------------- location
    doc.new_page()
    doc.heading("Geographic location")
    if location:
        b, c = location["bbox"], location["centre"]
        doc.table([["State / UT", _shares(location["states"])], ["District", _shares(location["districts"])],
                   ["Sub-district", _shares(location["subdistricts"])],
                   ["Centre", f"{c['lat']:.6f}° N, {c['lon']:.6f}° E"],
                   ["Latitude range", f"{b['south']:.6f}° to {b['north']:.6f}°"],
                   ["Longitude range", f"{b['west']:.6f}° to {b['east']:.6f}°"],
                   ["Inside India", f"{location['inside_india_percent']:.1f}% of the footprint"]], [1.6, 5.17])
        doc.paragraph("Identified from the image georeferencing by intersecting the image footprint (WGS84) with "
                      "administrative boundaries. Percentages are shares of the footprint.", color=GREY, size=8)
    else:
        doc.paragraph("Not available: the images carry no georeferencing, so no location is derived from them.")
        if declared.get("state") or declared.get("place"):
            doc.paragraph("Declared by the user and not verified: " + ", ".join(
                v for v in (declared.get("place"), declared.get("district"), declared.get("state")) if v))

    doc.heading("Satellite imagery")
    rows = [["Before image", inputs.get("t1_filename") or inputs.get("sample_id") or "stored input"],
            ["After image", inputs.get("t2_filename") or inputs.get("sample_id") or "stored input"],
            ["Acquisition dates", f"{inputs.get('t1_date') or 'not supplied'} to "
                                  f"{inputs.get('t2_date') or 'not supplied'}"
                                  + (f" ({inputs['date_source']})" if inputs.get("date_source") else "")],
            ["Image size", f"{results['image']['width']} × {results['image']['height']} px, 3 bands (RGB)"]]
    if geo:
        rows.append(["CRS and pixel size", f"{geo['crs']}; {geo['resolution'][0]:.6g} × {geo['resolution'][1]:.6g} "
                                           f"{geo['crs_units']}"])
    scenes = [inputs.get("t1_scene"), inputs.get("t2_scene")]
    if all(scenes):
        rows += [["Product", "Copernicus Sentinel-2 Level-2A true colour (10 m)"],
                 ["Retrieved through", scenes[0].get("provider_name") or str(inputs.get("provider"))]]
        for label, m in zip(("Before scene", "After scene"), scenes, strict=True):
            cloud = m.get("cloud_cover")
            rows.append([label, f"{m.get('scene_id')}, acquired {str(m.get('acquired'))[:10]}, scene cloud cover "
                                + (f"{cloud:.1f}%" if cloud is not None else "not reported")])
    checks = inputs.get("pair_checks") or {}
    if "valid_percent" in checks:
        rows.append(["Pixels with data", f"{checks['valid_percent']:.2f}%"])
    if checks.get("estimated_shift_px"):
        dx, dy = checks["estimated_shift_px"]
        rows.append(["Estimated offset", f"{dx} px horizontal, {dy} px vertical (phase correlation)"])
    doc.table(rows, [1.6, 5.17])

    doc.heading("Areas and change statistics", keep=2.6)
    rows = [["Measure", "Value"]]
    if geo:
        rows += [["Total image footprint", area_text(geo["footprint_area_m2"])],
                 ["Valid analysed area", area_text(valid_m2)],
                 ["Predicted changed area", f"{changed_m2:,.0f} m² = {area_text(changed_m2)}"],
                 ["Changed share of analysed area", f"{geo.get('changed_area_percent', share):.2f} %"],
                 ["Area method", geo.get("area_method", "geodesic")]]
    elif size:
        rows += [["Valid analysed area (estimate)", area_text(valid_m2)],
                 ["Predicted changed area (estimate)", f"{changed_m2:,.0f} m² = {area_text(changed_m2)}"],
                 ["Basis", f"pixel count × ({size:g} m)², using the pixel size entered by the user"]]
    else:
        rows.append(["Areas", "not computed: no georeferencing and no pixel size entered"])
    rows += [["Changed pixels", f"{stats['changed_pixels']:,} of {stats['total_pixels']:,} ({share:.2f} %)"],
             ["Detected regions", f"{stats['region_count']:,}"],
             ["Decision threshold", f"{results['threshold']:.2f}"],
             ["Small-region filter", f"regions under {results['min_region_pixels']} px removed"
              if results.get("min_region_pixels") else "off"],
             ["Ground-truth changed area", f"{metrics['ground_truth_changed_fraction']:.2%} of analysed pixels "
                                           "(from the supplied mask)" if metrics else "none supplied"]]
    doc.table(rows, [2.3, 4.47], header=True)

    regions_file = folder / "regions.geojson"
    if geo and regions_file.is_file():
        found = sorted(json.loads(regions_file.read_text())["features"], key=lambda f: -f["properties"]["area_m2"])
        if found:
            doc.heading("Largest changed regions")
            table = [["Region", "Area (ha)", "Latitude", "Longitude"]]
            for f in found[:10]:
                p = f["properties"]
                table.append([str(p["region_id"]), f"{p['area_m2'] / 1e4:,.3f}",
                              f"{p['lat']:.6f}" if "lat" in p else "-", f"{p['lon']:.6f}" if "lon" in p else "-"])
            doc.table(table, [1.0, 1.6, 2.0, 2.17], header=True)
            doc.paragraph(f"{len(found):,} regions in total; every one is listed in the GeoJSON download.",
                          color=GREY, size=8)

    # ---------------------------------------------------------------- imagery
    prob_u8 = _gray(folder / "probability.png")
    doc.new_page()
    doc.heading("Images and predicted change")
    doc.images([(_load(folder / "t1.png"), "Before image"), (_load(folder / "t2.png"), "After image")])
    doc.images([(_load(folder / "overlay.png"), "Change overlay (red)"),
                (_load(folder / "mask.png"), "Binary change mask")])
    doc.images([(artifacts.render_confidence(prob_u8), "Change probability map"),
                (artifacts.render_uncertainty(prob_u8), "Uncertainty map")])
    doc.paragraph("Probability and uncertainty maps: dark is low, bright is high. Uncertainty (entropy) peaks where "
                  "the probability is near 0.5. All panels cover exactly the same area.", color=GREY, size=8)

    # ---------------------------------------------------------------- model
    doc.heading("Model", keep=2.4)
    doc.table([["Model", model["display_name"]], ["Parameters", f"{model['parameters']:,}"],
               ["Checkpoint", ckpt.get("version", "n/a")], ["Checkpoint file", ckpt.get("file", "n/a")],
               ["Training data", TRAINING.get(ckpt.get("trained_on"), ckpt.get("trained_on") or "n/a")],
               ["Inference time", f"{results['inference']['seconds']:.2f} s on "
                                  f"{results['inference']['device'].upper()}, {results['inference']['tiles']} tiles"]],
              [1.6, 5.17])

    doc.heading("Accuracy", keep=2.0)
    names = ("precision", "recall", "f1", "iou")
    if metrics:
        doc.table([["Against your mask", "Precision", "Recall", "F1", "IoU"],
                   ["This image pair", *(f"{metrics[k]:.2%}" for k in names)]], [2.37, 1.1, 1.1, 1.1, 1.1],
                  header=True)
    else:
        doc.paragraph("No ground-truth mask was supplied, so precision, recall, F1 and IoU are unavailable for this "
                      "analysis.")
    bench = (reports_dir / f"{model['key']}_metrics.json") if reports_dir else None
    if bench and bench.is_file():
        m = json.loads(bench.read_text(encoding="utf-8-sig"))
        doc.table([["Model test set", "Precision", "Recall", "F1", "IoU"],
                   [str(m.get("dataset", "held-out test")), *(f"{m[k]:.2%}" for k in names)]],
                  [2.37, 1.1, 1.1, 1.1, 1.1], header=True)
        doc.paragraph("The second table is the model's measured performance on its own benchmark. It is not the "
                      "accuracy for this location.", color=GREY, size=8)

    doc.heading("Input quality warnings")
    for note in inputs.get("warnings") or ["None raised by the input checks."]:
        doc.paragraph(note, bullet=True)

    doc.heading("Methodology", keep=1.6)
    inference = results["inference"]
    for step in (
        "The two images are validated; georeferenced pairs on different grids are resampled onto the before image.",
        f"Both are cut into {inference['tile_size']} px tiles overlapping by {inference['tile_overlap']} px and "
        "normalised with the statistics used in training. Tile probabilities are blended with a tapered window.",
        f"Pixels with probability above {results['threshold']:.2f} are marked as changed; no-data pixels and regions "
        "below the size filter are removed.",
        "Areas are geodesic areas of the changed polygons on the WGS84 ellipsoid, when the images are georeferenced.",
    ):
        doc.paragraph(step, bullet=True)

    doc.heading("Limitations", keep=1.6)
    trained = DOMAINS.get(inputs.get("model_domain", ""), "the imagery it was trained on")
    for item in (
        f"The model expects {trained}. Other sensors, resolutions or seasons may give wrong results.",
        "It has not been validated against Indian ground truth.",
        "Change is binary: the report says that something changed, not what it became.",
        "Seasonal vegetation, water level, shadow, cloud and mis-registration can be reported as change. Clouds and "
        "shadows are not masked.",
        "Probabilities are not calibrated, and the uncertainty map is not a statistical error bound.",
        "Boundaries are simplified to about 100 m and are not for legal or survey use; some sub-districts are "
        "missing or unnamed in the source.",
    ):
        doc.paragraph(item, bullet=True)

    doc.heading("Data attribution and citations", keep=1.6)
    if inputs.get("attribution"):
        doc.paragraph(f"Imagery: {inputs['attribution']}", bullet=True, size=8)
    if location:
        doc.paragraph(location["boundary_data"] + ".", bullet=True, size=8)
    for citation in CITATIONS:
        doc.paragraph(citation, bullet=True, size=8)
    return doc.save(row.id)
