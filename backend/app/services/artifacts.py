"""Rendering and post-processing of analysis artefacts from a stored probability map."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.app.services import geo as geo_service
from backend.app.services.imaging import GeoInfo
from ml.metrics import metrics_from_masks

CHANGE_COLOR = (255, 59, 92)  # overlay colour for predicted change
ERROR_COLORS = {"tp": (46, 204, 113), "fp": (255, 59, 92), "fn": (52, 152, 219)}

# Artefact name -> (file name, media type, requires geo, requires ground truth)
ARTIFACTS: dict[str, tuple[str, str, bool, bool]] = {
    "t1": ("t1.png", "image/png", False, False),
    "t2": ("t2.png", "image/png", False, False),
    "probability": ("probability.png", "image/png", False, False),
    "confidence": ("confidence.png", "image/png", False, False),
    "uncertainty": ("uncertainty.png", "image/png", False, False),
    "outline": ("outline.png", "image/png", False, False),
    "mask": ("mask.png", "image/png", False, False),
    "overlay": ("overlay.png", "image/png", False, False),
    "ground_truth": ("ground_truth.png", "image/png", False, True),
    "error_map": ("error_map.png", "image/png", False, True),
    "results": ("results.json", "application/json", False, False),
    "mask_geotiff": ("mask.tif", "image/tiff", True, False),
    "regions_geojson": ("regions.geojson", "application/geo+json", True, False),
    "map_overlay": ("map_overlay.png", "image/png", True, False),
    "map_t2": ("map_t2.png", "image/png", True, False),
}


def save_png(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array).save(path, optimize=False)


def probability_to_uint8(prob: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)


def threshold_mask(prob_u8: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean mask from the stored 8-bit probability map (same rule used everywhere)."""
    return prob_u8 > round(threshold * 255)


def render_overlay(base: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    out = base.astype(np.float32)
    color = np.array(CHANGE_COLOR, dtype=np.float32)
    out[mask] = out[mask] * (1 - alpha) + color * alpha
    out = out.astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, CHANGE_COLOR, 1)
    return out


def render_confidence(prob_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.applyColorMap(prob_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def render_uncertainty(prob_u8: np.ndarray) -> np.ndarray:
    """Binary entropy of the change probability: 0 when certain, 1 when the probability is 0.5."""
    p = np.clip(prob_u8.astype(np.float32) / 255.0, 1e-6, 1 - 1e-6)
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return render_confidence(probability_to_uint8(entropy))


def render_error_map(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    out = np.full((*pred.shape, 3), 18, dtype=np.uint8)
    out[pred & truth] = ERROR_COLORS["tp"]
    out[pred & ~truth] = ERROR_COLORS["fp"]
    out[~pred & truth] = ERROR_COLORS["fn"]
    return out


def remove_small_regions(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """Drop 8-connected changed regions smaller than ``min_pixels`` (0 or 1 keeps everything)."""
    if min_pixels <= 1 or not mask.any():
        return mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_pixels
    keep[0] = False
    return keep[labels]


def render_outline(mask: np.ndarray) -> np.ndarray:
    """Transparent RGBA layer with the boundary of every changed region."""
    out = np.zeros((*mask.shape, 4), dtype=np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 235, 59, 255), 1)
    return out


def prediction_statistics(prob_u8: np.ndarray, mask: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """Descriptive statistics that need no ground truth."""
    full = mask
    prob = prob_u8.astype(np.float32) / 255.0
    changed = int(np.count_nonzero(mask))
    if valid is not None:
        prob, mask = prob[valid], mask[valid]
    total = int(mask.size)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(full.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n_labels > 1 else np.array([], dtype=np.int64)
    hist, _ = np.histogram(prob, bins=10, range=(0.0, 1.0))
    return {
        "total_pixels": total,
        "changed_pixels": changed,
        "changed_fraction": changed / total if total else 0.0,
        "changed_percent": 100.0 * changed / total if total else 0.0,
        "region_count": len(areas),
        "largest_region_pixels": int(areas.max()) if len(areas) else 0,
        "mean_probability": float(prob.mean()),
        "max_probability": float(prob.max()),
        "mean_probability_in_change": float(prob[mask].mean()) if changed else None,
        "uncertain_fraction": float(np.count_nonzero((prob > 0.3) & (prob < 0.7)) / total) if total else 0.0,
        "probability_histogram": {"bin_edges": [round(i / 10, 1) for i in range(11)],
                                  "counts": [int(c) for c in hist]},
    }


def build_outputs(folder: Path, *, t2: np.ndarray, prob_u8: np.ndarray, threshold: float,
                  truth: np.ndarray | None, geo: GeoInfo | None, tags: dict | None = None,
                  valid: np.ndarray | None = None, min_region_pixels: int = 0) -> dict:
    """(Re)generate every threshold-dependent artefact and return the threshold-dependent results."""
    mask = threshold_mask(prob_u8, threshold)
    if valid is not None:
        mask = mask & valid
    mask = remove_small_regions(mask, min_region_pixels)
    save_png(folder / "outline.png", render_outline(mask))
    save_png(folder / "mask.png", mask.astype(np.uint8) * 255)
    save_png(folder / "overlay.png", render_overlay(t2, mask))
    out: dict = {"threshold": threshold, "min_region_pixels": min_region_pixels,
                 "statistics": prediction_statistics(prob_u8, mask, valid), "metrics": None,
                 "geospatial": None}
    if truth is not None:
        scored = (mask, truth) if valid is None else (mask[valid], truth[valid])
        out["metrics"] = metrics_from_masks(*scored).to_dict()
        out["metrics"]["ground_truth_changed_fraction"] = float(scored[1].mean())
        save_png(folder / "error_map.png", render_error_map(mask, truth))
    if geo is not None:
        geo_service.write_geotiff(folder / "mask.tif", mask.astype(np.uint8), geo, nodata=None,
                                  tags={"TERRAVISION_THRESHOLD": threshold, **(tags or {})})
        collection, summary = geo_service.change_regions(mask, geo)
        (folder / "regions.geojson").write_text(json.dumps(collection))
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[mask] = (*CHANGE_COLOR, 255)
        bounds = geo_service.web_mercator_overlay(folder / "map_overlay.png", rgba, geo)
        total_area = geo_service.footprint_area_m2(geo)
        out["geospatial"] = {**geo.describe(), **summary, "footprint_area_m2": total_area,
                             "footprint_area_km2": total_area / 1e6, "map_overlay_bounds": bounds}
        valid_area = total_area if valid is None else geo_service.change_regions(valid, geo)[1]["changed_area_m2"]
        out["geospatial"].update(
            valid_area_m2=valid_area,
            changed_area_km2=summary["changed_area_m2"] / 1e6,
            changed_area_percent=100.0 * summary["changed_area_m2"] / valid_area if valid_area else 0.0)
    return out
