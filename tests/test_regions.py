"""India scope: region catalogue, location validation, Mumbai hold-out and benchmark plumbing."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.errors import AppError
from backend.app.main import create_app
from backend.app.services import regions
from ml.checkpoint import CheckpointError, load_model, save_checkpoint
from ml.data import oscd
from ml.models.registry import build_model
from tests.conftest import geotiff_bytes, scene, wait_for, with_building, write_tiny_checkpoint

BENGALURU = (77.55, 12.95, 77.65, 13.05)
LAS_VEGAS = (-115.2, 36.1, -115.1, 36.2)


def test_catalogue_has_28_states_and_8_union_territories():
    types = [f["properties"]["type"] for f, _ in regions.state_features()]
    assert (types.count("State"), types.count("Union Territory")) == (28, 8)
    assert set(regions.PRIORITY) <= set(regions.state_names())
    assert len(regions.district_features()) == 734  # 742 minus 8 areas the source marks disputed


@pytest.mark.parametrize(("bbox", "state"), [(BENGALURU, "Karnataka"), ((72.82, 19.0, 72.9, 19.1), "Maharashtra"),
                                             ((77.15, 28.55, 77.25, 28.65), "Delhi"),
                                             ((77.55, 34.1, 77.65, 34.2), "Ladakh")])
def test_locate_known_places(bbox, state):
    found = regions.locate(bbox)
    assert found["inside_india"] and found["state"] == state


def test_outside_india_and_wrong_state_are_rejected():
    with pytest.raises(AppError) as outside:
        regions.require_india(LAS_VEGAS)
    assert outside.value.code == "OUTSIDE_INDIA"
    with pytest.raises(AppError) as wrong:
        regions.require_india(BENGALURU, "Gujarat")
    assert wrong.value.code == "REGION_MISMATCH"


def test_india_only_api_hides_foreign_samples_and_rejects_foreign_geotiff(settings, samples_dir):
    india = settings.model_copy(update={"india_only": True})
    with TestClient(create_app(india, log_to_file=False)) as client:
        assert client.get("/api/samples").json()["samples"] == []
        body = client.get("/api/regions").json()
        assert len(body["regions"]) == 36
        assert all(r["status"]["validated_dataset"] == "none" for r in body["regions"])
        assert client.get("/api/regions/Karnataka/districts").json()["features"]
        assert client.get("/api/regions/Texas/districts").status_code == 404
        us = geotiff_bytes(scene(), crs="EPSG:32611", origin=(660000.0, 4000000.0))
        r = client.post("/api/analyses/upload", files={"t1": ("a.tif", us), "t2": ("b.tif", us)})
        assert r.status_code == 422 and r.json()["error"]["code"] == "OUTSIDE_INDIA"


def test_checksum_mismatch_is_rejected(tmp_path: Path):
    path = tmp_path / "fc_siam_diff_levir.pt"
    write_tiny_checkpoint(path)
    (tmp_path / "SHA256SUMS.txt").write_text(f"{'0' * 64}  {path.name}\n")
    with pytest.raises(CheckpointError, match="SHA-256"):
        load_model(path)


def test_sentinel2_swin_checkpoint_loads_without_downloading(tmp_path: Path, monkeypatch):
    """BUG-007: loading must not ask timm for ImageNet weights."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    path = tmp_path / "s2.pt"
    save_checkpoint(path, "swin_siamese_s2", build_model("swin_siamese_s2", pretrained_backbone=False), {}, {})
    _model, info = load_model(path, expected_key="swin_siamese_s2")
    assert info["model_key"] == "swin_siamese_s2"


def make_oscd(root: Path) -> None:
    """A tiny stand-in with OSCD's folder layout (synthetic pixels, real city names)."""
    train = ["abudhabi", "aguasclaras", "beihai", "beirut", "bercy", "bordeaux", "cupertino", "hongkong", "mumbai"]
    for split, cities in (("Train", train), ("Test", ["dubai"])):
        labels = root / f"Onera Satellite Change Detection dataset - {split} Labels"
        for i, city in enumerate(cities):
            (labels / city / "cm").mkdir(parents=True)
            mask = np.zeros((256, 256), np.uint8)
            mask[40:120, 50 + i:150] = 255
            Image.fromarray(mask).save(labels / city / "cm" / "cm.png")
            for date in (1, 2):
                folder = root / oscd.IMAGES / city / f"imgs_{date}_rect"
                folder.mkdir(parents=True)
                for band in ("B02", "B03", "B04"):
                    values = scene(256, 256, seed=i)[:, :, 0].astype(np.uint16) * 8
                    if date == 2:
                        values[mask > 0] = 2400
                    Image.fromarray(values).save(folder / f"{band}.tif")


def test_mumbai_holdout_is_never_in_train_or_val(tmp_path: Path):
    make_oscd(tmp_path / "raw")
    before = oscd.city_lists(tmp_path / "raw")
    assert "mumbai" in before["train"]
    manifest = oscd.prepare(tmp_path / "raw", tmp_path / "out", ["mumbai"])
    cities = manifest["cities"]
    assert cities["test"] == ["mumbai"] and "mumbai" not in cities["train"] + cities["val"]
    assert cities["val"] == before["val"]
    with pytest.raises(ValueError, match="training split"):
        oscd.holdout_split(before, ["dubai"])


def test_india_benchmark_runs_end_to_end_on_synthetic_data(tmp_path: Path):
    from ml import india_benchmark

    make_oscd(tmp_path / "raw")
    oscd.prepare(tmp_path / "raw", tmp_path / "data", ["mumbai"])
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    write_tiny_checkpoint(ckpt / "fc_siam_diff_levir.pt")
    save_checkpoint(ckpt / "swin_siamese_levir.pt", "swin_siamese",
                    build_model("swin_siamese", pretrained_backbone=False), {}, {"threshold": 0.5})
    pairs = {"fc_siam_diff_s2": ("fc_siam_diff", "ml/configs/fc_siam_diff_s2.json")}
    original = dict(india_benchmark.PAIRS)
    config = json.loads(Path(pairs["fc_siam_diff_s2"][1]).read_text())
    config.update(model_kwargs={"base": 4, "dropout": 0.0}, batch_size=2)
    (tmp_path / "cfg.json").write_text(json.dumps(config))
    india_benchmark.PAIRS.clear()
    india_benchmark.PAIRS["fc_siam_diff_s2"] = ("fc_siam_diff", str(tmp_path / "cfg.json"))
    try:
        args = india_benchmark.parse(["--skip-prepare", "--seeds", "1", "--epochs", "1",
                                      "--data-root", str(tmp_path / "data"), "--checkpoint-dir", str(ckpt),
                                      "--experiment-dir", str(tmp_path / "exp"), "--out", str(tmp_path / "out")])
        result = india_benchmark.run(args)
    finally:
        india_benchmark.PAIRS.clear()
        india_benchmark.PAIRS.update(original)
    assert result["test_city"] == "mumbai" and "fc_siam_diff_s2" in result["models"]
    assert (tmp_path / "out" / "results.md").is_file() and (tmp_path / "out" / "precision_recall.png").is_file()



def test_upload_location_pdf_report_and_uncertainty(settings, samples_dir):
    india = settings.model_copy(update={"india_only": True})
    img = scene()
    png = io.BytesIO()
    Image.fromarray(img).save(png, format="PNG")
    pair = {"t1": ("a.png", png.getvalue()), "t2": ("b.png", png.getvalue())}
    with TestClient(create_app(india, log_to_file=False)) as client:
        bad = client.post("/api/analyses/upload", files=pair, data={"state": "Texas"})
        assert bad.json()["error"]["code"] == "UNKNOWN_REGION"
        bad = client.post("/api/analyses/upload", files=pair, data={"state": "Kerala", "district": "Agra"})
        assert bad.json()["error"]["code"] == "UNKNOWN_DISTRICT"
        made = client.post("/api/analyses/upload", files=pair, data={
            "state": "Karnataka", "district": "Bengaluru Urban", "place": "Yelahanka $5 & <site>", "pixel_size_m": "10",
            "model": "fc_siam_diff"})
        assert made.status_code == 202
        done = wait_for(client, made.json()["id"])
        assert done["status"] == "completed" and "uncertainty" in done["artifacts"]
        assert done["inputs"]["pixel_size_m"] == 10
        pdf = client.get(f"/api/analyses/{done['id']}/report")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF") and len(pdf.content) > 10_000
        assert "attachment" in pdf.headers["content-disposition"]
        assert client.get("/api/analyses/" + "0" * 32 + "/report").status_code == 404


def test_georeferenced_indian_upload_produces_report(settings):
    with TestClient(create_app(settings.model_copy(update={"india_only": True}), log_to_file=False)) as client:
        tif = geotiff_bytes(scene(), crs="EPSG:32643", origin=(780000.0, 1450000.0))
        made = client.post("/api/analyses/upload", files={"t1": ("a.tif", tif), "t2": ("b.tif", tif)},
                           data={"model": "fc_siam_diff"})
        assert made.status_code == 202, made.text
        done = wait_for(client, made.json()["id"])
        assert client.get(f"/api/analyses/{done['id']}/report").content.startswith(b"%PDF")


def test_footprint_across_two_districts_reports_shares_and_primary():
    # straddles the Bengaluru Urban / Bengaluru Rural boundary
    ring = [(77.55, 13.10), (77.65, 13.10), (77.65, 13.30), (77.55, 13.30), (77.55, 13.10)]
    found = regions.footprint_location(ring)
    names = [d["name"] for d in found["districts"]]
    assert {"Bengaluru Urban", "Bengaluru Rural"} <= set(names)
    assert found["primary_district"] == names[0]
    assert sum(d["percent"] for d in found["districts"]) == pytest.approx(100, abs=1.0)


def test_nodata_is_excluded_and_areas_are_consistent(settings):
    img = scene()
    later, _ = with_building(img)
    later[:, 60:] = 0  # no data in the right part of the later image

    def tif(array, nodata=None):
        return geotiff_bytes(array, crs="EPSG:32643", origin=(780000.0, 1450000.0), nodata=nodata)

    with TestClient(create_app(settings.model_copy(update={"india_only": True}), log_to_file=False)) as client:
        files = {"t1": ("a.tif", tif(img)), "t2": ("b.tif", tif(later, nodata=0))}
        check = client.post("/api/analyses/inspect", files=files).json()
        assert check["compatible"] and check["location"]["primary_state"] and check["checks"]["valid_percent"] < 70
        made = client.post("/api/analyses/upload", files=files,
                           data={"model": "fc_siam_diff", "threshold": "0.05", "t1_date": "2020-01-01",
                                 "t2_date": "2025-01-01"})
        done = wait_for(client, made.json()["id"])
        body = client.get(f"/api/analyses/{done['id']}/results").json()["results"]
        geo, stats = body["geospatial"], body["statistics"]
        assert stats["total_pixels"] < 96 * 96
        assert geo["valid_area_m2"] < geo["footprint_area_m2"]
        assert geo["changed_area_m2"] <= geo["valid_area_m2"] * 1.0001
        assert geo["region_count"] == stats["region_count"]
        assert body["location"]["districts"]
        filtered = client.post(f"/api/analyses/{done['id']}/threshold",
                               json={"threshold": 0.05, "min_region_pixels": 100000}).json()["results"]
        assert filtered["statistics"]["changed_pixels"] == 0
        assert client.get(f"/api/analyses/{done['id']}/report").content.startswith(b"%PDF")


def test_dates_in_the_wrong_order_and_offset_pair_are_reported(settings):
    rng = np.random.default_rng(3)
    base = np.kron(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8), np.ones((8, 8, 1), dtype=np.uint8))
    moved = np.roll(base, 9, axis=1)

    def png(a):
        out = io.BytesIO()
        Image.fromarray(a).save(out, format="PNG")
        return out.getvalue()

    with TestClient(create_app(settings, log_to_file=False)) as client:
        files = {"t1": ("a.png", png(base)), "t2": ("b.png", png(moved))}
        assert any("offset" in w for w in client.post("/api/analyses/inspect", files=files).json()["warnings"])
        bad = client.post("/api/analyses/upload", files=files, data={"t1_date": "2025-01-01", "t2_date": "2020-01-01"})
        assert bad.json()["error"]["code"] == "INVALID_DATES"


def test_every_boundary_is_a_drawable_polygon():
    """Maps skip geometry collections, which once left seven states off the dashboard."""
    shapes = [*(f for f, _ in regions.state_features()), *regions.district_features()]
    assert {f["geometry"]["type"] for f in shapes} <= {"Polygon", "MultiPolygon"}
