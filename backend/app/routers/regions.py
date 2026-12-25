"""Indian region catalogue with separate, evidence-based coverage statuses."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.errors import NotFoundError
from backend.app.services import regions
from backend.app.state import AppState, get_state

router = APIRouter(prefix="/api/regions", tags=["regions"])

# Only what is actually in the repository. Extend when real evidence exists.
IMAGERY = {"Karnataka": "bundled Sentinel-2 pair (north Bengaluru, no ground truth)"}
TRAINING_DATA = {"Maharashtra": "OSCD Mumbai, one city, in the training split of the released Sentinel-2 models"}
TESTED_INFERENCE = {"Karnataka": "runs end to end; accuracy not measurable (no ground truth)"}


@router.get("")
def list_regions(state: AppState = Depends(get_state)) -> dict:
    items = []
    for feature, _ in regions.state_features():
        p = feature["properties"]
        name = p["name"]
        items.append({
            **p,
            "priority": name in regions.PRIORITY,
            "status": {
                "boundary": "available",
                "imagery": IMAGERY.get(name, "none bundled (searchable through Earth Search)"),
                "validated_dataset": "none",
                "training_data": TRAINING_DATA.get(name, "none"),
                "tested_inference": TESTED_INFERENCE.get(name, "not tested"),
            },
        })
    return {"country": "India", "india_only": state.settings.india_only, "attribution": regions.ATTRIBUTION,
            "regions": items}


@router.get("/boundaries")
def boundaries() -> dict:
    return {"type": "FeatureCollection", "features": [f for f, _ in regions.state_features()]}


@router.get("/{name}/districts")
def districts(name: str) -> dict:
    if name not in regions.state_names():
        raise NotFoundError("Region", name)
    return {"type": "FeatureCollection", "vintage": "Survey of India",
            "features": [f for f in regions.district_features() if f["properties"]["state"] == name]}
