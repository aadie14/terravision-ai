# TerraVision AI – live demonstration guide

## Start
Double-click `start_demo.bat` in the project folder. Two terminal windows open (keep both open) and the browser
opens http://localhost:5173/new. If the page is not ready, wait a few seconds and refresh.

Manual commands (PowerShell, from the project folder, two windows):

    .venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
    cd frontend; npm run dev

## Screens
Top bar: Dashboard, New Analysis, Analysis History, Model Information, Settings.

## Demo 1 – Indian location from files (main demo, works offline)
1. New Analysis → **Upload images** (the page opens on "Fetch Sentinel-2").
2. Before: `samples\sentinel2\bengaluru_north_t1.tif`   After: `samples\sentinel2\bengaluru_north_t2.tif`
3. Dates 15-03-2019 and 06-02-2025. The "Image check" card shows both previews, Karnataka and Bengaluru Urban.
4. Run change detection. Show the headline figures, then Before/after, "Layers and zoom", Uncertainty and Map.
5. Show the Location and Imagery source cards, then download the PDF report.
6. Go to Dashboard: Karnataka is now highlighted on the India map.

Say this: "This pair has no ground truth, so we show no accuracy figure. Some flagged area is seasonal farmland and
water, not construction. It has not been validated on Indian ground truth."

## Demo 1c – live Sentinel-2 retrieval (needs internet; rehearse first)
New Analysis → Fetch Sentinel-2 → Karnataka, Bengaluru Urban → Draw area (each side under 25 km) → Find candidate
scenes → pick one per period → Preview and check images → Run change detection. Tested with real imagery on 25 December (Devanahalli, March 2019 vs February 2025): preview took about 30 s and the analysis about 40 s. It depends on the network, so fall back to Demo 1 if it is slow.

## Demo 1b – second Indian location (optional)
`demo_inputs\mumbai_t1.tif` and `mumbai_t2.tif` (no mask; dates 30-11-2015 and 19-03-2018). Shows Maharashtra,
Sub Urban Mumbai. Mumbai is an OSCD **training** city: use it to show location detection, never as evidence of
accuracy. The sub-district is unnamed in the boundary source.

## Demo 2 – measured accuracy (benchmark image, not an Indian site)
1. T1 `samples\levir\test_45_t1.png`, T2 `samples\levir\test_45_t2.png`, mask `samples\levir\test_45_gt.png`.
2. Leave the location empty; pixel size 0.5. Run.
3. Show F1, IoU and the Ground truth tab, then the PDF.

Say this: "This is a LEVIR-CD test image from Texas, never used in training. It shows accuracy against real labels."

## Optional checks to show robustness
- Upload two images of different sizes: a clear validation error appears.
- Model Comparison and Analysis History pages.

## Before the evaluators arrive
- Run Demo 1 once. The first run loads the model and is slower.
- The map background (OpenStreetMap) and the satellite search need internet. Upload, inference and the PDF do not.

## Known limitations
- No validated Indian accuracy; the Indian benchmark (`python -m ml.india_benchmark`) has not been run.
- Binary change only; RGB only (no NDVI/NDWI); no cloud masking.
- For PNG/JPEG the location is as declared by the user, and area needs a user-supplied pixel size. Such images
  cannot be checked to be in India.
- Probabilities are not calibrated; the uncertainty map is the entropy of the model output.
- Boundaries come from a public mirror of Survey of India layers; some sub-districts are missing or unnamed.
  Clouds and shadows are not masked.

## What already worked and is unchanged
Upload and bundled-sample analysis, four trained checkpoints, sliding-window inference, slider/overlay/mask/confidence
views, threshold control, PNG/JSON/GeoTIFF/GeoJSON downloads, history, model comparison, satellite retrieval.

## Backup
`_checkpoint_before_phase2.zip` holds the project as it was before the second update, and
`_backup_before_ui_2026-12-25\` and `_backup_before_phase2_2026-12-25\` holds the individual files that update replaced. To roll back, copy them over the
project folder. The first update's originals are in `_backup_before_demo_2026-12-25\`.
