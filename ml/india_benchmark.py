"""Indian-region benchmark: fine-tune with Mumbai held out, then test both models on Mumbai.

    python -m ml.india_benchmark                 # 3 seeds, both architectures (GPU recommended)

Needs the two LEVIR-CD checkpoints in ``checkpoints/`` (they never saw Indian imagery). Mumbai is moved
out of OSCD training and is the only test city; validation cities are unchanged and choose the epoch and
threshold. Released checkpoints are not touched: new ones go to ``checkpoints/india/``. Re-running skips
finished runs. One city is a small test set, so treat the numbers as a case study, not as India-wide accuracy.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ml import calibrate, train
from ml.checkpoint import load_model
from ml.data import oscd
from ml.device import best_device
from ml.evaluate import evaluate_full_images
from ml.inference import predict_pair
from ml.models.registry import MODEL_SPECS

CITY = "mumbai"
PAIRS = {"swin_siamese_s2": ("swin_siamese", "ml/configs/swin_siamese_s2.json"),
         "fc_siam_diff_s2": ("fc_siam_diff", "ml/configs/fc_siam_diff_s2.json")}
METRICS = ("precision", "recall", "f1", "iou", "accuracy")


@torch.inference_mode()
def pr_points(key: str, ckpt_dir: Path, data_root: Path, device: torch.device) -> list[tuple[float, float]]:
    spec = MODEL_SPECS[key]
    model, _ = load_model(ckpt_dir / spec.default_checkpoint, expected_key=key)
    model.to(device)
    (_, a, b, m), = oscd.load_test_cities(data_root)
    result = predict_pair(model, a, b, device=device, tile=spec.tile_size, overlap=64, amp=device.type == "cuda")
    prob = result.probability
    truth = m == 1
    points = []
    for t in np.linspace(0.01, 0.99, 50):
        pred = prob > t
        tp = int((pred & truth).sum())
        if pred.sum() and truth.sum():
            points.append((tp / int(truth.sum()), tp / int(pred.sum())))
    return points


def run(args: argparse.Namespace) -> dict:
    device = best_device()
    data_root, ckpt_root, out = args.data_root, args.checkpoint_dir, args.out
    out.mkdir(parents=True, exist_ok=True)
    for _, (base, _) in PAIRS.items():
        init = ckpt_root / MODEL_SPECS[base].default_checkpoint
        if not init.is_file():
            raise SystemExit(f"Missing {init}. Download it from the Phase-1 release into {ckpt_root}/")
    if not args.skip_prepare:
        oscd.download(args.raw_root)
        oscd.prepare(args.raw_root, data_root, [CITY])
    manifest = json.loads((data_root / "manifest.json").read_text())
    if manifest.get("held_out") != [CITY] or CITY in manifest["cities"]["train"]:
        raise SystemExit(f"{data_root} is not a {CITY} hold-out split; refusing to report it")
    calibrate.DATA_ROOTS["sentinel2"] = data_root

    results: dict = {"test_city": CITY, "test_images": 1, "seeds": args.seeds, "device": device.type,
                     "split": manifest["cities"], "models": {}}
    curves: dict = {}
    for key, (base, config) in PAIRS.items():
        before_dir = out / "before_levir_only"
        before_dir.mkdir(exist_ok=True)
        before = evaluate_full_images(base, ckpt_root, data_root, before_dir, device)
        runs = []
        for seed in args.seeds:
            name = f"india_{CITY}_{key}_seed{seed}"
            ckpt_dir = ckpt_root / "india" / f"seed{seed}"
            summary = args.experiment_dir / name / "summary.json"
            if not (summary.is_file() and (ckpt_dir / MODEL_SPECS[key].default_checkpoint).is_file()):
                cfg = {**train.DEFAULTS, **json.loads(Path(config).read_text(encoding="utf-8-sig"))}
                cfg.update(data_root=str(data_root), seed=seed, run_name=name, checkpoint_dir=str(ckpt_dir),
                           experiment_dir=str(args.experiment_dir),
                           init_checkpoint=str(ckpt_root / MODEL_SPECS[base].default_checkpoint))
                if args.epochs:
                    cfg["epochs"] = args.epochs
                train.train(cfg)
                calibrate.sweep(key, ckpt_dir, device)
            run_out = out / f"seed{seed}"
            run_out.mkdir(exist_ok=True)
            test = evaluate_full_images(key, ckpt_dir, data_root, run_out, device)
            history = [json.loads(x) for x in (args.experiment_dir / name / "history.jsonl").read_text().splitlines()]
            test["train_minutes"] = round(sum(h["epoch_seconds"] for h in history) / 60, 2)
            test["epochs_run"] = len(history)
            runs.append(test)
            if seed == args.seeds[0]:
                curves[key] = (history, pr_points(key, ckpt_dir, data_root, device))
        agg = {m: {"mean": statistics.mean(r[m] or 0 for r in runs),
                   "std": statistics.stdev(r[m] or 0 for r in runs) if len(runs) > 1 else None} for m in METRICS}
        results["models"][key] = {"before_levir_only": {m: before[m] for m in METRICS}, "after": agg, "runs": runs}

    (out / "results.json").write_text(json.dumps(results, indent=2))
    _plots(curves, out)
    _markdown(results, out / "results.md")
    return results


def _plots(curves: dict, out: Path) -> None:
    panels = (("train_loss", "Training loss"), ("val_f1", "Validation F1"), (None, "Precision-recall on Mumbai"))
    for field, title in panels:
        fig, ax = plt.subplots(figsize=(6, 4))
        for key, (history, pr) in curves.items():
            label = MODEL_SPECS[key].display_name
            if field:
                ax.plot([h["epoch"] for h in history], [h[field] or 0 for h in history], label=label)
            elif pr:
                ax.plot(*zip(*pr, strict=True), label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch" if field else "Recall")
        ax.set_ylabel(title if field else "Precision")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"{field or 'precision_recall'}.png", dpi=150)
        plt.close(fig)


def _markdown(results: dict, path: Path) -> None:
    lines = [f"# Mumbai hold-out benchmark ({len(results['seeds'])} seed(s), {results['device']})", "",
             "Test data: one OSCD city (Mumbai), never used for training or selection in these runs.", "",
             "| Model | Stage | Precision | Recall | F1 | IoU | Accuracy |", "|---|---|---|---|---|---|---|"]
    for key, row in results["models"].items():
        name = MODEL_SPECS[key].display_name
        before = " | ".join(f"{(row['before_levir_only'][m] or 0) * 100:.2f}" for m in METRICS)
        after = " | ".join(f"{row['after'][m]['mean'] * 100:.2f}"
                           + (f" ± {row['after'][m]['std'] * 100:.2f}" if row["after"][m]["std"] is not None else "")
                           for m in METRICS)
        lines += [f"| {name} | before (LEVIR-CD only) | {before} |", f"| {name} | after (fine-tuned) | {after} |"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, help="override the config epochs (for smoke tests)")
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/OSCD"))
    p.add_argument("--data-root", type=Path, default=Path("data/processed/oscd256_mumbai"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--experiment-dir", type=Path, default=Path("experiments"))
    p.add_argument("--out", type=Path, default=Path("reports/dataset_comparison/india_mumbai"))
    p.add_argument("--skip-prepare", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
    sys.exit(0)
