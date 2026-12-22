#!/usr/bin/env python3
"""Evaluate the two XP training runs under the fixed S3-1.5 detection protocol.

Paths: annotations from ``$LAOX_DATA_ROOT`` (default ``<repo>/datasets``);
predictions from ``$LAOX_OUTPUT_EVAL`` (default ``<repo>/output_eval``);
reports to ``$LAOX_RESULTS_ROOT/analysis/seed_robustness`` (default
``<repo>/results``) unless ``--output-dir`` is given.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from analyze_false_positives import (
    _filter_s3_predictions,
    _load_prediction_list,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = Path(os.environ.get("LAOX_OUTPUT_EVAL", PROJECT_ROOT / "output_eval"))
DATA_ROOT = Path(os.environ.get("LAOX_DATA_ROOT", PROJECT_ROOT / "datasets"))
RESULTS_ROOT = Path(os.environ.get("LAOX_RESULTS_ROOT", PROJECT_ROOT / "results"))

DATASETS = {
    "DET-COMPASS": {
        "slug": "det_compass_xp",
        "end_id": 307,
        "annotation": DATA_ROOT
        / "det_compass_xp"
        / "annotations"
        / "coco_agnostic.json",
    },
    "CLCXray": {
        "slug": "clcxray",
        "end_id": 956,
        "annotation": DATA_ROOT / "CLCXray" / "annotations" / "coco_agnostic.json",
    },
}

# Keys are the training seeds recorded in the checkpoints. The second
# run's historical directory contains "seed2" despite its training seed of 3.
EXPERIMENTS = {
    1234: "crop_musc_aug_fusion_bs16_xp",
    3: "crop_musc_aug_fusion_bs16_xp_seed2_annofusion",
}

METRICS = {
    "AP50": 1,
    "AP75": 2,
    "AP50:95": 0,
    "AR1": 6,
    "AR10": 7,
}


def prediction_path(dataset: dict, experiment: str) -> Path:
    directory = (
        f"{dataset['slug']}_img0_{dataset['end_id']}_unsamv2_1.0_"
        f"augmentation_restart_{experiment}_extreme_m0.5_48"
    )
    return RESULT_ROOT / directory / "coco_instances_results.json"


def evaluate(annotation_path: Path, result_path: Path) -> dict[str, float]:
    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)
    if not result_path.is_file():
        raise FileNotFoundError(result_path)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(annotation_path))
        predictions = _load_prediction_list(result_path)
        predictions = _filter_s3_predictions(coco_gt, predictions, 1.5)
        coco_dt = coco_gt.loadRes(predictions)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.useCats = 0
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {metric: float(evaluator.stats[index]) for metric, index in METRICS.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_ROOT / "analysis" / "seed_robustness",
    )
    for seed, name in EXPERIMENTS.items():
        parser.add_argument(f"--experiment-{seed}", default=name, help="Step 6 EXPERIMENT name")
    args = parser.parse_args()
    runs = {seed: getattr(args, f"experiment_{seed}") for seed in EXPERIMENTS}
    if len(set(runs.values())) != len(runs):
        parser.error("Use a distinct experiment for each training seed")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seed_rows = []
    for dataset_name, dataset in DATASETS.items():
        for seed, experiment in runs.items():
            result_path = prediction_path(dataset, experiment)
            provenance = result_path.with_name("evaluation_provenance.json")
            if provenance.exists():
                recorded = json.loads(provenance.read_text(encoding="utf-8")).get("model_seed")
                if recorded is not None and int(recorded) != seed:
                    raise ValueError(f"{provenance}: expected seed {seed}, found {recorded}")
            seed_rows.append(
                {
                    "dataset": dataset_name,
                    "run": experiment,
                    "training_seed": seed,
                    "granularity": 1.0,
                    "protocol": "S3_gt_bbox_expand1p50_center",
                    **evaluate(Path(dataset["annotation"]), result_path),
                    "annotation_json": str(dataset["annotation"]),
                    "prediction_json": str(result_path),
                }
            )

    summary_rows = []
    for dataset_name in DATASETS:
        dataset_rows = [row for row in seed_rows if row["dataset"] == dataset_name]
        for metric in METRICS:
            values = np.asarray([row[metric] for row in dataset_rows], dtype=float)
            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "metric": metric,
                    "n": values.size,
                    "mean": float(values.mean()),
                    "population_std": float(values.std(ddof=0)),
                    "population_variance": float(values.var(ddof=0)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )

    seed_csv = args.output_dir / "seed_metrics.csv"
    with seed_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=seed_rows[0].keys())
        writer.writeheader()
        writer.writerows(seed_rows)

    summary_csv = args.output_dir / "seed_metrics_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    output_json = args.output_dir / "seed_metrics.json"
    output_json.write_text(
        json.dumps(
            {
                "protocol": {
                    "name": "S3_gt_bbox_expand1p50_center",
                    "expand_ratio": 1.5,
                    "filter": "prediction bbox center inside expanded GT bbox",
                    "granularity": 1.0,
                    "class_agnostic": True,
                    "max_dets": [1, 10, 100],
                    "std_ddof": 0,
                },
                "seed_rows": seed_rows,
                "summary_rows": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {seed_csv}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {output_json}")


if __name__ == "__main__":
    main()
