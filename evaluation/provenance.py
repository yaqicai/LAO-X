"""Validate cached predictions before opening them for resume."""
import datetime
import hashlib
import json
from pathlib import Path
import sys


def _digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_evaluation(output_dir, args, val_json, image_root):
    root = Path(output_dir)
    metadata = root / "evaluation_provenance.json"
    settings = {
        "checkpoint": str(Path(args.sam2_ckpt).resolve()),
        "checkpoint_sha256": _digest(args.sam2_ckpt),
        "annotation_sha256": _digest(val_json),
        "image_root": str(Path(image_root).resolve()),
        "checkpoint_suffix": args.ckpt_suffix,
        "model_seed": args.model_seed,
        "evaluation_seed": args.seed,
        "train_data_profile": args.train_data_profile,
        "dataset": args.dataset,
        "start_id": args.start_id,
        "end_id": args.end_id,
        "granularity": args.gra,
        "model_scale": args.model_scale,
        "mask_threshold": args.mask_threshold,
        "pred_iou_thresh": args.pred_iou_thresh,
        "stability_score": args.stability_score,
        "deterministic": args.deterministic,
        "amp": args.amp,
    }
    cached = any((root / name).exists() for name in (
        "coco_instances_results.json", "coco_instances_progress.json",
    ))
    if cached:
        previous = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
        changes = [k for k, v in settings.items() if k not in previous or previous[k] != v]
        if changes:
            raise ValueError(
                f"Unverified or incompatible predictions in {root} ({', '.join(changes)}). "
                "Choose a new EXPERIMENT or --output-dir."
            )
        if args.resume_from_results:
            return

    settings["command"] = sys.argv
    settings["created_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = metadata.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(settings, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(metadata)
