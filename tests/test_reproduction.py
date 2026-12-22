"""CPU-only regression tests for dataset separation and paper evaluation."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.provenance import prepare_evaluation
from synthesis.heldout import prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_false_positives as fp
import analyze_seed_robustness as seeds
import score_pidray_hidden as hidden


class TestReproduction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_worker_failure_is_reported(self):
        script = """
            set -eo pipefail
            GPU_LIST=(0 1)
            NUM_GPUS=2
            run_eval() { echo "$1 $2"; [[ "$1" != "bad" ]]; }
            source scripts/eval_jobs.sh
            for job in first bad last; do launch_eval "$job"; done
            finish_evals
        """
        result = subprocess.run(
            ["bash", "-c", script], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("GPU=1 args=bad", result.stderr)
        self.assertCountEqual(result.stdout.splitlines(), ["first 0", "bad 1", "last 0"])

    def test_splits(self):
        src = self.root / "source"
        self.write("source/A.png", 1)
        self.write("source/B.png", 2)
        held = self.write("held.json", {"images": [{"file_name": "xray/A.png"}]})
        out = self.root / "out"
        run = prepare(src, held, out)
        self.assertEqual([p.name for p in (run / "xray").iterdir()], ["B.png"])
        self.assertEqual((run / "xray/B.png").read_bytes(), (src / "B.png").read_bytes())
        with self.assertRaises(ValueError):
            prepare(src, held, out, already_filtered=True)
        for names in ([], ["unmatched.png"], ["A.png", "xray/A.png"]):
            self.write("held.json", {"images": [{"file_name": n} for n in names]})
            with self.assertRaises(ValueError):
                prepare(src, held, out)

    def test_resume(self):
        checkpoint = self.write("checkpoint.pt", 1)
        ann = self.write("ann.json", {})
        args = SimpleNamespace(
            sam2_ckpt=checkpoint, ckpt_suffix="48", model_seed=3, seed=1,
            train_data_profile="", dataset="test", start_id=0, end_id=1,
            gra="1.0", model_scale="small", mask_threshold=0.5,
            pred_iou_thresh=0.77, stability_score=0.9, deterministic=True,
            amp=True, resume_from_results=True,
        )
        def check():
            prepare_evaluation(self.root, args, ann, self.root)

        check()
        self.write("coco_instances_results.json", [])
        meta = self.root / "evaluation_provenance.json"
        original = meta.read_bytes()
        check()
        args.pred_iou_thresh = 0.6
        with self.assertRaisesRegex(ValueError, "pred_iou_thresh"):
            check()
        args.pred_iou_thresh = 0.77
        self.write("ann.json", {"images": []})
        with self.assertRaisesRegex(ValueError, "annotation_sha256"):
            check()
        self.write("checkpoint.pt", 2)
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            check()
        self.assertEqual(original, meta.read_bytes())

    def test_method_paths(self):
        for method, suffix in (("UnSAMv2", "divide_and_conquer_1000"),
                               ("LAO-X", "fusion_bs16_xp_extreme")):
            path = hidden.DEFAULT_PREDICTIONS[method].parent.name
            self.assertIn(suffix, path)
            self.assertIn(f"unsamv2_{hidden.GRANULARITIES[method]}_", path)
            for dataset in ("CLCXray", "DET-COMPASS"):
                spec = fp.EXPERIMENTS[dataset, method]
                self.assertIn(suffix, spec["prediction"].parent.name)
                self.assertIn(f"unsamv2_{spec['granularity']}_", spec["prediction"].parent.name)

    def test_hidden_subset_and_s3(self):
        full = self.write("full.json", {
            "images": [{"id": i, "file_name": str(i), "height": 100, "width": 100}
                       for i in [3, 5]],
            "annotations": [{"id": 1, "image_id": 5, "bbox": [20, 20, 20, 20],
                             "area": 400, "iscrowd": 0, "category_id": 9}],
        })
        subset = self.write("hidden.json", {"images": [{"id": 0, "file_name": "5"}]})
        dataset, ids = hidden.build_hidden_gt(subset, full)
        self.assertEqual(ids, {5})
        pred = self.write("pred.json", [
            {"image_id": 3, "bbox": [20, 20, 20, 20], "score": 1.0},
            {"image_id": 5, "bbox": [70, 70, 20, 20], "score": 0.99},
            {"image_id": 5, "bbox": [20, 20, 20, 20], "score": 0.90},
        ])
        with contextlib.redirect_stdout(io.StringIO()):
            stats, before, after = hidden.evaluate_prediction(
                hidden.coco_from_dataset(dataset), ids, pred,
                hidden._get_protocol_preset("s3_r1p5_center")[0],
            )
        self.assertEqual((before, after), (2, 1))
        self.assertAlmostEqual(stats["AP50"], 1.0)

    def test_two_run_population_std(self):
        self.assertEqual(set(seeds.EXPERIMENTS), {1234, 3})
        def evaluate(_, result):
            self.assertIn("_xp_", result.parent.name)
            value = 0.8 if "seed2_annofusion" in result.parent.name else 0.6
            return dict.fromkeys(seeds.METRICS, value)

        with patch.object(seeds, "RESULT_ROOT", self.root), \
             patch.object(seeds, "evaluate", evaluate), \
             patch.object(sys, "argv", ["test", "--output-dir", str(self.root)]), \
             contextlib.redirect_stdout(io.StringIO()):
            seeds.main()
        rows = json.loads((self.root / "seed_metrics.json").read_text())["summary_rows"]
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertEqual(row["n"], 2)
            self.assertAlmostEqual(row["mean"], 0.7)
            self.assertAlmostEqual(row["population_std"], 0.1)


if __name__ == "__main__":
    unittest.main()
