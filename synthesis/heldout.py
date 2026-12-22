"""Build a flat mining input directory before computing cross-image features."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile


def image_name(value):
    # The source directory is flat, COCO paths may include a directory prefix.
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Missing COCO file_name")
    name = value.replace("\\", "/").split("/")[-1]
    if not name or name in {".", ".."}:
        raise ValueError(f"Invalid COCO file_name: {value!r}")
    return name


def heldout_names(coco):
    names = [image_name(img.get("file_name")) for img in coco["images"]]
    if not names or len(names) != len(set(names)):
        raise ValueError("Held-out COCO must contain nonempty, unique image basenames")
    return set(names)


def prepare(source, heldout, output, already_filtered=False):
    excluded = heldout_names(json.loads(heldout.read_text(encoding="utf-8")))
    inputs = {p.name: p for p in source.glob("*.png") if p.is_file()}
    if already_filtered:
        if excluded.intersection(inputs):
            raise ValueError("Pre-filtered source still contains held-out images")
    elif missing := excluded.difference(inputs):
        raise ValueError(f"{len(missing)} held-out images missing from source, e.g. {min(missing)}")
    selected = sorted(inputs.keys() - excluded)
    if not selected:
        raise ValueError("No training PNGs remain after held-out exclusion")

    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=output.resolve(), prefix="mining_"))
    images = run / "xray"
    images.mkdir()
    for name in selected:
        try:
            (images / name).symlink_to(inputs[name].resolve())
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows accounts without symlink privileges.
            shutil.copyfile(inputs[name], images / name)
    manifest = {"held_out": sorted(excluded), "mining": selected}
    (run / "split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--already-filtered", action="store_true")
    print(prepare(**vars(parser.parse_args())))
