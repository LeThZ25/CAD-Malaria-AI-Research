"""Export reproducible, labeled NIH cells for the Streamlit demo.

The source is the exact local TFDS cache and frozen split manifest used by
Colab. The exporter does not alter the training or evaluation datasets.
"""

import argparse
import csv
import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image

from audit_cached_data import iter_cached_examples
from config import ROOT, SEED
from data_loader import check_source, load_manifest


FIELDS = ("filename", "sample_id", "label", "split", "pixel_sha256", "manifest_digest")


def select_examples(manifest, *, split="test", per_class=500, seed=SEED):
    """Return deterministic sample indices, balanced between internal labels."""
    if per_class is None:
        return sorted(row["index"] for row in manifest["rows"] if row["split"] == split)
    if per_class < 1:
        raise ValueError("per_class must be >= 1")
    rng = random.Random(seed)
    selected = []
    for label in (0, 1):
        candidates = [row["index"] for row in manifest["rows"]
                      if row["split"] == split and row["label"] == label]
        if len(candidates) < per_class:
            raise ValueError(f"Only {len(candidates)} {split} cells for label {label}")
        selected.extend(rng.sample(candidates, per_class))
    return sorted(selected)


def export_samples(*, output=ROOT / "samples", split="test", per_class=500, seed=SEED):
    manifest = load_manifest()
    check_source(manifest)
    selected = select_examples(manifest, split=split, per_class=per_class, seed=seed)
    wanted = set(selected)
    rows = manifest["rows"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = []

    for index, (image, label) in enumerate(iter_cached_examples()):
        if index not in wanted:
            continue
        record = rows[index]
        if record["index"] != index or record["label"] != int(label) or record["split"] != split:
            raise ValueError(f"TFDS record {index} does not match frozen split")
        digest = hashlib.sha256(str(image.shape).encode("ascii") + image.tobytes()).hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"TFDS record {index} pixel SHA-256 mismatch")

        class_name = "parasitized" if label == 1 else "uninfected"
        filename = f"nih_{split}_{class_name}_{index:05d}.png"
        path = output / filename
        if path.exists():
            with Image.open(path) as saved:
                if not np.array_equal(np.asarray(saved.convert("RGB")), image):
                    raise ValueError(f"Existing file contains different pixels: {path}")
        else:
            Image.fromarray(image).save(path, format="PNG", optimize=True)
        catalog.append({
            "filename": filename,
            "sample_id": index,
            "label": class_name,
            "split": split,
            "pixel_sha256": digest,
            "manifest_digest": manifest["digest"],
        })

    if len(catalog) != len(selected):
        raise ValueError(f"Only exported {len(catalog)} of {len(selected)} requested cells")
    catalog_path = output / "catalog.csv"
    by_filename = {}
    if catalog_path.is_file():
        with catalog_path.open("r", encoding="utf-8", newline="") as handle:
            for previous in csv.DictReader(handle):
                index = int(previous["sample_id"])
                if not 0 <= index < len(rows):
                    raise ValueError(f"Invalid sample ID in catalog: {index}")
                expected = rows[index]
                label_name = "parasitized" if expected["label"] == 1 else "uninfected"
                expected_name = f"nih_{expected['split']}_{label_name}_{index:05d}.png"
                if (previous["manifest_digest"] != manifest["digest"]
                        or previous["filename"] != expected_name
                        or previous["label"] != label_name
                        or previous["split"] != expected["split"]
                        or previous["pixel_sha256"] != expected["sha256"]):
                    raise ValueError(f"Existing catalog row disagrees with manifest: {index}")
                if (output / expected_name).is_file():
                    by_filename[expected_name] = previous
    by_filename.update({record["filename"]: record for record in catalog})
    staged = output / "catalog.csv.tmp"
    with staged.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(by_filename.values(), key=lambda row: (row["split"], int(row["sample_id"]))))
    staged.replace(catalog_path)
    return len(catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--per-class", type=int, default=500)
    parser.add_argument("--all", action="store_true", help="Export every image from the selected split")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    count = export_samples(split=args.split, per_class=None if args.all else args.per_class,
                           seed=args.seed)
    print(f"Exported/verified {count} NIH images into {ROOT / 'samples'}; catalog retains previous exports")


if __name__ == "__main__":
    main()
