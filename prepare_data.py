"""Prepare and validate the fixed train/validation/test manifest."""

import argparse
import json

from config import MANIFEST, SEED
from data_loader import check_source, load_manifest, prepare_manifest, save_manifest
from model_registry import legacy_inventory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download TFDS NIH malaria if needed")
    parser.add_argument("--force", action="store_true", help="Deliberately recreate frozen manifest")
    parser.add_argument("--check-hashes", action="store_true", help="Compare every decoded image with manifest")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if MANIFEST.exists() and not args.force:
        if args.download:
            from audit_cached_data import cache_directory
            import tensorflow_datasets as tfds

            tfds.builder("malaria", data_dir=str(cache_directory().parent.parent)).download_and_prepare()
        manifest = load_manifest()
        check_source(manifest, hash_check=args.check_hashes)
        print("Using existing frozen manifest")
    else:
        manifest = prepare_manifest(download=args.download, seed=args.seed)
        save_manifest(manifest, force=args.force)
        check_source(manifest, hash_check=args.check_hashes)
        print(f"Created {MANIFEST}")
    audit = MANIFEST.parent / "legacy_checkpoint_audit.json"
    audit.write_text(json.dumps(legacy_inventory(), indent=2, ensure_ascii=False) + "\n",
                     encoding="utf-8")
    print(json.dumps({"dataset_version": manifest["dataset_version"],
                      "counts": manifest["split_counts"],
                      "duplicate_groups": manifest["duplicate_groups"],
                      "sha256": manifest["digest"],
                      "patient_grouping": manifest["patient_grouping"]}, indent=2))


if __name__ == "__main__":
    main()
