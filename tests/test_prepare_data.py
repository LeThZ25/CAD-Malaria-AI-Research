"""Preparing an existing manifest still downloads a missing Colab cache."""

import sys
from types import SimpleNamespace


def test_download_existing_manifest_before_check(monkeypatch, tmp_path):
    import prepare_data

    manifest_path = tmp_path / "artifacts" / "split_manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text("{}", encoding="utf-8")
    actions = []

    class StubBuilder:
        def download_and_prepare(self):
            actions.append("download")

    def builder(name, **kwargs):
        assert name == "malaria"
        assert "data_dir" in kwargs
        return StubBuilder()

    monkeypatch.setitem(sys.modules, "tensorflow_datasets",
                        SimpleNamespace(builder=builder))
    monkeypatch.setattr(prepare_data, "MANIFEST", manifest_path)
    monkeypatch.setattr(prepare_data, "load_manifest", lambda: {
        "dataset_version": "1.0.0", "split_counts": {}, "duplicate_groups": 0,
        "digest": "example", "patient_grouping": "unavailable",
    })
    monkeypatch.setattr(prepare_data, "check_source",
                        lambda manifest, hash_check: actions.append(
                            "hash_check" if hash_check else "metadata_check"
                        ))
    monkeypatch.setattr(prepare_data, "legacy_inventory", lambda: {})
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--download", "--check-hashes"])

    prepare_data.main()

    assert actions == ["download", "hash_check"]
