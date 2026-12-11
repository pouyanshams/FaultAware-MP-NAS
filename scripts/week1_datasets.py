"""Verify the Week 1 release split files, fingerprints and recorded input evidence."""

from collections import Counter
import gzip
import hashlib
import json

from _bootstrap import ROOT
from tinyfault.config import load_config, verify_sources
from tinyfault.datasets.common import check_disjoint, fingerprint
from week1_results import CAMPAIGNS


def splits_and_manifest(dataset):
    names = ("manifest.json", "train.json", "validation.json", "test.json")
    if dataset == "speech_commands":
        root = ROOT / "manifests/week1/speech_commands"
        files = {name: gzip.decompress((root / f"{name}.gz").read_bytes()) for name in names}
    else:
        root = ROOT / "manifests/phase2" / dataset
        files = {name: (root / name).read_bytes() for name in names}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = json.loads(files.pop("manifest.json"))
    splits = {name.removesuffix(".json"): json.loads(data) for name, data in files.items()}
    return manifest, splits, hashes


def verify_groups(dataset, config, manifest, splits):
    detail = manifest["details"]
    if dataset == "uci_har":
        groups = detail["subjects"]
        check_disjoint(groups)
        assert set.union(*(set(ids) for ids in groups.values())) == set(range(1, 31))
        for split, key in (("train", "training_subjects"), ("validation", "validation_subjects"),
                           ("test", "test_subjects")):
            assert len(groups[split]) == config["dataset"]["split"][key]
            assert {int(sample.split("/")[1]) for sample in splits[split]} == set(groups[split])
    elif dataset == "mitbih":
        groups = detail["records"]
        recipe = config["dataset"]["split"]
        aliases = {int(k): int(v) for k, v in recipe["patient_alias"].items()}
        patients = {split: [aliases.get(rec, rec) for rec in ids] for split, ids in groups.items()}
        assert patients == detail["patients"]
        assert set(groups["train"]) | set(groups["validation"]) == set(recipe["development_records"])
        assert len(groups["validation"]) == recipe["validation_records"]
        assert groups["test"] == recipe["test_records"]
        check_disjoint(patients)
        for split, records in groups.items():
            assert {int(sample.split("/", 1)[0]) for sample in splits[split]} == set(records)
            counts = zip(*(detail["record_details"][str(rec)]["kept_counts"] for rec in records), strict=True)
            assert [sum(values) for values in counts] == manifest["class_counts"][split]
    elif dataset == "speech_commands":
        check_disjoint(detail["speakers"])
        check_disjoint(detail["background_files"])
        labels = config["dataset"]["classes"]
        inventories = {f["path"]: f for f in manifest["raw_inventory"]}
        selected = {}
        for split, ids in splits.items():
            speakers = set(detail["speakers"][split])
            counts = Counter()
            for sample in ids:
                word, filename = sample.split("/", 1)
                if word == "silence":
                    assert sample in detail["silence"][split]
                    counts["silence"] += 1
                    continue
                assert filename.split("_nohash_", 1)[0] in speakers
                assert "sha256" in inventories[sample]
                selected[sample] = {key: inventories[sample][key] for key in ("bytes", "sha256")}
                counts[word if word in labels[:-2] else "unknown"] += 1
            assert [counts[label] for label in labels] == manifest["class_counts"][split]
        production = detail["production_inventory"]
        assert len(selected) == production["selected_audio_files"]
        assert fingerprint(selected) == production["selected_audio_sha256"]
    elif dataset == "toycar":
        for split, ids in splits.items():
            device_counts = detail["per_device_normal_anomaly"][split]
            counts = [sum(values) for values in zip(*device_counts.values(), strict=True)]
            assert counts == manifest["class_counts"][split]
            assert sum(detail["clip_window_counts"][clip] for clip in ids) == detail["window_counts"][split]


def main():
    verify_sources(ROOT)
    evidence = json.loads((ROOT / "manifests/week1/verification.json").read_text())
    summary = json.loads((ROOT / "results/week1/summary.json").read_text())
    for (config_name, _, _), result in zip(CAMPAIGNS, summary, strict=True):
        config = load_config(ROOT / "configs" / f"{config_name}.yaml")
        dataset = config["dataset"]["name"]
        detail = evidence[dataset]
        manifest, splits, hashes = splits_and_manifest(dataset)
        check_disjoint(splits)
        assert config["model"]["id"] == result["model_id"]
        assert splits == manifest["splits"]
        assert hashes == detail["sha256_uncompressed"]
        assert fingerprint(splits) == manifest["split_sha256"] == result["split_sha256"]
        preprocess = fingerprint({"recipe": config["dataset"]["preprocessing"], "details": manifest["details"],
                                  "raw_inventory": manifest["raw_inventory"]})
        assert preprocess == manifest["preprocess_sha256"] == result["preprocess_sha256"]
        assert detail["class_counts"] == manifest["class_counts"]
        assert set(detail["shape_probes"]) == set(splits)
        for split, ids in splits.items():
            assert len(ids) == sum(manifest["class_counts"][split])
            probe = detail["shape_probes"][split]
            expected_shape = config["dataset"]["input_shape"]
            assert probe["shape"][-len(expected_shape):] == expected_shape
            assert probe["dtype"] == "float32" and probe["finite"]
        verify_groups(dataset, config, manifest, splits)
        print(f"{dataset}: split files, fingerprints, counts and recorded tensor shapes verified")


if __name__ == "__main__":
    main()
