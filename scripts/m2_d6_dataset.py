"""Read-only raw dataset identity checks for the frozen D6 validation scope."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time

from _bootstrap import ROOT
from tinyfault.config import config_hash, load_config
from tinyfault.datasets.common import file_hash, fingerprint
from tinyfault.datasets.frozen import _published_manifest
from tinyfault.datasets.speech_commands import find_extracted_root, read_official_split
from tinyfault.utils.io import canonical_json


MANIFEST = "manifests/week1/speech_commands/manifest.json.gz"


def verify_raw(config, supplied_root, manifest):
    """Hash all D6 WAV/list inputs, without decoding or reading held-out audio."""
    start = time.perf_counter()
    if config["model"]["id"] != "M2" or config["dataset"]["version"] != "v0.02":
        raise ValueError("D6 requires the frozen M2 Speech Commands v0.02 corpus")
    dataset = config["dataset"]
    recipe = dataset["split"]
    lists = [recipe["validation_list"], recipe["test_list"]]
    root = find_extracted_root(Path(supplied_root).expanduser().resolve(), lists).resolve()
    inventory = {row["path"]: row.get("sha256") for row in manifest["raw_inventory"]}
    if len(inventory) != len(manifest["raw_inventory"]):
        raise ValueError("Duplicate raw inventory paths")
    speech = {name for name in inventory
              if name.endswith(".wav") and not name.startswith("_background_noise_/")}
    details = manifest["details"]
    selected = {split: set(ids).difference(details["silence"][split])
                for split, ids in manifest["splits"].items()}
    required = set(lists) | selected["validation"] | set(details["background_files"]["validation"])

    def verify(name):
        relative = Path(name)
        path = root / relative
        expected = inventory.get(name)
        if (relative.is_absolute() or relative.as_posix() != name or ".." in relative.parts
                or not path.resolve().is_relative_to(root)
                or not re.fullmatch(r"[0-9a-f]{64}", expected or "")):
            raise ValueError(f"Invalid published D6 input receipt: {name}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing required D6 raw file: {path}")
        if file_hash(path) != expected:
            raise ValueError(f"D6 raw file SHA-256 differs: {path}")
        return name, expected

    with ThreadPoolExecutor(max_workers=4) as workers:
        hashes = dict(workers.map(verify, sorted(required)))
    validation, test = (read_official_split(root / name, speech) for name in lists)
    official = {"train": speech - (validation | test), "validation": validation, "test": test}
    if validation & test or {key: len(value) for key, value in official.items()} != details["official_speech_counts"]:
        raise ValueError("Official Speech Commands split lists do not produce the published disjoint splits")
    if any(not ids <= official[split] for split, ids in selected.items()):
        raise ValueError("A selected frozen speech ID violates its official split")
    return {
        "dataset": dataset["name"], "version": dataset["version"], "resolved_mount": str(root),
        "config_sha256": config_hash(config), "split_sha256": manifest["split_sha256"],
        "preprocess_sha256": manifest["preprocess_sha256"], "manifest_file_sha256": file_hash(ROOT / MANIFEST),
        "validation_ids_sha256": fingerprint(manifest["splits"]["validation"]),
        "validation_examples": len(manifest["splits"]["validation"]),
        "verified_raw_files": hashes, "official_counts": details["official_speech_counts"],
        "held_out_wavs_opened": 0, "verification_seconds": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = _published_manifest(ROOT, config, MANIFEST)
    print(canonical_json(verify_raw(config, args.data_root, manifest)))


if __name__ == "__main__":
    main()
