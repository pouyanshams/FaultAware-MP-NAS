"""Safe YAML loading and an explicit scientific configuration contract."""

import copy
import hashlib
import json
from pathlib import Path

import yaml

from .utils.io import canonical_json

SPLIT_SEED = 20261121
SEED_PROTOCOLS = {"five": (0, 1, 2, 3, 4), "three": (0, 1, 2)}
SCIENTIFIC_KEYS = ("protocol_version", "dataset", "model", "training", "evaluation")


class ConfigurationError(ValueError):
    pass


class UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    pairs = loader.construct_pairs(node, deep=deep)
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigurationError(f"Duplicate YAML key: {key}")
        result[key] = value
    return result


UniqueLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def read_yaml(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ConfigurationError(f"Config inheritance cycle at {path}")
    seen.add(path)
    value = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    if not isinstance(value, dict):
        raise ConfigurationError("YAML root must be a mapping")
    parent = value.pop("extends", None)
    if parent is not None:
        value = _merge(read_yaml(path.parent / parent, seen), value)
    return value


def scientific_hash(config):
    value = {key: config[key] for key in SCIENTIFIC_KEYS}
    value["split_seed"] = config["reproducibility"]["split_seed"]
    if "qat" in config:
        value["qat"] = config["qat"]
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def config_hash(config):
    return hashlib.sha256(canonical_json(config).encode()).hexdigest()


def validate_config(config, check_contract=True):
    if config.get("protocol_version") == "week2-qat-v1":
        from .qat.config import validate_qat_config

        return validate_qat_config(config)
    required = set(SCIENTIFIC_KEYS) | {
        "reproducibility",
        "precision",
        "runtime",
        "checkpoint",
        "tracking",
    }
    if set(config) != required:
        raise ConfigurationError(
            f"Expected sections {sorted(required)}; got {sorted(config)}"
        )
    if config["precision"] != {
        "dtype": "float32",
        "amp": False,
        "autocast": False,
        "tf32": False,
    }:
        raise ConfigurationError(
            "Only strict FP32 with AMP/autocast/TF32 disabled is allowed"
        )
    r = config["reproducibility"]
    if r != {
        "split_seed": SPLIT_SEED,
        "training_seeds": [0, 1, 2, 3, 4],
        "reduced_training_seeds": [0, 1, 2],
        "deterministic": True,
    }:
        raise ConfigurationError(
            "Split seed and seed protocols are fixed by the agreed specifications"
        )
    if config["runtime"]["num_workers"] != 0:
        raise ConfigurationError(
            "Exact mid-epoch resume currently requires num_workers=0 (no worker prefetch)"
        )
    if config["runtime"]["device"] not in ("cpu", "cuda", "mps"):
        raise ConfigurationError("Device must be cpu, cuda, or mps")
    if config["checkpoint"] != {
        "interval_seconds": 600,
        "save_best": True,
        "save_last": True,
        "safe_boundary": "after_optimizer_step",
    }:
        raise ConfigurationError(
            "Production checkpoint cadence must remain 600 seconds"
        )
    if config["tracking"] != {"format": "parquet", "ddof": 1}:
        raise ConfigurationError(
            "Parquet and sample variance/std (ddof=1) are required"
        )
    if check_contract:
        contract = json.loads(
            Path(__file__).with_name("spec_contract.json").read_text()
        )
        expected = contract["models"].get(config["model"]["id"])
        if scientific_hash(config) != expected:
            raise ConfigurationError(
                "Architecture/preprocessing/training contract changed. Create an explicitly reviewed protocol revision; do not silently edit the lock."
            )
    return config


def load_config(path):
    config = read_yaml(path)
    if "qat" in config and "fp32_training" not in config:
        from .qat.config import resolve_qat_config

        return resolve_qat_config(config)
    return validate_config(config)


def verify_sources(repo_root):
    contract = json.loads(Path(__file__).with_name("spec_contract.json").read_text())
    for name, expected in contract["sources"].items():
        path = Path(repo_root) / "docs" / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ConfigurationError(
                f"Source document changed or is missing: {name}; resolve the specification revision explicitly"
            )


def selected_seeds(name="five", seed=None):
    if name not in SEED_PROTOCOLS:
        raise ConfigurationError(f"Unknown seed protocol: {name}")
    allowed = SEED_PROTOCOLS[name]
    if seed is not None and (type(seed) is not int or seed not in allowed):
        raise ConfigurationError(
            f"Seed {seed} is outside the {name}-seed protocol {allowed}"
        )
    return (seed,) if seed is not None else allowed
