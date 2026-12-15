"""Resolve Week 2 recipes while checking the original Week 1 contract."""

import copy

from .quantizers import ACTIVATION_RANGES, WEIGHT_WIDTHS


PROTOCOL = "week2-qat-v1"
EPOCHS = {"M1": 30, "M2": 10, "M3": 20, "M4": 20, "M5": 15}


def _quantization(settings):
    from ..config import ConfigurationError

    fields = {"weight_bits", "activation_bits", "weight_overrides", "activation_overrides"}
    if not isinstance(settings, dict) or settings.keys() - fields:
        raise ConfigurationError("QAT settings require weight_bits and activation_bits, with optional overrides")
    result = copy.deepcopy(settings)
    for kind, widths in (("weight", WEIGHT_WIDTHS), ("activation", ACTIVATION_RANGES)):
        default = result.get(f"{kind}_bits")
        overrides = result.setdefault(f"{kind}_overrides", {})
        if type(default) is not int or default not in widths:
            raise ConfigurationError(f"Invalid default QAT {kind} width")
        if not isinstance(overrides, dict) or any(
            not isinstance(site, str) or not site or type(bits) is not int or bits not in widths
            for site, bits in overrides.items()
        ):
            raise ConfigurationError(f"Invalid QAT {kind} overrides")
    return result


def _training(reference):
    training = copy.deepcopy(reference["training"])
    model = reference["model"]["id"]
    training["epochs"] = EPOCHS[model]
    training["optimizer"]["lr"] = 0.01 if model == "M1" else 0.0001
    if model != "M1":
        training["scheduler"] = {"name": "constant"}
    return training


def resolve_qat_config(config):
    from ..config import validate_config

    reference = {key: value for key, value in config.items() if key != "qat"}
    validate_config(reference)
    return {
        **reference,
        "protocol_version": PROTOCOL,
        "training": _training(reference),
        "qat": _quantization(config["qat"]),
        "fp32_training": copy.deepcopy(reference["training"]),
    }


def reference_config(config):
    reference = {
        key: value for key, value in config.items() if key not in ("qat", "fp32_training")
    }
    reference["protocol_version"] = "phase0-v1.0.0"
    reference["training"] = config["fp32_training"]
    return reference


def validate_qat_config(config):
    from ..config import ConfigurationError, validate_config

    if "fp32_training" not in config or "qat" not in config:
        raise ConfigurationError("QAT requires a resolved Week 1 reference config")
    reference = reference_config(config)
    validate_config(reference)
    if config.get("training") != _training(reference) or config["qat"] != _quantization(config["qat"]):
        raise ConfigurationError("Resolved Week 2 QAT configuration differs from the frozen recipe")
    return config
