"""Validated factory for all five frozen FP32 reference architectures."""


def build_model(config):
    from ..config import validate_config
    from ..utils.precision import configure_fp32, require_fp32_model
    from .reference import ResNet8, DSCNN, AutoEncoder, TimeCNN, initialize
    validate_config(config)
    if "qat" in config:
        raise ValueError("Build QAT models from the original FP32 config and checkpoint")
    configure_fp32()
    cls={'M1':ResNet8,'M2':DSCNN,'M3':AutoEncoder,'M4':TimeCNN,'M5':TimeCNN}[config['model']['id']]
    model=initialize(cls(config['model']))
    require_fp32_model(model)
    return model
