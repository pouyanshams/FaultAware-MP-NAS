"""Architecture extension point. Reference networks belong to Phase 3."""


def build_model(config):
    raise NotImplementedError(
        f"{config['model']['name']} architecture is deferred to Phase 3; no substitute reference model was instantiated"
    )
