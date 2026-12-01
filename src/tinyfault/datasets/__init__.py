"""Dataset extension point. Real dataset loaders belong to Phase 2."""


def build_dataset_bundle(config):
    raise NotImplementedError(
        f"{config['dataset']['name']} loader is deferred to Phase 2; no download or synthetic substitution was performed"
    )
