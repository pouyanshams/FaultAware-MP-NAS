"""Phase 2 dataset factory. No downloads or implicit real training."""

import importlib
import os
from pathlib import Path


def build_dataset_bundle(config, *, raw_root=None, manifest_root=None, processed_root=None):
    name = config['dataset']['name']
    if name == 'speech_commands':
        raise NotImplementedError('Speech Commands V2 pending original download; no substitution')
    raw_root = raw_root or os.environ.get('TINYFAULT_DATA_ROOT')
    if raw_root is None:
        raise NotImplementedError('Dataset loading deferred until an explicit raw_root or TINYFAULT_DATA_ROOT is supplied')
    root = Path(raw_root).expanduser().resolve()
    repo = Path(__file__).resolve().parents[3]
    if root == repo or repo in root.parents:
        raise ValueError('Raw datasets must remain outside the repository')
    if not root.is_dir():
        raise FileNotFoundError(root)
    for dest in (manifest_root, processed_root):
        if dest and (Path(dest).resolve()==root or root in Path(dest).resolve().parents):
            raise ValueError('Generated artifacts must not be written into raw data')
    module = {'cifar10':'cifar10','toycar':'toycar','uci_har':'har','mitbih':'mitbih'}.get(name)
    if module is None:
        raise NotImplementedError(f'{name} pending implementation')
    from ..config import validate_config
    validate_config(config)
    return importlib.import_module(f'{__name__}.{module}').build(config,root,manifest_root,processed_root)
