"""Standard-library source inventory; no dataset or result packaging."""
import hashlib
import json
from pathlib import Path, PurePosixPath

DIRECTORIES = {'src', 'configs', 'requirements', 'scripts', 'tests', 'colab'}
TOP_FILES = {'train.py', 'pyproject.toml', 'README.md', '.python-version', 'environment.yml'}
DOCS = {'week1-plan.md', 'phase0-spec-v1.md', 'specification-issues.md',
        'phase3-report.md', 'phase4-report.md', 'colab-preflight.md'}
SUFFIXES = {'.py', '.json', '.yaml', '.yml', '.txt', '.ipynb'}


def included(path):
    p = PurePosixPath(path)
    if p.is_absolute() or '..' in p.parts:
        return False
    if any(part.startswith('.') or part in {'__pycache__', 'results', 'checkpoints', 'data', 'logs'}
           or part.endswith('.egg-info') for part in p.parts):
        return str(p) == '.python-version'
    return (len(p.parts) == 1 and str(p) in TOP_FILES or
            len(p.parts) == 2 and p.parts[0] == 'docs' and p.name in DOCS or
            len(p.parts) > 1 and p.parts[0] in DIRECTORIES and p.suffix in SUFFIXES)


def source_files(root):
    root = Path(root).resolve()
    paths = [root / n for n in TOP_FILES if (root / n).is_file()]
    for directory in DIRECTORIES:
        paths += [p for p in (root / directory).rglob('*') if p.is_file() and included(p.relative_to(root).as_posix())]
    paths += [root / 'docs' / n for n in DOCS if (root / 'docs' / n).is_file()]
    paths = sorted(set(paths))
    for p in paths:
        if p.is_symlink() or root not in p.resolve().parents:
            raise ValueError(f'Source symlinks are not packaged: {p}')
    return paths


def verify_source(root, manifest):
    root = Path(root).resolve()
    if not manifest.get('files'):
        raise ValueError('Empty source manifest')
    for name, info in manifest['files'].items():
        if not included(name):
            raise ValueError(f'Excluded or unsafe manifest path: {name}')
        p = root / name
        if p.is_symlink() or root not in p.resolve().parents:
            raise ValueError(f'Unsafe source path: {name}')
        data = p.read_bytes()
        if len(data) != info['bytes'] or hashlib.sha256(data).hexdigest() != info['sha256']:
            raise ValueError(f'Source integrity mismatch: {name}')
    actual = {p.relative_to(root).as_posix() for p in source_files(root)}
    if actual != set(manifest['files']):
        raise ValueError('Unexpected/missing source files compared with manifest')
    return {'status': 'PASS', 'file_count': len(actual), 'git_sha': manifest['git_sha'],
            'git_dirty': manifest['git_dirty'], 'scope': 'all included source files; manifest excludes itself'}
