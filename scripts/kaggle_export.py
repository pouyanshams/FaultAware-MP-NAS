"""Export bounded verification artifacts; working storage is not durable by itself."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

from kaggle_transfer import digest


def safe_path(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or rel.as_posix() != name:
        raise ValueError(f'Unsafe artifact path: {name}')
    path = root / name
    if path.is_symlink() or root not in path.resolve().parents:
        raise ValueError(f'Artifact symlink/path escape: {name}')
    return path


def export_run(root):
    root = Path(root).resolve()
    paths = sorted(p for p in root.rglob('*') if p.is_file() and p.relative_to(root).parts[0] != 'exports')
    files = {}
    for path in paths:
        name = path.relative_to(root).as_posix(); safe_path(root, name)
        files[name] = {'sha256': digest(path), 'bytes': path.stat().st_size}
    needed = sum(v['bytes'] for v in files.values()) + len(files)*4096 + 16*1024**2
    if shutil.disk_usage(root).free < needed:
        raise OSError('Insufficient space to export; original evidence retained')
    dest = root/'exports'; dest.mkdir(exist_ok=False)
    index = {'files': files, 'scope': 'verification artifacts only; no raw data or environment',
             'persistence': 'Must save a Kaggle output version or download; not durable merely by writing working/'}
    (dest/'files.json').write_text(json.dumps(index, indent=2)+'\n')
    archive = dest/'kaggle-evidence.tar.gz'
    with archive.open('xb') as f, tarfile.open(fileobj=f, mode='w:gz') as tar:
        for path in paths:
            name = path.relative_to(root).as_posix()
            if digest(path) != files[name]['sha256']:
                raise ValueError(f'Artifact changed during export: {name}')
            tar.add(path, arcname=name, recursive=False)
        tar.add(dest/'files.json', arcname='export-files.json', recursive=False)
    with tarfile.open(archive, 'r:gz') as tar:
        for name, info in files.items():
            stream = tar.extractfile(name); h = hashlib.sha256(); count = 0
            for block in iter(lambda: stream.read(1024**2), b''):
                count += len(block); h.update(block)
            if count != info['bytes'] or h.hexdigest() != info['sha256']:
                raise ValueError(f'Export verification failed: {name}')
    result = {'status': 'PASS', 'file_count': len(files), 'bytes': archive.stat().st_size,
              'sha256': digest(archive), 'archive': str(archive)}
    (dest/'export-verification.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def restore_saved_run(source, destination):
    """Use only your own trusted previous Kaggle output, never a third-party pickle."""
    source = Path(source).resolve(); destination = Path(destination).resolve()
    index = json.loads((source/'exports/files.json').read_text())
    if not index.get('files'):
        raise ValueError('Empty exported artifact index')
    for name, info in index['files'].items():
        path = safe_path(source, name)
        if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
            raise ValueError(f'Saved artifact mismatch: {name}')
    if destination.exists():
        raise FileExistsError('Refusing to overwrite an existing restored run')
    parent = destination.parent
    while not parent.exists(): parent = parent.parent
    if shutil.disk_usage(parent).free < sum(v['bytes'] for v in index['files'].values()) + 16*1024**2:
        raise OSError('Insufficient space to restore output')
    destination.mkdir(parents=True, exist_ok=False)
    for name, info in index['files'].items():
        src = safe_path(source, name); dst = safe_path(destination, name)
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
        if digest(dst) != info['sha256']:
            raise ValueError(f'Restored artifact mismatch: {name}')
    return {'status': 'PASS', 'files': len(index['files']), 'destination': str(destination)}
