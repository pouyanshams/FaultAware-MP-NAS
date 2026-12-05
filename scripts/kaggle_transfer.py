"""Source-only Kaggle snapshots. No dataset downloads, copies, staging or commits."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from source_transfer import included as legacy_included, source_files as legacy_files
from package_colab import storage_plan

ROOT = Path(__file__).resolve().parents[1]
DOCS = {'kaggle-migration.md', 'kaggle-migration-report.md', 'phase2-report.md'}
ARCHIVE = 'tinyfault-kaggle-source.tar.gz'


def allowed(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or p.as_posix() != name:
        return False
    if legacy_included(name):
        return True
    if any(part.startswith('.') or part in {'results', 'checkpoints', '__pycache__', 'data', 'datasets'}
           or part.endswith('.egg-info') for part in p.parts):
        return False
    return (len(p.parts) > 1 and p.parts[0] == 'kaggle' and p.suffix in {'.ipynb', '.json'}
            or len(p.parts) == 2 and p.parts[0] == 'docs' and p.name in DOCS)


def inventory(root):
    root = Path(root).resolve()
    files = set(legacy_files(root))
    files.update(p for p in (root/'kaggle').rglob('*') if p.is_file() and allowed(p.relative_to(root).as_posix()))
    files.update(root/'docs'/n for n in DOCS if (root/'docs'/n).is_file())
    for p in files:
        if p.is_symlink() or root not in p.resolve().parents:
            raise ValueError(f'Source symlink: {p}')
    return sorted(files)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(root, manifest):
    root = Path(root).resolve()
    if not manifest.get('files'):
        raise ValueError('Empty manifest')
    for name, info in manifest['files'].items():
        if not allowed(name):
            raise ValueError(f'Unsafe or excluded source: {name}')
        p = root/name
        if p.is_symlink() or root not in p.resolve().parents:
            raise ValueError(f'Unsafe source path: {name}')
        if p.stat().st_size != info['bytes'] or digest(p) != info['sha256']:
            raise ValueError(f'Source mismatch: {name}')
    if {p.relative_to(root).as_posix() for p in inventory(root)} != set(manifest['files']):
        raise ValueError('Unexpected/missing included source files')
    return {'status': 'PASS', 'file_count': len(manifest['files']),
            'git_sha': manifest['git_sha'], 'git_dirty': manifest['git_dirty']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    paths = inventory(ROOT)
    plan = storage_plan(paths, args.output)
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan:
        return 0 if plan['sufficient_space'] else 2
    if not plan['sufficient_space']:
        raise OSError('Insufficient storage; no output created')
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing package')
    manifest = {
        'platform': 'kaggle', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True),
        'files': {p.relative_to(ROOT).as_posix(): {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in paths},
        'storage_plan': plan}
    manifest['git_dirty'] = bool(manifest['git_status'].strip())
    # Creating the directory may still fail with ENOSPC despite statvfs: keep existing files untouched.
    args.output.mkdir(parents=True, exist_ok=False)
    data = (json.dumps(manifest, indent=2)+'\n').encode()
    (args.output/'source-manifest.json').write_bytes(data)
    with (args.output/ARCHIVE).open('xb') as f, tarfile.open(fileobj=f, mode='w:gz') as tar:
        for p in paths:
            name = p.relative_to(ROOT).as_posix(); content = p.read_bytes()
            if hashlib.sha256(content).hexdigest() != manifest['files'][name]['sha256']:
                raise RuntimeError(f'Source changed while packaging: {name}')
            entry = tarfile.TarInfo('tinyfault/'+name); entry.size = len(content); entry.mode = 0o644
            tar.addfile(entry, io.BytesIO(content))
        entry = tarfile.TarInfo('tinyfault/source-manifest.json'); entry.size = len(data)
        tar.addfile(entry, io.BytesIO(data))
    result = verify(ROOT, manifest)
    (args.output/'archive-checksums.json').write_text(json.dumps({ARCHIVE: digest(args.output/ARCHIVE)}, indent=2)+'\n')
    (args.output/'package-verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(args.output/ARCHIVE)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
