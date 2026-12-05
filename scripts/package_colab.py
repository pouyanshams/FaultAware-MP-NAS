"""Package only current source; never reads or packages datasets/checkpoints/results."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from source_transfer import source_files, verify_source
ROOT = Path(__file__).resolve().parents[1]


def storage_plan(paths, output):
    size = sum(p.stat().st_size for p in paths)
    # Conservative uncompressed tar+gzip overhead, separate manifest and 16 MiB reserve.
    estimate = size + len(paths) * 4096 + 65536 + 16 * 1024**2
    probe = output.parent.resolve()
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    return {'file_count': len(paths), 'source_bytes': size, 'available_bytes': free,
            'required_bytes': estimate, 'temporary_copy_bytes': 0,
            'sufficient_space': free >= estimate, 'dataset_bytes': 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plan', action='store_true', help='Print sizes only; write nothing')
    args = p.parse_args()
    paths = source_files(ROOT)
    plan = storage_plan(paths, args.output)
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan:
        return 0 if plan['sufficient_space'] else 2
    if not plan['sufficient_space']:
        raise OSError('Insufficient space; no files created. Use manual Drive transfer or another volume.')
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite an existing transfer/evidence directory')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT).strip()),
        'git_status': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True),
        'git_branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip(),
        'files': {p.relative_to(ROOT).as_posix(): {'bytes': p.stat().st_size,
                  'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}, 'storage_plan': plan}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest_bytes = (json.dumps(manifest, indent=2) + '\n').encode()
    (args.output / 'source-manifest.json').write_bytes(manifest_bytes)
    archive_path = args.output / 'tinyfault-source.tar.gz'
    # Stream to the final, exclusively created file; no full temporary archive or raw data copy.
    with archive_path.open('xb') as f, tarfile.open(fileobj=f, mode='w:gz') as archive:
        for path in paths:
            data = path.read_bytes(); name = path.relative_to(ROOT).as_posix()
            if hashlib.sha256(data).hexdigest() != manifest['files'][name]['sha256']:
                raise RuntimeError(f'Source changed during packaging: {name}')
            info = tarfile.TarInfo('tinyfault/' + name); info.size = len(data); info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
        info = tarfile.TarInfo('tinyfault/source-manifest.json'); info.size = len(manifest_bytes)
        archive.addfile(info, io.BytesIO(manifest_bytes))
    verified = verify_source(ROOT, manifest)
    checks = {'tinyfault-source.tar.gz': hashlib.sha256(archive_path.read_bytes()).hexdigest()}
    (args.output / 'archive-checksums.json').write_text(json.dumps(checks, indent=2) + '\n')
    (args.output / 'package-verification.json').write_text(json.dumps(verified, indent=2) + '\n')
    print(archive_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
