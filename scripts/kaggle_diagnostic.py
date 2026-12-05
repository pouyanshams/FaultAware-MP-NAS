"""Four-step M1 diagnostic on real training data; never a scientific run."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from _bootstrap import ROOT
from kaggle_transfer import digest


def worker(raw_root, output, device, resume=None, stop=None):
    import torch
    from torch.utils.data import Subset
    from types import SimpleNamespace
    from tinyfault.config import load_config, verify_sources
    from tinyfault.datasets import build_dataset_bundle
    from tinyfault.datasets.common import ArrayDataset, fingerprint
    from tinyfault.models import build_model
    from tinyfault.training.engine import TrainingSession, Components
    from tinyfault.training.reference import evaluator
    from tinyfault.utils.precision import configure_fp32
    from tinyfault.utils.seeds import seed_everything
    verify_sources(ROOT); configure_fp32(); seed_everything(0); torch.set_num_threads(1)
    config = load_config(ROOT/'configs/m1_resnet8.yaml')
    bundle = build_dataset_bundle(config, raw_root=raw_root)
    ds = bundle.train
    # Training-only diagnostic evaluation, clearly excluded from scientific aggregation.
    evaluate_ds = ArrayDataset(ds.x, ds.y, ds.indices[:16], ds.stats, augment=False)
    evaluate = evaluator(config, SimpleNamespace(datasets={'validation': evaluate_ds, 'test': evaluate_ds}))
    model = build_model(config)
    components = Components(model, Subset(ds, list(range(512))), evaluate,
        fingerprint({'parent_split': bundle.split_sha256, 'diagnostic_ids': bundle.manifest['splits']['train'][:512]}),
        bundle.preprocess_sha256)
    session = TrainingSession(config, components, repo_root=ROOT, output_root=output, seed=0,
        device=device, resume=resume, is_synthetic=False, diagnostic_epochs=1)
    result = session.run(stop_after_steps=stop)
    filename = 'resumed-result.json' if resume else 'worker-result.json'
    (output/filename).write_text(json.dumps({'checkpoint': str(session.last_path), 'record': result}, indent=2)+'\n')
    return session.last_path


def trace(root):
    path, = (root/'logs').glob('*/events.jsonl')
    return [{k:v for k,v in row.items() if k not in ('run_id','timestamp_utc')}
            for row in map(json.loads, path.read_text().splitlines()) if row['event'] in ('step','epoch')]


def compare(baseline, resumed):
    import torch
    from colab_preflight import equal
    from tinyfault.training.checkpoint import load_checkpoint
    from tinyfault.tracking.parquet import ParquetTracker
    from tinyfault.evaluation.aggregate import aggregate_records
    a = load_checkpoint(next((baseline/'checkpoints').glob('*/last.pt')))
    b = load_checkpoint(next((resumed/'checkpoints').glob('*/last.pt')))
    checks = {k: bool(equal(a[k], b[k])) for k in ('model','optimizer','scheduler','sampler','rng','identity')}
    checks['position_and_metrics'] = all(equal(a['state'][k], b['state'][k]) for k in a['state'] if k != 'train_seconds')
    checks['loss_and_metric_traces'] = trace(baseline) == trace(resumed)
    private_equal = equal(a['loader_rng'], b['loader_rng'])
    gen = torch.Generator().set_state(a['loader_rng']); torch.empty((), dtype=torch.int64).random_(generator=gen)
    known_draw = equal(gen.get_state(), b['loader_rng'])
    for root in (baseline, resumed):
        path = root/'results/experiments.parquet'
        assert path.read_bytes()[:4] == b'PAR1'
        rows = ParquetTracker(path).read()
        assert len(rows) == 1 and rows[0]['status'] == 'complete'
        assert json.loads(rows[0]['metadata_json'])['identity']['diagnostic'] is True
        assert aggregate_records(rows) == []
    checks['parquet_and_scientific_exclusion'] = True
    streams = {k: bool(equal(a['rng'][k], b['rng'][k])) for k in a['rng']}
    return {'status': 'PASS' if all(checks.values()) and (private_equal or known_draw) else 'FAIL',
            'device': a['identity']['device'], 'checks': checks, 'rng_streams': streams,
            'global_step': b['state']['global_step'], 'epoch': b['state']['epoch'],
            'private_loader_rng': {'exact': 'PASS' if private_equal else 'FAIL', 'known_one_extra_draw': bool(known_draw)},
            'scope': 'four optimizer updates on 512 actual training images; diagnostic, not benchmark'}


def launch(raw_root, output, device, *, resume=None, stop=None, log):
    cmd = [sys.executable, str(Path(__file__).resolve()), '--raw-root', str(raw_root),
           '--worker', str(output), '--device', device]
    if resume: cmd += ['--resume', str(resume)]
    if stop: cmd += ['--stop', str(stop)]
    with Path(log).open('x') as stream:
        stream.write('COMMAND '+json.dumps(cmd)+'\n'); stream.flush()
        process = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        stream.write('\nEXIT_CODE '+str(process.returncode)+'\n')
    if process.returncode: raise RuntimeError(f'Diagnostic subprocess failed: {log}')
    return next((output/'checkpoints').glob('*/last.pt'))


def run_diagnostic(raw_root, out, device='cuda'):
    from tinyfault.training.checkpoint import load_checkpoint
    out.mkdir(parents=True, exist_ok=False)
    launch(raw_root, out/'baseline', device, log=out/'baseline.log')
    paused = launch(raw_root, out/'resumed', device, stop=2, log=out/'paused.log')
    value = load_checkpoint(paused)
    assert value['state']['status'] == 'paused' and value['state']['global_step'] == 2
    assert value['sampler']['cursor'] == 2
    # Preserve a complete, portable paused tree for an optional future-session restore.
    shutil.copytree(out/'resumed', out/'portable-paused')
    before = digest(paused)
    launch(raw_root, out/'resumed', device, resume=paused, log=out/'resumed.log')
    result = compare(out/'baseline', out/'resumed')
    result['paused_checkpoint_preserved'] = digest(next((out/'portable-paused/checkpoints').glob('*/last.pt'))) == before
    result['separate_process_resume'] = True
    (out/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    if result['status'] != 'PASS' or not result['paused_checkpoint_preserved']:
        raise RuntimeError('Resume comparison failed; see retained comparison.json')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root', type=Path, required=True)
    p.add_argument('--worker', type=Path, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop', type=int, choices=(2,))
    args = p.parse_args()
    worker(args.raw_root, args.worker, args.device, args.resume, args.stop)
