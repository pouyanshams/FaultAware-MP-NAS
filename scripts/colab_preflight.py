"""Colab-only bounded CUDA diagnostics. No optimizer updates or dataset downloads."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from source_transfer import verify_source

CRITERIA = ['source_integrity', 'dependency_installation', 'nvidia_t4', 'cuda_available',
            'frozen_torch', 'fp32_policy', 'M1', 'M2', 'M3', 'M4', 'M5',
            'real_cifar10', 'checkpoint_roundtrip', 'evidence_persistence']


def equal(a, b):
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def pinned_versions():
    pins = {'pip': '25.3'}
    for filename in ('cloud-cu126.txt', 'core.txt', 'constraints.txt'):
        for line in (ROOT / 'requirements' / filename).read_text().splitlines():
            if '==' in line and not line.startswith('#'):
                name, version = line.strip().split('==')
                pins[name] = version
    actual = {name: importlib.metadata.version(name) for name in pins}
    for name in pins:
        if actual[name].split('+')[0] != pins[name]:
            raise RuntimeError(f'Pin mismatch: {name}: {actual[name]} != {pins[name]}')
    return actual


def probe(model, config, x, y):
    import torch
    from tinyfault.training.optim import build_loss
    from tinyfault.utils.precision import fp32_context, require_fp32_model
    model.train(); model.zero_grad(set_to_none=True); require_fp32_model(model)
    if x.dtype != torch.float32 or x.device.type != 'cuda':
        raise ValueError('Inputs must be CUDA FP32')
    target = x if config['model']['id'] == 'M3' else y
    if target is not x and (target.dtype != torch.int64 or target.device.type != 'cuda'):
        raise ValueError('Classification labels must be CUDA int64')
    with fp32_context('cuda'):
        output = model(x)
        loss = build_loss(config, [1]*5 if config['model']['id'] == 'M5' else None).cuda()(output, target)
    width = 640 if config['model']['id'] == 'M3' else config['model']['output_features']
    assert output.shape == (len(x), width)
    assert output.device.type == 'cuda' and output.dtype == loss.dtype == torch.float32
    assert torch.isfinite(output).all() and torch.isfinite(loss)
    loss.backward(); torch.cuda.synchronize()
    for p in model.parameters():
        assert p.device.type == 'cuda' and p.dtype == torch.float32 and torch.isfinite(p).all()
        assert p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
    return {'status': 'PASS', 'input_shape': list(x.shape), 'output_shape': list(output.shape),
            'input_dtype': str(x.dtype), 'output_dtype': str(output.dtype), 'device': str(output.device),
            'loss': float(loss.detach()), 'finite_gradients': True, 'optimizer_updates': 0}


def roundtrip(model, config, x, checkpoint_dir):
    import random
    import numpy as np
    import torch
    from tinyfault.models import build_model
    from tinyfault.training.optim import build_optimizer, build_scheduler
    from tinyfault.training.checkpoint import save_checkpoint, load_checkpoint
    from tinyfault.training.sampler import ResumableBatchSampler
    from tinyfault.utils.provenance import code_info
    from tinyfault.utils.seeds import capture_rng, restore_rng
    optimizer = build_optimizer(model, config); scheduler = build_scheduler(optimizer, config)
    state = {'epoch': 0, 'global_step': 0, 'best_metric': None, 'best_epoch': None,
             'train_seconds': 0.0, 'status': 'paused', 'test_metric': None}
    provenance = code_info(ROOT)
    identity = {'diagnostic': True, 'device': 'cuda', 'seed': 0, **provenance}
    payload = {'run_id': 'cuda-preflight-' + uuid.uuid4().hex, 'identity': identity, 'config': config,
        'git_sha': provenance['git_sha'], 'state': state, 'model': model.state_dict(),
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'sampler': ResumableBatchSampler(4, 2, 0).state_dict(),
        'loader_rng': torch.Generator().manual_seed(0).get_state(), 'rng': capture_rng()}
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    path = checkpoint_dir / 'diagnostic.pt'
    save_checkpoint(path, payload)  # Existing version-1 serializer; CUDA tensors saved as CUDA.
    saved = load_checkpoint(path)  # Existing loader maps to CPU.
    restored = build_model(config).cuda(); restored.load_state_dict(saved['model'])
    opt = build_optimizer(restored, config); opt.load_state_dict(saved['optimizer'])
    sched = build_scheduler(opt, config); sched.load_state_dict(saved['scheduler'])
    sampler = ResumableBatchSampler(4, 2, 0); sampler.load_state_dict(saved['sampler'])
    loader_rng = torch.Generator(); loader_rng.set_state(saved['loader_rng'])
    checks = {'model': equal(model.state_dict(), restored.state_dict()),
        'optimizer': equal(optimizer.state_dict(), opt.state_dict()),
        'scheduler': equal(scheduler.state_dict(), sched.state_dict()),
        'training_position': equal(state, saved['state']), 'sampler': equal(payload['sampler'], sampler.state_dict()),
        'loader_rng': equal(payload['loader_rng'], loader_rng.get_state()),
        'config': equal(config, saved['config']), 'provenance': equal(identity, saved['identity'])}
    assert saved['rng']['torch_cuda'], 'Empty CUDA RNG is not CUDA verification'
    restore_rng(saved['rng']); after = capture_rng()
    for key in after:
        checks['rng_' + key] = bool(equal(after[key], saved['rng'][key]))
    def draws():
        return (random.random(), np.random.rand(4), torch.rand(4), torch.rand(4, device='cuda'))
    expected = draws(); restore_rng(saved['rng']); actual = draws()
    checks['rng_next_draws'] = bool(equal(expected, actual))
    checks['cuda_parameter_placement'] = all(p.device.type == 'cuda' for p in restored.parameters())
    checks['finite_parameters'] = all(torch.isfinite(p).all().item() for p in restored.parameters())
    model.eval(); restored.eval()
    with torch.no_grad():
        checks['output'] = torch.equal(model(x), restored(x))
    if not all(checks.values()):
        raise RuntimeError(f'Checkpoint mismatch: {checks}')
    return {'status': 'PASS', 'checks': checks, 'checkpoint': str(path), 'checkpoint_version': saved['checkpoint_version'],
            'optimizer_note': 'Initial state/parameter groups checked; no optimizer step or momentum creation',
            'scope': 'serializer/device/RNG round trip, not a CUDA training-resume experiment'}


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.existing_output)
    prior = out / 'cuda-preflight.json'
    if prior.exists():
        if not (args.existing_output and json.loads(prior.read_text()) == {'status': 'NOT RUN'}):
            raise FileExistsError('Refusing to overwrite previous preflight evidence')
    report = {'started_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'NOT RUN', 'criteria': {k: 'NOT RUN' for k in CRITERIA}, 'models': {},
              'phase2': 'OPEN: Speech Commands V2 pending', 'full_training': 'NOT RUN'}
    def write(name, value):
        path = out / name
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    def save():
        write('cuda-preflight.json', report)
        with (out / 'cuda-preflight.log').open('a') as log:
            log.write(datetime.now(timezone.utc).isoformat() + ' ' + json.dumps(report['criteria']) + '\n')
    def stage(key, fn):
        try:
            value = fn(); report['criteria'][key] = 'PASS'; save(); return value
        except Exception as exc:
            report['criteria'][key] = 'FAIL'; report.setdefault('errors', {})[key] = repr(exc); save(); raise
    # Create independent evidence placeholders before imports/hardware probing can fail.
    for name in ('source-integrity.json', 'checkpoint-roundtrip.json'):
        if not (out / name).exists(): write(name, {'status': 'NOT RUN'})
    for name in ('dependency-inventory.txt', 'hardware-inventory.txt', 'cuda-preflight.log'):
        (out / name).touch(exist_ok=True)
    save()
    try:
        def integrity():
            manifest = json.loads((ROOT / 'source-manifest.json').read_text())
            value = verify_source(ROOT, manifest)
            os.environ['TINYFAULT_GIT_SHA'] = manifest['git_sha']
            os.environ['TINYFAULT_GIT_DIRTY'] = str(manifest['git_dirty']).lower()
            write('source-integrity.json', value); return value
        stage('source_integrity', integrity)
        def persistent():
            drive = Path('/content/drive')
            required = drive / 'MyDrive/TinyFault/evidence/phase4'
            if not os.path.ismount(drive) or required not in out.parents:
                raise RuntimeError('Evidence must be under mounted Drive MyDrive/TinyFault/evidence/phase4/<unique run>')
            sentinel = out / 'persistence-probe.txt'; token = uuid.uuid4().hex
            with sentinel.open('w') as stream:
                stream.write(token); stream.flush(); os.fsync(stream.fileno())
            subprocess.run([sys.executable, '-c', 'from pathlib import Path; import sys; assert Path(sys.argv[1]).read_text()==sys.argv[2]', str(sentinel), token], check=True)
            return {'write_fsync_separate_process_read': 'PASS', 'drive_mounted': True}
        report['persistence'] = stage('evidence_persistence', persistent)
        def dependencies():
            assert platform.python_version() == '3.12.12', platform.python_version()
            assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
            pip = subprocess.run([sys.executable, '-m', 'pip', 'check'], text=True, capture_output=True)
            freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze', '--all'], text=True, capture_output=True)
            with (out / 'dependency-inventory.txt').open('a') as stream:
                stream.write('PYTHON '+sys.version+'\nPIP CHECK\n'+pip.stdout+pip.stderr+'\nFREEZE\n'+freeze.stdout+freeze.stderr)
            assert pip.returncode == freeze.returncode == 0
            return pinned_versions()
        report['packages'] = stage('dependency_installation', dependencies)
        import torch
        from tinyfault.config import load_config, verify_sources
        from tinyfault.models import build_model
        from tinyfault.utils.precision import configure_fp32
        from tinyfault.utils.provenance import environment_info, code_info
        from tinyfault.utils.seeds import seed_everything
        def hardware():
            proc = subprocess.run(['nvidia-smi'], text=True, capture_output=True)
            (out / 'hardware-inventory.txt').write_text(proc.stdout+proc.stderr)
            assert proc.returncode == 0
            available = torch.cuda.is_available()
            report['criteria']['cuda_available'] = 'PASS' if available else 'FAIL'
            assert available, 'CUDA unavailable'
            name = torch.cuda.get_device_name(0)
            assert name == 'Tesla T4' or name == 'NVIDIA Tesla T4', name
            assert torch.cuda.get_device_capability(0) == (7, 5)
            return {'name': name, 'vram_bytes': torch.cuda.get_device_properties(0).total_memory,
                    'free_total_bytes': list(torch.cuda.mem_get_info(0)), 'capability': [7, 5], 'nvidia_smi': proc.stdout}
        report['hardware'] = stage('nvidia_t4', hardware)
        report['criteria']['cuda_available'] = 'PASS'
        def torch_version():
            assert torch.__version__.split('+')[0] == '2.10.0' and torch.version.cuda == '12.6'
            return {'torch': torch.__version__, 'cuda_build': torch.version.cuda}
        report['torch'] = stage('frozen_torch', torch_version)
        def policy():
            assert os.environ.get('PYTHONHASHSEED') == '0'
            assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            configure_fp32(); verify_sources(ROOT); seed_everything(0)
            flags = {'dtype': str(torch.get_default_dtype()), 'matmul_precision': torch.get_float32_matmul_precision(),
                'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32,
                'autocast': torch.is_autocast_enabled('cuda'), 'deterministic': torch.are_deterministic_algorithms_enabled(),
                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'PYTHONHASHSEED': os.environ['PYTHONHASHSEED'],
                'CUBLAS_WORKSPACE_CONFIG': os.environ['CUBLAS_WORKSPACE_CONFIG']}
            assert flags['dtype'] == 'torch.float32' and flags['matmul_precision'] == 'highest'
            assert not flags['tf32_matmul'] and not flags['tf32_cudnn'] and not flags['autocast'] and flags['deterministic']
            assert not flags['cudnn_benchmark'] and flags['cudnn_deterministic']
            return flags
        report['policy'] = stage('fp32_policy', policy)
        report['environment'] = environment_info(); report['provenance'] = code_info(ROOT)
        m1 = None
        for path in sorted((ROOT / 'configs').glob('m*.yaml')):
            config = load_config(path); mid = config['model']['id']
            try:
                def model_probe():
                    model = build_model(config).cuda()
                    x = torch.randn(4, *config['dataset']['input_shape'], device='cuda', dtype=torch.float32)
                    y = None if mid == 'M3' else torch.arange(4, device='cuda') % config['model']['output_features']
                    value = probe(model, config, x, y); value['source'] = 'synthetic shape probe'
                    if mid == 'M1': return value, model, config, x
                    return value, None, None, None
                value, model, c, x = stage(mid, model_probe); report['models'][mid] = value
                if mid == 'M1': m1 = (model, c, x)
                save()
            except Exception:
                continue  # Preserve earlier successes and attempt the other independent models.
        try:
            folder = args.raw_root / 'cifar-10-batches-py' if args.raw_root else None
            if folder is not None and folder.is_dir():
                def real_batch():
                    from tinyfault.datasets import build_dataset_bundle
                    config = load_config(ROOT / 'configs/m1_resnet8.yaml')
                    bundle = build_dataset_bundle(config, raw_root=args.raw_root)
                    pairs = [bundle.train[i] for i in range(4)]
                    x = torch.stack([a for a, _ in pairs]).cuda(); y = torch.stack([b for _, b in pairs]).cuda()
                    assert tuple(x.shape) == (4, 3, 32, 32) and tuple(y.shape) == (4,)
                    assert ((y >= 0) & (y < 10)).all()
                    result = probe(build_model(config).cuda(), config, x, y)
                    result['split_sha256'] = bundle.split_sha256; result['source'] = 'actual training samples, official checksum validated'
                    return result
                report['real_cifar10'] = stage('real_cifar10', real_batch)
            else:
                report['real_cifar10'] = {'status': 'NOT RUN', 'reason': 'CIFAR-10 not transferred; no download or synthetic substitution'}
                save()
        except Exception:
            pass
        if m1 is not None:
            try:
                result = stage('checkpoint_roundtrip', lambda: roundtrip(*m1, args.checkpoint_dir or (out / 'checkpoint')))
                write('checkpoint-roundtrip.json', result)
            except Exception as exc:
                write('checkpoint-roundtrip.json', {'status': 'FAIL', 'error': repr(exc)})
    except Exception as exc:
        report['fatal_error'] = repr(exc)
    finally:
        source = report['criteria']['source_integrity']
        if source == 'FAIL': write('source-integrity.json', {'status': 'FAIL', 'error': report.get('errors', {}).get('source_integrity')})
        statuses = list(report['criteria'].values())
        report['status'] = 'FAIL' if 'FAIL' in statuses or 'fatal_error' in report else ('PASS' if all(s == 'PASS' for s in statuses) else 'INCOMPLETE')
        report['finished_utc'] = datetime.now(timezone.utc).isoformat(); save()
        print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'PASS' else 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path)
    parser.add_argument('--checkpoint-dir', type=Path)
    parser.add_argument('--existing-output', action='store_true', help='Use notebook-created unique evidence directory')
    raise SystemExit(run(parser.parse_args()))
