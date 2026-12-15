"""Isolated recipe amendments. Only training and validation are available to this CPU pilot."""
from pathlib import Path
import copy
import json
import math
import platform
import sys
import time
import traceback

import torch
from torch.utils.data import DataLoader

from tinyfault.config import config_hash, validate_config
from tinyfault.datasets.common import file_hash
from tinyfault.datasets.frozen import build_frozen_bundle
from tinyfault.integer.validation import evaluate_validation
from tinyfault.qat.training import qat_components
from tinyfault.training.checkpoint import save_checkpoint
from tinyfault.training.optim import build_loss, build_optimizer, build_scheduler
from tinyfault.training.sampler import ResumableBatchSampler
from tinyfault.utils.precision import configure_fp32, fp32_context, require_fp32_model
from tinyfault.utils.seeds import seed_everything, capture_rng

ROOT = Path('results/week2-amendments-20261214')
PROD = Path('results/week2-qat-production-20261211')
VERSIONS = {
    'M1-Q1-lr-v1': ('M1', 8, .0001),
    'M1-Q2-lr-v1': ('M1', 4, .0001),
    'M3-Q1-lr-v1': ('M3', 8, .000001),
    'M5-Q1-lr-v1': ('M5', 8, .000001),
}


def read(path):
    return json.loads(Path(path).read_text())


def put(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def recipe(version):
    m, bits, lr = VERSIONS[version]
    if m == 'M1':
        original = read('results/week2-remediation-20261214/gate.json')['config']
        original['qat']['weight_bits'] = bits
    else:
        original = json.loads(read(PROD / 'production' / m / 'Q1/seed-0/result.json')['metadata_json'])['config']
    validate_config(original)
    if original['qat'] != dict(weight_bits=bits, activation_bits=8, weight_overrides={}, activation_overrides={}):
        raise ValueError('Frozen width mismatch')
    c = copy.deepcopy(original)
    c['training']['optimizer']['lr'] = lr
    return dict(version=version, protocol='amended-week2', original_hash=config_hash(original),
                diff={'training.optimizer.lr': [original['training']['optimizer']['lr'], lr]},
                config=c, config_hash=config_hash(c))


def checked_recipe(path):
    spec = read(path)
    if spec != recipe(spec['version']):
        raise ValueError('Unregistered recipe change')
    return spec


def snapshot(folder, run, model, opt, scheduler, sampler, generator, label):
    path = folder / (label + '.pt')
    if path.exists():
        raise FileExistsError(path)
    save_checkpoint(path, dict(identity=run['identity'], config=run['recipe']['config'],
        state=dict(global_step=run['steps'], phase=label), model=model.state_dict(),
        optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), sampler=sampler.state_dict(),
        loader_rng=generator.get_state(), rng=capture_rng(), diagnostic=True))
    item = dict(path=str(path), sha256=file_hash(path))
    run['snapshots'].append(item)
    return item


def main(spec_path, seed, epochs, dest):
    if not __debug__ or not 1 <= epochs <= 3 or seed not in range(5):
        raise ValueError('Use one bounded diagnostic, 1-3 epochs')
    spec = checked_recipe(spec_path)
    cfg = spec['config']
    m = cfg['model']['id']
    origins = read(PROD / 'provenance/initializer-inventory.json')['runs']
    origin, = (r for r in origins if (r['model'], r['seed']) == (m, seed))
    if m == 'M1' and seed != 0:
        raise ValueError('M1 readiness uses seed 0')
    source = Path('results/week2-m1-d6-readiness/m1-cpu-input/fp32-best.pt' if m == 'M1' else origin['source'])
    assert file_hash(source) == origin['fp32_best_sha256']
    assert platform.python_version() == '3.12.12' and torch.__version__ == '2.10.0'
    configure_fp32()
    torch.set_num_threads(2 if m == 'M1' else 1)
    dest.mkdir(exist_ok=False)
    start = time.monotonic()
    run = dict(identity=dict(version=spec['version'], run_id=dest.name, model=m, seed=seed,
                   initial_fp32_sha256=file_hash(source), recipe_sha256=file_hash(spec_path),
                   config_hash=spec['config_hash'], code_sha256=file_hash(Path(__file__))),
               recipe=spec, steps=0, validation=[], snapshots=[], held_out=0, purpose='bounded CPU pilot',
               max_epochs=epochs, python=platform.python_version(), torch=torch.__version__, device='cpu')
    put(dest/'launch.json',run)
    try:
        bundle = build_frozen_bundle(cfg, raw_root=Path('../tinyfault-datasets'), processed_root=ROOT/'features')
        seed_everything(seed)
        parts = qat_components(cfg, bundle, seed=seed, checkpoint=source, checkpoint_sha256=file_hash(source))
        model = parts.model
        tr = cfg['training']
        opt = build_optimizer(model,cfg)
        scheduler = build_scheduler(opt,cfg)
        loss_fn = build_loss(cfg,parts.class_counts)
        sampler = ResumableBatchSampler(len(bundle.train),tr['batch_size'],seed)
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(bundle.train,batch_sampler=sampler,num_workers=0,generator=generator)
        layers = {n:model.network.get_submodule(n) for n in model.affine_input_sites}
        initial = {n:l.affine.weight.detach().clone() for n,l in layers.items()}
        def telemetry():
            data={}
            for n,l in layers.items():
                q=l.weight_quantizer
                w=l.affine.weight.detach()
                ratio=w.abs().flatten(1)/(q.scale[:,None]*q.qmax)
                data[n]=dict(weight_l2=float(w.norm()),drift=float((w-initial[n]).norm()),
                             max_relative=float(ratio.max()),outside=int((ratio>1).sum()),
                             scale_min=float(q.scale.min()),scale_max=float(q.scale.max()))
            return data
        run.update(initial=telemetry(),split_sha256=bundle.split_sha256, preprocess_sha256=bundle.preprocess_sha256)
        last_save = time.monotonic()
        with (dest/'steps.jsonl').open('x') as stream:
            for epoch in range(1,epochs+1):
                model.train()
                order = iter(sampler)
                for x,y in loader:
                    batch = next(order)
                    opt.zero_grad(set_to_none=True)
                    with fp32_context('cpu'):
                        loss=loss_fn(model(x),x if m=='M3' else y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                    grads={n:float(l.affine.weight.grad.double().norm()) for n,l in layers.items()}
                    norm=math.sqrt(sum(g*g for g in grads.values()))
                    if not math.isfinite(norm):
                        raise FloatingPointError('Nonfinite gradient')
                    opt.step()
                    require_fp32_model(model)
                    sampler.commit()
                    run['steps']+=1
                    step=run['steps']
                    record=dict(step=step,epoch=epoch,loss=loss.item(),gradient=norm,lr=opt.param_groups[0]['lr'],
                                batch_sha256=config_hash(batch),layer_gradients=grads)
                    if step<=16 or step%100==0:
                        record['weights']=telemetry()
                        record['observer_scales']={n:q.scale.item() for n,q in model.activation_quantizers.items()}
                        print(step,record['loss'],norm,flush=True)
                    stream.write(json.dumps(record,allow_nan=False)+'\n')
                    stream.flush()
                    if step==16 or time.monotonic()-last_save > 300:
                        snapshot(dest,run,model,opt,scheduler,sampler,generator,f'step-{step}')
                        last_save=time.monotonic()
                pre=telemetry()
                model.refresh_weight_clipping(epoch)
                model.eval()
                ckpt=snapshot(dest,run,model,opt,scheduler,sampler,generator,f'epoch-{epoch}')
                metrics=evaluate_validation(cfg,bundle,model)
                val=dict(epoch=epoch,metrics=metrics,checkpoint=ckpt,before_refresh=pre,after_refresh=telemetry(),
                         seconds=time.monotonic()-start)
                run['validation'].append(val)
                put(dest/f'epoch-{epoch}.json',val)
                print(epoch,metrics,flush=True)
                if metrics['certification']['status']!='certified' or (m=='M1' and metrics['integer_metric']<=.15):
                    run['status']='safety_stop'
                    break
                scheduler.step()
                sampler.next_epoch()
            else:
                run['status']='pilot_complete'
        assert set(bundle.datasets)=={'train','validation'}
    except BaseException:
        run.update(status='error',detail=traceback.format_exc())
        raise
    finally:
        run.update(elapsed=time.monotonic()-start)
        put(dest/'receipt.json',run)
        with (dest/'SHA256SUMS.txt').open('x') as f:
            for p in sorted(dest.iterdir()):
                if p.is_file() and p.name!='SHA256SUMS.txt':
                    print(file_hash(p),p,sep='  ',file=f)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        for name in VERSIONS:
            put(ROOT/'recipes'/(name+'.json'),recipe(name))
    else:
        main(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
