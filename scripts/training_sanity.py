"""Bounded Phase 4 diagnostics on training data only, never benchmark runs."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import ROOT
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, Subset
from tinyfault.config import load_config, verify_sources
from tinyfault.datasets import build_dataset_bundle
from tinyfault.datasets.common import fingerprint
from tinyfault.models import build_model
from tinyfault.training.optim import build_loss, build_optimizer
from tinyfault.training.engine import TrainingSession, Components
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.training.reference import evaluator
from tinyfault.utils.precision import configure_fp32, fp32_context
from tinyfault.utils.seeds import seed_everything
from tinyfault.utils.io import write_json
from tinyfault.utils.provenance import environment_info, code_info

FILES=('m1_resnet8','m2_dscnn','m3_autoencoder','m4_har_cnn','m5_mitbih_cnn')


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def overfit(c,bundle,out):
    seed_everything(0); model=build_model(c);model.train()
    for m in model.modules():
        if isinstance(m,nn.Dropout):m.p=0.0
    n=8 if c['model']['id']=='M3' else 16
    if bundle is None:
        x=torch.randn(n,*c['dataset']['input_shape']); y=torch.arange(n)%12
        indices=list(range(n));sample_ids=['synthetic/'+str(i) for i in indices]
    else:
        ds=bundle.train
        if hasattr(ds,'augment'):ds.augment=False
        indices=np.linspace(0,len(ds)-1,n,dtype=int).tolist()
        pairs=[ds[i] for i in indices];x=torch.stack([p[0] for p in pairs]);y=torch.stack([p[1] for p in pairs])
        if c['model']['id']=='M3':
            sample_ids=[]
            for i in indices:
                clip=int(np.searchsorted(ds.ends,i,side='right'))
                sample_ids.append(ds.ids[clip]+'/window/'+str(i-(int(ds.ends[clip-1]) if clip else 0)))
        else:sample_ids=[bundle.manifest['splits']['train'][i] for i in indices]
    if c['model']['id']=='M3':y=x
    loss_fn=build_loss(c,bundle.class_counts if c['model']['id']=='M5' else None)
    optimizer=build_optimizer(model,c); before=copy.deepcopy(model.state_dict())
    variance=float(x.double().var(0,unbiased=False).mean()) if c['model']['id']=='M3' else None
    threshold=variance*0.01 if variance is not None else 1e-3
    trace=[]; initial=None; gradient_finite=True;start=time.monotonic()
    # Fixed-batch diagnostic has no completed dataset epochs: keep the frozen optimizer LR;
    # do not reinterpret 2000 optimizer updates as the scientific epoch schedule.
    for step in range(2001):
        optimizer.zero_grad(set_to_none=True)
        with fp32_context('cpu'):loss=loss_fn(model(x),y)
        value=float(loss.detach());trace.append(value)
        if initial is None:initial=value
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite overfit loss')
        if value<threshold or step==2000:break
        loss.backward()
        for p in model.parameters():
            if p.grad is None or p.grad.dtype!=torch.float32 or not torch.isfinite(p.grad).all():
                gradient_finite=False;raise FloatingPointError('Invalid overfit gradient')
        optimizer.step()
        if step%100==0:print(c['model']['id'],'update',step+1,'loss',value,flush=True)
    result={'status':'PASS' if value<threshold else 'FAIL','model':c['model']['id'],
      'source':'synthetic' if bundle is None else 'training split only','sample_ids':sample_ids,
      'initial_loss':initial,'final_loss':value,'updates':step,'max_updates':2000,
      'threshold_exclusive':threshold,'feature_population_variance':variance,
      'gradient_finite':gradient_finite,'parameters_updated':any(not torch.equal(before[k],v) for k,v in model.state_dict().items() if k.endswith('weight')),
      'dropout_and_augmentation':'OFF per frozen overfit protocol','loss_trace':trace,
      'lr_schedule':'frozen initial LR, fixed batch/no epoch advancement','seconds':time.monotonic()-start}
    write_json(out/f"overfit-{c['model']['id']}.json",result)
    print(c['model']['id'],result['status'],initial,value,step,flush=True)
    return result


def worker(args):
    c=load_config(ROOT/'configs/m1_resnet8.yaml')
    bundle=build_dataset_bundle(c,raw_root=args.raw_root)
    seed_everything(args.seed); model=build_model(c)
    # 512 real train images = four unchanged M1 batches; evaluation uses train-only images.
    train=Subset(bundle.train,list(range(512)))
    from tinyfault.datasets.common import ArrayDataset
    ds=bundle.train
    eval_ds=ArrayDataset(ds.x,ds.y,ds.indices[:16],ds.stats,augment=False)
    from types import SimpleNamespace
    evaluate=evaluator(c,SimpleNamespace(datasets={'validation':eval_ds,'test':eval_ds}))
    components=Components(model,train,evaluate,
        fingerprint({'parent_split':bundle.split_sha256,'diagnostic_train_ids':bundle.manifest['splits']['train'][:512]}),
        bundle.preprocess_sha256)
    initial={k:v.clone() for k,v in model.state_dict().items()}
    session=TrainingSession(c,components,repo_root=ROOT,output_root=args.worker,seed=args.seed,
        device='cpu',resume=args.resume,is_synthetic=False,diagnostic_epochs=1)
    args.worker.mkdir(parents=True,exist_ok=True)
    if not args.resume:torch.save(initial,args.worker/'initial.pt')
    result=session.run(stop_after_steps=args.stop)
    write_json(args.worker/'worker-result.json',{'checkpoint':str(session.last_path),'result':result})


def run(args):
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    write_json(out/'environment.json',{'environment':environment_info(),'code':code_info(ROOT)})
    results={}
    for name in FILES:
        c=load_config(ROOT/f'configs/{name}.yaml')
        bundle=None if c['model']['id']=='M2' else build_dataset_bundle(c,raw_root=args.raw_root)
        results[c['model']['id']]=overfit(c,bundle,out)
    def command(name,seed=0,stop=None,resume=None):
        path=out/name;cmd=[sys.executable,str(Path(__file__).resolve()),'--raw-root',str(args.raw_root),
                         '--worker',str(path),'--seed',str(seed)]
        if stop:cmd+=['--stop',str(stop)]
        if resume:cmd+=['--resume',str(resume)]
        log=out/(name+('-resume' if resume else '')+'.log')
        with log.open('w') as f:process=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        assert process.returncode==0,log
        return Path(json.loads((path/'worker-result.json').read_text())['checkpoint'])
    a=command('baseline');b=command('repeat');different=command('different-seed',seed=1)
    paused=command('resumed',stop=2)
    paused_payload=load_checkpoint(paused)
    assert paused_payload['state']['status']=='paused' and paused_payload['state']['global_step']==2
    torch.save(paused_payload,out/'paused-snapshot.pt')
    final=command('resumed',resume=paused)
    pa,pb,pr=[load_checkpoint(p) for p in (a,b,final)]
    def compare(other):
        fields={k:bool(equal(pa[k],other[k])) for k in ('model','optimizer','scheduler','sampler','rng','loader_rng','identity')}
        states={k:bool(equal(pa['state'][k],other['state'][k])) for k in pa['state'] if k!='train_seconds'}
        streams={k:bool(equal(pa['rng'][k],other['rng'][k])) for k in pa['rng']}
        return {'fields':fields,'states':states,'rng_streams':streams}
    same=compare(pb);resumed=compare(pr)
    same['initial_parameters_equal']=equal(torch.load(out/'baseline/initial.pt',weights_only=True),torch.load(out/'repeat/initial.pt',weights_only=True))
    same['different_seed_initialization_differs']=not equal(torch.load(out/'baseline/initial.pt',weights_only=True),torch.load(out/'different-seed/initial.pt',weights_only=True))
    def traces(name):
        p=next((out/name/'logs').glob('*/events.jsonl'))
        return [{k:v for k,v in json.loads(line).items() if k not in ('run_id','timestamp_utc')}
                for line in p.read_text().splitlines() if json.loads(line)['event'] in ('step','epoch')]
    same['loss_and_metric_traces_equal']=traces('baseline')==traces('repeat')
    resumed['loss_and_metric_traces_equal']=traces('baseline')==traces('resumed')
    g=torch.Generator().set_state(pa['loader_rng']);torch.empty((),dtype=torch.int64).random_(generator=g)
    resumed['known_one_extra_loader_draw']=torch.equal(g.get_state(),pr['loader_rng'])
    from tinyfault.tracking.parquet import ParquetTracker
    from tinyfault.evaluation.aggregate import aggregate_records
    for name in ('baseline','repeat','different-seed','resumed'):
        assert aggregate_records(ParquetTracker(out/name/'results/experiments.parquet').read())==[]
    same['status']='PASS' if all(same['fields'].values()) and all(same['states'].values()) and all(same[k] for k in ('initial_parameters_equal','different_seed_initialization_differs','loss_and_metric_traces_equal')) else 'FAIL'
    resumed['status']='PASS' if all(v for k,v in resumed['fields'].items() if k!='loader_rng') and all(resumed['states'].values()) and resumed['loss_and_metric_traces_equal'] else 'FAIL'
    resumed['private_loader_rng_status']='PASS' if resumed['fields']['loader_rng'] else 'FAIL (known separately deferred discrepancy)'
    write_json(out/'determinism.json',same);write_json(out/'resume.json',resumed)
    write_json(out/'summary.json',{'overfit':{k:v['status'] for k,v in results.items()},'determinism':same['status'],
        'resume':resumed['status'],'private_loader_rng':resumed['private_loader_rng_status'],
        'cuda':'NOT RUN','phase2':'OPEN: M2 dataset pending','diagnostic_only':True})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--worker',type=Path);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--stop',type=int);p.add_argument('--resume',type=Path)
    args=p.parse_args();torch.set_num_threads(1);configure_fp32();verify_sources(ROOT)
    if args.worker:worker(args)
    elif args.output:run(args)
    else:p.error('--output is required for the parent diagnostic run')
