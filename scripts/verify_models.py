"""Measured architecture counts and FP32 backward checks, never optimizer updates."""
import argparse
from pathlib import Path
from _bootstrap import ROOT
import torch
from torch.utils.data import DataLoader
from tinyfault.config import load_config, verify_sources
from tinyfault.models import build_model
from tinyfault.models.verify import measure
from tinyfault.training.optim import build_loss
from tinyfault.utils.seeds import seed_everything
from tinyfault.utils.io import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results/phase3/model-verification.json')
    args=parser.parse_args();torch.set_num_threads(1);verify_sources(ROOT)
    report={}
    for path in sorted((ROOT/'configs').glob('m*.yaml')):
        c=load_config(path); mid=c['model']['id'];seed_everything(0); model=build_model(c)
        measured=measure(model,c['dataset']['input_shape'])
        for key,expected in (('folded_parameters','expected_folded_params'),('macs','expected_macs'),('trainable_parameters','expected_trainable_params')):
            assert measured[key]==c['model'][expected],(mid,key,measured[key],c['model'][expected])
        counts=[1]*5 if mid=='M5' else None
        if args.raw_root and mid!='M2':
            from tinyfault.datasets import build_dataset_bundle
            bundle=build_dataset_bundle(c,raw_root=args.raw_root)
            x,y=next(iter(DataLoader(bundle.train,batch_size=4,shuffle=False,generator=torch.Generator().manual_seed(0))))
            counts=bundle.class_counts if mid=='M5' else None
            measured['dataset_compatibility']='PASS: real training batch (4 samples/windows)'
            measured['split_sha256']=bundle.split_sha256
        else:
            x=torch.randn(4,*c['dataset']['input_shape']); y=torch.arange(4)%c['model'].get('output_features',1)
            measured['dataset_compatibility']='synthetic input only; dataset pending' if mid=='M2' else 'NOT RUN'
        target=x if mid=='M3' else y
        model.train(); pred=model(x);loss=build_loss(c,counts)(pred,target);loss.backward()
        assert pred.dtype==loss.dtype==torch.float32 and torch.isfinite(loss)
        assert all(p.grad is not None and p.grad.dtype==torch.float32 and torch.isfinite(p.grad).all() for p in model.parameters())
        measured['forward_backward']='PASS';measured['probe_loss']=float(loss.detach())
        measured['expected_folded_parameters']=c['model']['expected_folded_params']; measured['expected_macs']=c['model']['expected_macs']
        report[mid]=measured;write_json(args.output,report)
        print(mid,measured['folded_parameters'],measured['macs'],measured['dataset_compatibility'],flush=True)


if __name__=='__main__':main()
