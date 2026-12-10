"""Validate raw data and deterministic Phase 2 pipelines; never train/download."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import hashlib
from collections import Counter

from _bootstrap import ROOT
import numpy as np
import torch
from tinyfault.config import load_config, verify_sources
from tinyfault.datasets import build_dataset_bundle
from tinyfault.datasets.common import file_hash, write_dataset_manifest
from tinyfault.utils.io import write_json

MODELS = ('m1_resnet8','m2_dscnn','m3_autoencoder','m4_har_cnn','m5_mitbih_cnn')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root',required=True,type=Path)
    p.add_argument('--manifest-root',type=Path,default=ROOT/'manifests/phase2')
    p.add_argument('--output',type=Path,default=ROOT/'results/phase2/validation.json')
    p.add_argument('--all-audio-features',action='store_true')
    p.add_argument('--models', nargs='+', choices=MODELS, default=[m for m in MODELS if m != 'm2_dscnn'])
    args=p.parse_args()
    verify_sources(ROOT)
    if args.manifest_root.resolve().is_relative_to(args.raw_root.resolve()):
        p.error('--manifest-root must remain outside the raw dataset root')
    torch.set_num_threads(1)
    report={'phase2':'OPEN','speech_commands_v2':'NOT VALIDATED IN THIS INVOCATION','datasets':{},
            'packages':{n:importlib.metadata.version(n) for n in ('torch','numpy','scipy','librosa','soundfile','wfdb')}}
    for model in args.models:
        started=time.monotonic(); cfg=load_config(ROOT/f'configs/{model}.yaml')
        print('Validating',model,flush=True)
        bundle=build_dataset_bundle(cfg,raw_root=args.raw_root)
        name=cfg['dataset']['name']; result={'status':'PASS','sample_counts':{},'tensor_checks':{},
            'split_sha256':bundle.split_sha256,'preprocess_sha256':bundle.preprocess_sha256,
            'class_counts':bundle.manifest['class_counts'],'details':bundle.manifest['details']}
        if name == 'speech_commands':
            details = bundle.manifest['details']
            reference = json.loads((ROOT / 'kaggle/manifests/speech_commands_v2-manifest.json').read_text())
            word_counts = Counter()
            for counts in details['official_word_counts'].values():
                word_counts.update(counts)
            if word_counts != reference['class_counts']:
                raise ValueError('Extracted Speech Commands word counts differ from the official v0.02 inventory')
        for split,ds in bundle.datasets.items():
            result['sample_counts'][split]=len(bundle.manifest['splits'][split])
            for index in sorted({0,len(ds)//2,len(ds)-1}):
                x,y=ds[index]
                expected=cfg['dataset']['input_shape']
                assert x.dtype==torch.float32 and torch.isfinite(x).all()
                assert list(x.shape[-len(expected):])==expected,(name,split,x.shape)
                if name!='toycar' or split!='train':
                    assert y.dtype==torch.long
                else:
                    assert torch.equal(x,y)
            result['tensor_checks'][split]={'dtype':'float32','input_shape':list(x.shape),'items_checked':3}
        contents = {}
        if name in ('toycar', 'speech_commands'):
            raw_hashes = {v['path']:v['sha256'] for v in bundle.manifest['raw_inventory']}
            contents = {s:Counter(raw_hashes[i] for i in ids if i in raw_hashes)
                        for s,ids in bundle.manifest['splits'].items()}
        else:
            for split,ds in bundle.datasets.items():
                assert np.isfinite(ds.x).all()
                contents[split] = Counter(hashlib.sha256(ds.x[i].tobytes()).hexdigest() for i in ds.indices)
        result['content_duplicates'] = {
            'within_split_excess':{s:sum(c.values())-len(c) for s,c in contents.items()},
            'cross_split_distinct_contents':{f'{a}/{b}':len(contents[a].keys() & contents[b].keys())
                for a,b in (('train','validation'),('train','test'),('validation','test'))},
            'policy':'Report only; no official sample removed or reassigned'}
        if name == 'mitbih':
            from tinyfault.training.optim import build_loss
            weights=build_loss(cfg,bundle.class_counts).weight.numpy()
            np.testing.assert_allclose(weights,bundle.manifest['details']['class_weights_train_only'],rtol=1e-6)
            result['training_only_class_weights_verified']=True
        if name=='toycar' and args.all_audio_features:
            from tinyfault.datasets.toycar import features
            count=0
            for split,ids in bundle.manifest['splits'].items():
                for clip in ids:
                    x=features(args.raw_root/'ToyCar'/clip)
                    assert len(x)==bundle.manifest['details']['clip_window_counts'][clip]
                    count+=1
                    if count%500==0:print('ToyCar feature clips checked:',count,flush=True)
            result['all_clip_features_checked']=count
        result['seconds']=time.monotonic()-started
        write_dataset_manifest(bundle.manifest, args.manifest_root)
        result['manifest_sha256'] = {
            path.name: file_hash(path) for path in sorted((args.manifest_root / name).glob('*.json'))
        }
        report['datasets'][name]=result
        if name == 'speech_commands':
            report['speech_commands_v2'] = 'PASS'
        if len(report['datasets']) == len(MODELS):
            report['phase2'] = 'PASS'
        write_json(args.output,report)
        print(name,result['sample_counts'],result['class_counts'],flush=True)
    print(args.output)


if __name__=='__main__':
    main()
