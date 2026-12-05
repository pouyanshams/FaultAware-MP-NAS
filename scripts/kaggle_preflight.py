"""Kaggle verification only. Exact pins; no full scientific training/downloads."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from _bootstrap import ROOT
from kaggle_transfer import verify, digest

MODELS = {'M1':'m1_resnet8','M2':'m2_dscnn','M3':'m3_autoencoder','M4':'m4_har_cnn','M5':'m5_mitbih_cnn'}
CRITERIA = ['source_integrity','dependencies','hardware','fp32_policy',
            *[f'{m}_synthetic_cuda' for m in MODELS],
            *[f'{m}_real_data' for m in ('M1','M3','M4','M5')],
            'tests','checkpoint_roundtrip','separate_process_resume','cross_session_restore',
            'working_storage','evidence_export']


def probe(model, config, x, y, device='cuda', class_counts=None):
    import torch
    from tinyfault.utils.precision import fp32_context, require_fp32_model
    from tinyfault.training.optim import build_loss
    if x.dtype != torch.float32 or x.device.type != device:
        raise ValueError(f'Expected actual {device} FP32 inputs')
    require_fp32_model(model); model.train(); model.zero_grad(set_to_none=True)
    target = x if config['model']['id']=='M3' else y
    if target is not x and (target.dtype != torch.int64 or target.device.type != device):
        raise ValueError('Classification labels must be int64 on the selected device')
    with fp32_context(device):
        output = model(x); loss = build_loss(config, class_counts).to(device)(output, target)
    width = 640 if config['model']['id']=='M3' else config['model']['output_features']
    assert tuple(output.shape)==(len(x),width) and output.dtype==loss.dtype==torch.float32
    assert output.device.type==device and torch.isfinite(output).all() and torch.isfinite(loss)
    loss.backward()
    if device=='cuda': torch.cuda.synchronize()
    for p in model.parameters():
        assert p.device.type==device and p.dtype==torch.float32 and torch.isfinite(p).all()
        assert p.grad is not None and p.grad.device.type==device and p.grad.dtype==torch.float32 and torch.isfinite(p.grad).all()
    return {'status':'PASS','device':device,'input_shape':list(x.shape),'output_shape':list(output.shape),
            'loss':float(loss.detach()),'dtype':'float32','finite_gradients':True,'optimizer_updates':0}


def dataset_validation(mid, raw_root, output, device='cuda'):
    import torch
    from tinyfault.config import load_config
    from tinyfault.datasets import build_dataset_bundle
    from tinyfault.models import build_model
    reference = json.loads((ROOT/'kaggle/dataset-reference.json').read_text())[mid]
    config = load_config(ROOT/f'configs/{MODELS[mid]}.yaml')
    # Factory never downloads, never writes raw inputs and retains all frozen leakage checks.
    output.mkdir(parents=True, exist_ok=False)
    bundle = build_dataset_bundle(config, raw_root=raw_root, manifest_root=output/'manifests')
    comparisons = {}
    for name, info in reference['files'].items():
        generated = output/'manifests'/name
        comparisons[name] = generated.stat().st_size==info['bytes'] and digest(generated)==info['sha256']
    result = {'status':'FAIL','model':mid,'device':device,'manifest_files_exact':comparisons,
              'split_sha256':bundle.split_sha256,'preprocess_sha256':bundle.preprocess_sha256,
              'counts':{s:len(ids) for s,ids in bundle.manifest['splits'].items()},
              'class_counts':bundle.manifest['class_counts'],'source':'actual training split only'}
    (output/'dataset-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not all(comparisons.values()):
        raise ValueError('Mac dataset manifest mismatch; retain evidence, verify original files/archives/versions; do not alter splits')
    pairs = [bundle.train[i] for i in range(4)]
    x = torch.stack([p[0] for p in pairs]).to(device)
    y = torch.stack([p[1] for p in pairs]).to(device)
    assert tuple(x.shape)==(4,*config['dataset']['input_shape'])
    if mid!='M3': assert ((y>=0)&(y<config['model']['output_features'])).all()
    result['probe'] = probe(build_model(config).to(device),config,x,y,device,
                            bundle.class_counts if mid=='M5' else None)
    result['status']='PASS'
    (output/'dataset-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def dependencies():
    from colab_preflight import pinned_versions
    assert platform.system()=='Linux' and platform.machine()=='x86_64'
    assert platform.python_version()=='3.12.12',platform.python_version()
    versions = pinned_versions()
    for name in ('scipy','librosa','soundfile','wfdb'):
        expected = next(line.split('==')[1] for line in (ROOT/'requirements/data-phase2.txt').read_text().splitlines() if line.startswith(name+'=='))
        actual = importlib.metadata.version(name); assert actual==expected,(name,actual,expected)
        versions[name]=actual
    return versions


def run(args):
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=args.existing_output)
    prior = out/'kaggle-preflight.json'
    if prior.exists() and json.loads(prior.read_text())!={'status':'NOT RUN'}:
        raise FileExistsError('Refusing to overwrite previous preflight evidence')
    report = {'status':'NOT RUN','criteria':{k:'NOT RUN' for k in CRITERIA},'models':{},'datasets':{},
              'platform':'kaggle','started_utc':datetime.now(timezone.utc).isoformat(),
              'phase2':'OPEN: Speech Commands V2 pipeline pending','full_training':'NOT RUN'}
    def write(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    def save():
        write('kaggle-preflight.json',report)
        with (out/'kaggle-preflight.log').open('a') as f: f.write(json.dumps(report['criteria'])+'\n')
    def stage(key,fn):
        try:
            value=fn();report['criteria'][key]='PASS';save();return value
        except Exception as exc:
            report['criteria'][key]='FAIL';report.setdefault('errors',{})[key]=repr(exc);save();raise
    for name in ('source-integrity.json','checkpoint-roundtrip.json','resume-comparison.json'):
        if not (out/name).exists():write(name,{'status':'NOT RUN'})
    for name in ('dependency-inventory.txt','hardware-inventory.txt','kaggle-preflight.log'):
        (out/name).touch(exist_ok=True)
    save()
    try:
        def source():
            manifest=json.loads((ROOT/'source-manifest.json').read_text());v=verify(ROOT,manifest)
            os.environ['TINYFAULT_GIT_SHA']=manifest['git_sha'];os.environ['TINYFAULT_GIT_DIRTY']=str(manifest['git_dirty']).lower()
            write('source-integrity.json',v);return v
        report['source']=stage('source_integrity',source)
        def storage():
            assert Path('/kaggle/working/tinyfault') in out.parents
            probe_file=out/'process-persistence.txt'
            with probe_file.open('x') as f: f.write('tinyfault');f.flush();os.fsync(f.fileno())
            subprocess.run([sys.executable,'-c','import pathlib,sys;assert pathlib.Path(sys.argv[1]).read_text()=="tinyfault"',str(probe_file)],check=True)
            return {'separate_process_read':'PASS','saved_version_persistence':'NOT RUN'}
        report['storage']=stage('working_storage',storage)
        def install():
            for cmd in ([sys.executable,'-m','pip','check'],[sys.executable,'-m','pip','freeze','--all']):
                proc=subprocess.run(cmd,text=True,capture_output=True)
                with (out/'dependency-inventory.txt').open('a') as f:
                    f.write('COMMAND '+json.dumps(cmd)+'\n'+proc.stdout+proc.stderr+'\nEXIT_CODE '+str(proc.returncode)+'\n')
                assert proc.returncode==0
            versions=dependencies()
            import torch
            assert torch.__version__.split('+')[0]=='2.10.0' and torch.version.cuda=='12.6'
            return versions
        report['packages']=stage('dependencies',install)
        import torch
        from tinyfault.config import load_config, verify_sources
        from tinyfault.models import build_model
        from tinyfault.utils.precision import configure_fp32
        from tinyfault.utils.seeds import seed_everything
        from tinyfault.utils.provenance import environment_info, code_info
        def hardware():
            cmd=['nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total','--format=csv,noheader,nounits']
            proc=subprocess.run(cmd,text=True,capture_output=True)
            with (out/'hardware-inventory.txt').open('a') as f:f.write('COMMAND '+json.dumps(cmd)+'\n'+proc.stdout+proc.stderr+'\nEXIT_CODE '+str(proc.returncode)+'\n')
            assert proc.returncode==0
            rows=list(csv.reader(proc.stdout.strip().splitlines()))
            assert len(rows)==2 and all('Tesla T4' in row[1] for row in rows),rows
            assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1')
            assert torch.cuda.is_available() and torch.cuda.device_count()==1
            assert torch.cuda.get_device_capability(0)==(7,5) and 'Tesla T4' in torch.cuda.get_device_name(0)
            return {'physical_gpus':rows,'selected_physical_gpu':os.environ['CUDA_VISIBLE_DEVICES'],
                    'visible_devices':1,'capability':[7,5],'free_total_bytes':list(torch.cuda.mem_get_info()),
                    'cuda_available':torch.cuda.is_available(),'python':platform.python_version(),
                    'torch':torch.__version__,'torch_cuda_runtime':torch.version.cuda}
        report['hardware']=stage('hardware',hardware)
        def policy():
            assert os.environ.get('PYTHONHASHSEED')=='0' and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
            configure_fp32();verify_sources(ROOT);seed_everything(0)
            assert torch.get_default_dtype()==torch.float32 and torch.get_float32_matmul_precision()=='highest'
            assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
            assert not torch.is_autocast_enabled('cuda') and not torch.backends.cudnn.benchmark
            assert torch.backends.cudnn.deterministic and torch.are_deterministic_algorithms_enabled()
            return {'fp32':True,'amp':False,'autocast':False,'tf32':False,'deterministic':True}
        report['policy']=stage('fp32_policy',policy)
        report['environment']=environment_info();report['provenance']=code_info(ROOT)
        m1=None
        for mid,name in MODELS.items():
            try:
                def check():
                    config=load_config(ROOT/f'configs/{name}.yaml');model=build_model(config).cuda()
                    x=torch.randn(4,*config['dataset']['input_shape'],device='cuda')
                    y=None if mid=='M3' else torch.arange(4,device='cuda')%config['model']['output_features']
                    return probe(model,config,x,y,class_counts=[1]*5 if mid=='M5' else None),model,config,x
                value,model,config,x=stage(mid+'_synthetic_cuda',check);report['models'][mid]=value
                if mid=='M1':m1=(model,config,x)
            except Exception: pass
        roots=json.loads(args.dataset_roots.read_text())
        for mid in ('M1','M3','M4','M5'):
            if roots.get(mid) is None:
                report['datasets'][mid]={'status':'NOT RUN','reason':'Dataset not attached/configured; no download or substitution'};continue
            try:report['datasets'][mid]=stage(mid+'_real_data',lambda:dataset_validation(mid,Path(roots[mid]),out/'datasets'/mid))
            except Exception:pass
        if m1 is not None:
            try:
                from colab_preflight import roundtrip
                value=stage('checkpoint_roundtrip',lambda:roundtrip(*m1,out/'checkpoint-roundtrip'))
                write('checkpoint-roundtrip.json',value)
            except Exception as exc:write('checkpoint-roundtrip.json',{'status':'FAIL','error':repr(exc)})
        if report['criteria']['M1_real_data']=='PASS':
            try:
                from kaggle_diagnostic import run_diagnostic, launch, compare
                value=stage('separate_process_resume',lambda:run_diagnostic(Path(roots['M1']),out/'diagnostic'))
                write('resume-comparison.json',value)
                if args.resume_tree:
                    def previous():
                        from kaggle_export import restore_saved_run
                        assert Path('/kaggle/input') in args.resume_tree.resolve().parents
                        copied=out/'imported';restore_saved_run(args.resume_tree,copied)
                        paused=copied/'diagnostic/portable-paused'
                        ckpt,=(paused/'checkpoints').glob('*/last.pt')
                        launch(Path(roots['M1']),paused,'cuda',resume=ckpt,log=out/'cross-session-resume.log')
                        result=compare(copied/'diagnostic/baseline',paused)
                        assert result['status']=='PASS'
                        write('cross-session-resume.json',result);return result
                    report['cross_session']=stage('cross_session_restore',previous)
            except Exception:pass
        def tests():
            code=('import json,sys,unittest;sys.path.insert(0,"tests");'
                  'r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"));'
                  'v={"tests":r.testsRun,"failures":len(r.failures),"errors":len(r.errors),"skips":len(r.skipped)};'
                  'open(sys.argv[1],"w").write(json.dumps(v,indent=2));sys.exit(0 if r.wasSuccessful() and not r.skipped else 2)')
            cmd=[sys.executable,'-c',code,str(out/'test-summary.json')]
            with (out/'test-output.txt').open('x') as f:
                proc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                f.write('\nEXIT_CODE '+str(proc.returncode)+'\n')
            assert proc.returncode==0
            return json.loads((out/'test-summary.json').read_text())
        report['tests']=stage('tests',tests)
    except Exception as exc:report['fatal_error']=repr(exc)
    finally:
        if report['criteria']['source_integrity']=='FAIL':
            write('source-integrity.json',{'status':'FAIL','error':report.get('errors',{}).get('source_integrity')})
        statuses=list(report['criteria'].values())
        report['status']='FAIL' if 'FAIL' in statuses or 'fatal_error' in report else 'INCOMPLETE'
        report['finished_utc']=datetime.now(timezone.utc).isoformat();save()
    return 2 if report['status']=='FAIL' else 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset-roots',type=Path,required=True)
    p.add_argument('--resume-tree',type=Path)
    p.add_argument('--existing-output',action='store_true')
    raise SystemExit(run(p.parse_args()))
