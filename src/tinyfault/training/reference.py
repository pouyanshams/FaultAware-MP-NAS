"""Real dataset/model adapters and frozen metrics; no training on import."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .engine import Components
from ..models import build_model
from ..utils.precision import fp32_context, require_fp32_tensor


def classification_metric(confusion, labels=None):
    c=np.asarray(confusion,dtype=np.int64)
    if labels is None:
        return float(np.trace(c)/c.sum()) if c.sum() else 0.0
    tp=np.diag(c).astype(np.float64)
    denominator=c.sum(0)+c.sum(1)
    f=np.divide(2*tp,denominator,out=np.zeros_like(tp),where=denominator!=0)
    return float(f[labels].mean())


def evaluator(config,bundle):
    def evaluate(model,split):
        if split not in ('validation','test'):raise ValueError('Evaluation split must be validation or test')
        ds=bundle.datasets[split]; device=next(model.parameters()).device
        was_training=model.training; model.eval()
        try:
            with torch.no_grad(),fp32_context(device):
                if config['model']['id']=='M3':
                    from ..datasets.toycar import clip_score,machine_auc
                    scores=[]
                    for x,_ in ds:
                        require_fp32_tensor(x,'clip features')
                        predictions=torch.cat([model(chunk.to(device)).cpu() for chunk in x.split(512)])
                        scores.append(clip_score(x.numpy(),predictions.numpy()))
                    return machine_auc(ds.machine_ids,ds.labels,scores)['mean_machine_auc']
                n=config['model']['output_features']; confusion=np.zeros((n,n),dtype=np.int64)
                loader=DataLoader(ds,batch_size=config['training']['batch_size'],shuffle=False,
                                  num_workers=0,generator=torch.Generator().manual_seed(0))
                for x,y in loader:
                    require_fp32_tensor(x,'evaluation features')
                    logits=model(x.to(device));require_fp32_tensor(logits,'evaluation logits')
                    if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite evaluation logits')
                    pred=logits.argmax(1).cpu().numpy();truth=y.numpy()
                    confusion+=np.bincount(truth*n+pred,minlength=n*n).reshape(n,n)
                return classification_metric(confusion,config['evaluation'].get('labels'))
        finally:model.train(was_training)
    return evaluate


def reference_components(config,bundle):
    return Components(model=build_model(config),train_dataset=bundle.train,
        evaluate=evaluator(config,bundle),split_sha256=bundle.split_sha256,
        preprocess_sha256=bundle.preprocess_sha256,
        class_counts=bundle.class_counts if config['model']['id']=='M5' else None)
