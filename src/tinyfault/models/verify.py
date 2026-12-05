"""Measure instantiated layers; expected targets are checked only by callers."""
import torch
from torch import nn


def measure(model, shape):
    state=model.training; model.eval(); rows=[]; hooks=[]
    def hook(name):
        def capture(layer,args,y):
            macs=0
            if isinstance(layer,(nn.Conv1d,nn.Conv2d)):
                macs=layer.weight.numel()*int(y[0,0].numel())
            elif isinstance(layer,nn.Linear):macs=layer.weight.numel()
            rows.append({'layer':name,'type':type(layer).__name__,'input':list(args[0].shape),
                         'output':list(y.shape),'macs':macs,'dtype':str(y.dtype)})
        return capture
    try:
        for name,m in model.named_modules():
            if not list(m.children()):hooks.append(m.register_forward_hook(hook(name)))
        with torch.no_grad():y=model(torch.zeros((2,*shape),dtype=torch.float32))
        affines=[m for m in model.modules() if isinstance(m,(nn.Conv1d,nn.Conv2d,nn.Linear))]
        return {'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                'folded_parameters':sum(m.weight.numel()+m.weight.shape[0] for m in affines),
                'macs':sum(r['macs'] for r in rows),'input_shape':[2,*shape],
                'output_shape':list(y.shape),'parameter_dtypes':sorted({str(p.dtype) for p in model.parameters()}),
                'forward_dtype':str(y.dtype),'layers':rows}
    finally:
        for h in hooks:h.remove()
        model.train(state)
