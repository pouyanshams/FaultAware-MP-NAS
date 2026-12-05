"""Frozen Phase 0 reference networks, with unfused training BatchNorm."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SameConv2d(nn.Conv2d):
    """TensorFlow SAME_UPPER, including asymmetric stride-two padding."""
    def forward(self, x):
        pads=[]
        for size,k,stride in reversed(list(zip(x.shape[-2:],self.kernel_size,self.stride))):
            total=max((math.ceil(size/stride)-1)*stride+k-size,0)
            pads.extend((total//2,total-total//2))
        return super().forward(F.pad(x,pads))


def bn(channels, dim, recipe):
    return (nn.BatchNorm2d if dim==2 else nn.BatchNorm1d)(channels,**recipe)


def block(cin,cout,k,dim,recipe,stride=1,groups=1):
    conv=(SameConv2d(cin,cout,k,stride=stride,bias=False,groups=groups) if dim==2 else
          nn.Conv1d(cin,cout,k,padding=k//2,bias=False,groups=groups))
    return nn.Sequential(conv,bn(cout,dim,recipe),nn.ReLU())


class Residual(nn.Module):
    def __init__(self,cin,cout,stride,recipe):
        super().__init__()
        self.first=block(cin,cout,3,2,recipe,stride)
        self.second=nn.Sequential(SameConv2d(cout,cout,3,bias=False),bn(cout,2,recipe))
        self.shortcut=nn.Identity() if stride==1 else SameConv2d(cin,cout,1,stride=stride,bias=True)
        self.relu=nn.ReLU()

    def forward(self,x):
        return self.relu(self.second(self.first(x))+self.shortcut(x))


class ResNet8(nn.Module):
    def __init__(self,c):
        super().__init__(); r=c['batch_norm']; stem=c['stem']
        self.stem=block(stem['in_channels'],stem['out_channels'],3,2,r)
        stacks=[]; cin=stem['out_channels']
        for b in c['residual_blocks']:
            stacks.append(Residual(cin,b['channels'],b['first_stride'],r)); cin=b['channels']
        self.stacks=nn.Sequential(*stacks)
        self.pool=nn.AdaptiveAvgPool2d(1); self.output=nn.Linear(cin,c['output_features'])

    def forward(self,x):
        return self.output(self.pool(self.stacks(self.stem(x))).flatten(1))


class DSCNN(nn.Sequential):
    def __init__(self,c):
        r=c['batch_norm']; ch=c['stem']['channels']
        layers=[block(1,ch,tuple(c['stem']['kernel']),2,r,stride=tuple(c['stem']['stride'])),
                nn.Dropout(c['stem_dropout'])]
        for _ in range(c['blocks']):
            layers.extend([block(ch,ch,3,2,r,groups=ch),block(ch,ch,1,2,r)])
        layers.extend([nn.Dropout(c['pre_pool_dropout']),nn.AdaptiveAvgPool2d(1),nn.Flatten(1),nn.Linear(ch,c['output_features'])])
        super().__init__(*layers)


class AutoEncoder(nn.Sequential):
    def __init__(self,c):
        layers=[]; dims=c['dimensions']
        for i,(cin,cout) in enumerate(zip(dims,dims[1:])):
            last=i==len(dims)-2
            layers.append(nn.Linear(cin,cout,bias=last))
            if not last:layers.extend([bn(cout,1,c['batch_norm']),nn.ReLU()])
        super().__init__(*layers)


class TimeCNN(nn.Sequential):
    def __init__(self,c):
        layers=[]
        for i,v in enumerate(c['convolutions'],1):
            layers.append(block(v['in'],v['out'],v['kernel'],1,c['batch_norm']))
            if i in c['maxpool_after_convolutions']:layers.append(nn.MaxPool1d(2))
        layers.extend([nn.AdaptiveAvgPool1d(1),nn.Flatten(1)])
        cin=c['convolutions'][-1]['out']
        if 'hidden_dense' in c:
            cout=c['hidden_dense']['out']
            layers.extend([nn.Linear(cin,cout,bias=False),bn(cout,1,c['batch_norm']),nn.ReLU()]);cin=cout
        layers.append(nn.Linear(cin,c['output_features']))
        super().__init__(*layers)


def initialize(model):
    for m in model.modules():
        if isinstance(m,(nn.Conv1d,nn.Conv2d,nn.Linear)):
            nn.init.kaiming_normal_(m.weight,mode='fan_in',nonlinearity='relu')
            if m.bias is not None:nn.init.zeros_(m.bias)
        elif isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d)):
            nn.init.ones_(m.weight);nn.init.zeros_(m.bias)
    return model.float()
