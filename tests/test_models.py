"""Scientific structure, counts, FP32 and metric tests; no reference training."""
import unittest
import numpy as np
import torch
from torch import nn
from common import config
from tinyfault.models import build_model
from tinyfault.models.verify import measure
from tinyfault.models.reference import SameConv2d
from tinyfault.training.optim import build_loss
from tinyfault.training.reference import classification_metric, evaluator
from tinyfault.utils.seeds import seed_everything

FILES=('m1_resnet8.yaml','m2_dscnn.yaml','m3_autoencoder.yaml','m4_har_cnn.yaml','m5_mitbih_cnn.yaml')


class ModelTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_all_measured_counts_and_shapes(self):
        for file in FILES:
            with self.subTest(file=file):
                c=config(file); m=build_model(c); r=measure(m,c['dataset']['input_shape'])
                self.assertEqual(r['folded_parameters'],c['model']['expected_folded_params'])
                self.assertEqual(r['macs'],c['model']['expected_macs'])
                self.assertEqual(r['trainable_parameters'],c['model']['expected_trainable_params'])
                self.assertEqual(r['output_shape'],[2,c['model'].get('output_features',640)])
                self.assertEqual(r['parameter_dtypes'],['torch.float32'])
                self.assertEqual(r['forward_dtype'],'torch.float32')

    def test_all_fp32_backward_finite(self):
        for file in FILES:
            with self.subTest(file=file):
                c=config(file);m=build_model(c);x=torch.randn(4,*c['dataset']['input_shape'])
                y=x if c['model']['id']=='M3' else torch.arange(4)%c['model']['output_features']
                loss=build_loss(c,[10,20,30,40,0] if c['model']['id']=='M5' else None)(m(x),y)
                loss.backward();self.assertEqual(loss.dtype,torch.float32);self.assertTrue(torch.isfinite(loss))
                for p in m.parameters():
                    self.assertIsNotNone(p.grad);self.assertEqual(p.grad.dtype,torch.float32)
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_all_initializations_same_and_different_seeds(self):
        for file in FILES:
            c=config(file);seed_everything(0);a=build_model(c).state_dict()
            seed_everything(0);b=build_model(c).state_dict()
            seed_everything(1);d=build_model(c).state_dict()
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            self.assertTrue(any(not torch.equal(a[k],d[k]) for k in a))
            for name,v in a.items():
                if name.endswith('bias'):self.assertTrue(torch.equal(v,torch.zeros_like(v)))

    def test_structure_bn_bias_dropout_and_linear_outputs(self):
        for file in FILES:
            c=config(file);m=build_model(c)
            for layer in m.modules():
                if isinstance(layer,(nn.BatchNorm1d,nn.BatchNorm2d)):
                    self.assertEqual(layer.eps,1e-3);self.assertEqual(layer.momentum,0.01)
                    self.assertTrue(layer.affine and layer.track_running_stats)
                    self.assertTrue(torch.equal(layer.weight,torch.ones_like(layer.weight)))
            linears=[v for v in m.modules() if isinstance(v,nn.Linear)]
            self.assertIsNotNone(linears[-1].bias)
        ae=build_model(config(FILES[2]));self.assertEqual(sum(isinstance(x,nn.Linear) for x in ae.modules()),10)
        self.assertEqual(sum(isinstance(x,nn.BatchNorm1d) for x in ae.modules()),9)
        self.assertIsInstance(ae[-1],nn.Linear)
        ds=build_model(config(FILES[1]));self.assertEqual([x.p for x in ds.modules() if isinstance(x,nn.Dropout)],[0.2,0.4])
        self.assertEqual(sum(isinstance(x,nn.Conv2d) and x.groups==64 for x in ds.modules()),4)
        res=build_model(config(FILES[0]))
        for b in list(res.stacks)[1:]:
            self.assertIsInstance(b.shortcut,nn.Conv2d);self.assertIsNotNone(b.shortcut.bias)
            self.assertIsInstance(b.second[-1],nn.BatchNorm2d)

    def test_same_upper_even_kernel_and_downsample_padding(self):
        for shape,k,stride,pad in (((1,1,49,10),(10,4),2,(1,1,4,5)),((1,1,32,32),3,2,(0,1,0,1))):
            layer=SameConv2d(1,2,k,stride=stride,bias=False);x=torch.randn(shape)
            expected=torch.nn.functional.conv2d(torch.nn.functional.pad(x,pad),layer.weight,stride=stride)
            self.assertTrue(torch.equal(layer(x),expected))

    def test_metrics_q_predictions_count_in_f1(self):
        c=np.eye(5,dtype=np.int64)*10;c[0,0]=0;c[0,4]=10
        self.assertEqual(classification_metric(c,[0,1,2,3]),0.75)
        self.assertEqual(classification_metric(c),0.8)
        self.assertEqual(classification_metric(np.zeros((6,6),dtype=int),list(range(6))),0)

    def test_evaluator_does_not_consume_training_rng(self):
        from types import SimpleNamespace
        from torch.utils.data import TensorDataset
        c=config();m=build_model(c)
        ds=TensorDataset(torch.zeros(3,3,32,32),torch.zeros(3,dtype=torch.long))
        evaluate=evaluator(c,SimpleNamespace(datasets={'validation':ds}))
        before=torch.get_rng_state();m.train();value=evaluate(m,'validation')
        self.assertTrue(torch.equal(before,torch.get_rng_state()));self.assertTrue(m.training)
        self.assertTrue(0<=value<=1)

    def test_classification_evaluator_counts_q_false_negatives(self):
        from types import SimpleNamespace
        from torch.utils.data import TensorDataset
        c=config('m5_mitbih_cnn.yaml');m=nn.Linear(5,5,bias=False)
        with torch.no_grad():m.weight.copy_(torch.eye(5))
        x=torch.eye(5)[torch.tensor([4,1,2,3])];y=torch.arange(4)
        ds=TensorDataset(x,y)
        self.assertEqual(evaluator(c,SimpleNamespace(datasets={'validation':ds}))(m,'validation'),0.75)

    def test_autoencoder_evaluator_uses_clip_auc_not_window_labels(self):
        from types import SimpleNamespace
        c=config('m3_autoencoder.yaml');m=nn.Linear(640,640)
        with torch.no_grad():m.weight.zero_();m.bias.zero_()
        class Clips:
            machine_ids=np.repeat(['01','02','03','04'],2)
            labels=np.tile([0,1],4)
            def __len__(self):return 8
            def __getitem__(self,index):
                if index>=8:raise IndexError(index)
                label=int(self.labels[index])
                return torch.full((5,640),float(label)),torch.tensor(label)
        self.assertEqual(evaluator(c,SimpleNamespace(datasets={'validation':Clips()}))(m,'validation'),1)


if __name__=='__main__':unittest.main()
