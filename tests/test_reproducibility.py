import random
import unittest

from common import config
import numpy as np
import torch
from tinyfault.training.sampler import ResumableBatchSampler
from tinyfault.training.optim import build_loss, build_optimizer, build_scheduler
from tinyfault.utils.precision import (
    configure_fp32,
    fp32_context,
    require_fp32_model,
    require_fp32_tensor,
    resolve_device,
)
from tinyfault.utils.seeds import (
    capture_rng,
    ordered_split_ids,
    restore_rng,
    seed_everything,
)


class ReproducibilityTests(unittest.TestCase):
    def setUp(self):
        configure_fp32()

    def test_training_seeds_repeat_all_rng_streams(self):
        seed_everything(3)
        a = (random.random(), np.random.rand(), torch.rand(4))
        seed_everything(3)
        b = (random.random(), np.random.rand(), torch.rand(4))
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[2], b[2]))

    def test_rng_capture_restore(self):
        seed_everything(1)
        state = capture_rng()
        a = (random.random(), np.random.rand(), torch.rand(4))
        restore_rng(state)
        b = (random.random(), np.random.rand(), torch.rand(4))
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[2], b[2]))

    def test_split_order_independent_of_training_seed_and_input_order(self):
        ids = [str(i) for i in range(20)]
        seed_everything(0)
        a = ordered_split_ids("test", ids)
        seed_everything(4)
        b = ordered_split_ids("test", ids[::-1])
        self.assertEqual(a, b)

    def test_split_computation_does_not_consume_training_rng(self):
        seed_everything(1)
        state = capture_rng()
        ordered_split_ids("test", ["a", "b", "c"])
        a = (random.random(), np.random.rand(), torch.rand(4))
        restore_rng(state)
        b = (random.random(), np.random.rand(), torch.rand(4))
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[2], b[2]))

    def test_fp32_disables_tf32_and_outer_autocast(self):
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        x = torch.randn(4, 4, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with fp32_context("cpu"):
                y = (x @ x).sum()
        y.backward()
        self.assertEqual(y.dtype, torch.float32)
        self.assertEqual(x.grad.dtype, torch.float32)

    def test_rejects_half_and_double_models(self):
        for dtype in (torch.float16, torch.float64):
            with self.assertRaises(TypeError):
                require_fp32_model(torch.nn.Linear(2, 2).to(dtype))

    def test_rejects_non_fp32_inputs(self):
        with self.assertRaises(TypeError):
            require_fp32_tensor(torch.ones(2, dtype=torch.float64), "input")

    def test_rejects_unavailable_cuda(self):
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")
        else:
            self.assertEqual(resolve_device("cuda").type, "cuda")

    def test_singleton_merge_and_exact_batch_resume(self):
        sampler = ResumableBatchSampler(9, 4, 0)
        batches = list(sampler)
        self.assertEqual([len(x) for x in batches], [4, 5])
        self.assertEqual(sorted(sum(batches, [])), list(range(9)))
        sampler.commit()
        state = sampler.state_dict()
        restored = ResumableBatchSampler(9, 4, 0)
        restored.load_state_dict(state)
        self.assertEqual(list(restored), batches[1:])
        restored.commit()
        restored.next_epoch()
        self.assertEqual(restored.epoch, 1)

    def test_sampler_rejects_changed_dataset_and_unfinished_epoch(self):
        s = ResumableBatchSampler(8, 4, 0)
        with self.assertRaises(RuntimeError):
            s.next_epoch()
        other = ResumableBatchSampler(10, 4, 0)
        with self.assertRaises(ValueError):
            other.load_state_dict(s.state_dict())

    def test_m2_lr_milestones_match_one_based_epochs(self):
        c = config("m2_dscnn.yaml")
        net = torch.nn.Linear(4, 2)
        opt = build_optimizer(net, c)
        scheduler = build_scheduler(opt, c)
        lrs = []
        for epoch in range(36):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            scheduler.step()
        self.assertAlmostEqual(lrs[19], 1e-3)
        self.assertAlmostEqual(lrs[20], 1e-4)
        self.assertAlmostEqual(lrs[29], 1e-4)
        self.assertAlmostEqual(lrs[30], 1e-5)

    def test_sgd_decay_excludes_bn_and_bias(self):
        net = torch.nn.Sequential(
            torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 2)
        )
        opt = build_optimizer(net, config())
        decayed = {
            id(p) for g in opt.param_groups if g["weight_decay"] for p in g["params"]
        }
        self.assertEqual(decayed, {id(net[0].weight), id(net[2].weight)})

    def test_m5_class_weights_from_training_counts_only(self):
        loss = build_loss(config("m5_mitbih_cnn.yaml"), [10, 20, 40, 80, 0])
        self.assertAlmostEqual(loss.weight[:4].mean().item(), 1.0, delta=1e-6)
        self.assertEqual(loss.weight[4].item(), 0.0)
        self.assertAlmostEqual(loss.weight[0].item() / loss.weight[1].item(), 2.0)
        with self.assertRaises(ValueError):
            build_loss(config("m5_mitbih_cnn.yaml"), [10, 0, 20, 30, 0])


if __name__ == "__main__":
    unittest.main()
