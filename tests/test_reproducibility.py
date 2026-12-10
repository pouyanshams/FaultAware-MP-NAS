import os
import random
import unittest
from unittest.mock import patch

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

    def test_mps_resolution_requires_a_device_and_strict_flags(self):
        with patch.object(torch.backends.mps, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "MPS requested but unavailable"):
                resolve_device("mps")
        with patch.object(torch.backends.mps, "is_available", return_value=True):
            with patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0", "PYTORCH_MPS_FAST_MATH": "0"}):
                self.assertEqual(resolve_device("mps").type, "mps")
                for flag in ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH"):
                    with patch.dict(os.environ, {flag: "1"}):
                        with self.assertRaisesRegex(RuntimeError, flag):
                            resolve_device("mps")

    def test_mps_checkpoint_preserves_device_rng(self):
        device_state = torch.tensor([1, 2], dtype=torch.uint8)
        with patch.object(torch.mps, "get_rng_state", return_value=device_state):
            state = capture_rng("mps")
        self.assertTrue(torch.equal(state["torch_mps"], device_state))
        with patch.object(torch.mps, "set_rng_state") as restore:
            restore_rng(state, "mps")
            self.assertTrue(torch.equal(restore.call_args.args[0], device_state))
        with self.assertRaisesRegex(ValueError, "MPS RNG state missing"):
            restore_rng(capture_rng(), "mps")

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

    def test_sampler_builds_permutation_once_per_epoch_and_preserves_returned_batches(self):
        sampler = ResumableBatchSampler(9, 4, 0)
        with patch("tinyfault.training.sampler.torch.randperm", wraps=torch.randperm) as permute:
            self.assertEqual(len(sampler), 2)
            permute.assert_not_called()
            first = sampler.batches()
            next(iter(sampler)).clear()
            self.assertEqual(sampler.batches(), first)
            for left, batch in zip((2, 1), first):
                self.assertEqual(len(sampler), left)
                self.assertEqual(next(iter(sampler)), batch)
                sampler.commit()
            self.assertEqual(permute.call_count, 1)
            sampler.next_epoch()
            self.assertNotEqual(sampler.batches(), first)
            self.assertEqual(permute.call_count, 2)
            sampler.load_state_dict({**sampler.state_dict(), "epoch": 0, "cursor": 1})
            self.assertEqual(list(sampler), first[1:])
            self.assertEqual(permute.call_count, 3)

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
