"""Public mask boundaries versus signed arithmetic, including malformed inputs."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch

from tinyfault.faults.masks import Mask, WordMask, independent_mask, TensorSpec
from tinyfault.faults.rng import Trial
from week2_bit_reference import LogicalFaultReference, xor_words


class LogicalMasks(unittest.TestCase):
    def test_illegal_words(self):
        for width in (4, 8, 12, 16):
            n = 2 ** width
            v = torch.tensor([0, -1])
            for w in [WordMask(-1, 0), WordMask(2, 1), WordMask(0, -1),
                      WordMask(0, n), WordMask(0, 1, 2), WordMask(0, 1, -1),
                      WordMask(0, 1, 1), WordMask(False, 1), WordMask(0, True),
                      WordMask(0, 1.0), WordMask(0, 1 << 100)]:
                with self.subTest(width=width, w=w), self.assertRaises(ValueError):
                    Mask((w,)).apply(v, width)
            for words in [(WordMask(0, 1), WordMask(0, 2)), ((0, 1),), (None,)]:
                with self.assertRaises(ValueError):
                    Mask(words).apply(v, width)
            for ones in (-1, 4, n, True):
                with self.assertRaises(ValueError):
                    Mask((WordMask(0, 3, ones),), stuck=True).apply(v, width)
            self.assertEqual(v.tolist(), [0, -1])

    def test_shape_type_and_range(self):
        for width in (3, 0, 1, 17, -4, 4.0, True, 128):
            with self.assertRaises(ValueError):
                Mask().apply(torch.tensor(1), width)
            with self.assertRaises(ValueError):
                xor_words(1, width, 0)
        for v in (1, np.array([0]), torch.tensor(8), torch.tensor(-9),
                  torch.tensor(False), torch.tensor(0.), torch.tensor(1, dtype=torch.uint8)):
            with self.assertRaises(ValueError):
                Mask().apply(v, 4)
        with self.assertRaises(ValueError):
            Mask().apply(torch.tensor(1, dtype=torch.int8), 12)
        for mask in (np.ones((2, 1), int), [1], [True, False], [True, 2], [-1, 2], [1., 2.], [1, 16]):
            with self.assertRaises(ValueError):
                xor_words([1, 2], 4, mask)
        with self.assertRaises(ValueError):
            TensorSpec("x", "W", 0, (1,), 4.0)
        for bit in (True, 1.5, 4, -1):
            with self.assertRaises(ValueError):
                independent_mask(Trial(42,0,'FM2','.01'), 'a',
                                 SimpleNamespace(key=('x','A',0), width=4, entries=8), bit)

    def test_mask_callback_cannot_poison_operands(self):
        ref = LogicalFaultReference.__new__(LogicalFaultReference)
        ref.widths = (4, 4, 4)
        ref._role = 'W'
        codes = np.array([3, -1], dtype=np.int64)
        def faulty(name, role, values, width):
            values.fill(0)
            return 16
        ref._mask_provider = faulty
        with self.assertRaises(ValueError):
            ref._change("test", codes, 1)
        np.testing.assert_array_equal(codes, [3, -1])
        def scratch(name, role, values, width):
            values.fill(1)
            return values
        ref._mask_provider = scratch
        np.testing.assert_array_equal(ref._change("test", codes, 1).codes, [2, -2])
        np.testing.assert_array_equal(codes, [3, -1])

    def test_valid_tensor_layout_and_stuck(self):
        for width in (2, 4, 8, 12, 16, 32):
            h = 2**(width-1)
            v = torch.tensor([[-h,0],[h-1,-1]]).T
            for b in (0, h, h-1, h+1, 2*h-1):
                mask = Mask(tuple(WordMask(i, b) for i in range(4)))
                z = mask.apply(v,width)
                self.assertEqual(z.shape,v.shape)
                self.assertTrue(torch.equal(mask.apply(z,width),v))
                self.assertEqual(Mask((WordMask(0,b),)).apply(v[0,0],width),z[0,0])
                self.assertEqual(Mask((WordMask(0,b,b),),stuck=True).apply(torch.tensor(0),width),
                                 b if b<h else b-2*h)

    def test_exhaustive_signed_xor(self):
        for width in (4, 8, 12, 16):
            n=1<<width
            v=np.arange(-n//2,n//2,dtype=np.int64)
            for bit in range(width):
                power=1<<bit
                want=v+np.where(v//power%2==0,1,-1)*(-power if bit==width-1 else power)
                mask=Mask(tuple(WordMask(i,power) for i in range(n)))
                np.testing.assert_array_equal(mask.apply(torch.from_numpy(v),width).numpy(),want)
                np.testing.assert_array_equal(xor_words(v,width,power),want)
            np.testing.assert_array_equal(xor_words(v,width,n-1),-1-v)
            np.testing.assert_array_equal(xor_words(v,width,0),v)
