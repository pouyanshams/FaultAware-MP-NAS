"""Independent integer and boundary checks for the experimental word adapter."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from d2_extended_reference import decode, encode, ranges
from tinyfault.faults.masks import independent_mask
from tinyfault.faults.rng import Trial
from week2_bit_reference import mac_interval, product_bias_code, scheduled_masks, word_decode, word_encode, xor_words


class BitReferenceTests(unittest.TestCase):
    def test_exhaustive_carrier_roundtrip_and_xor(self):
        for width in (4,8,12,16):
            size = 2**width
            signed = np.arange(-size//2,size//2,dtype=np.int64)
            np.testing.assert_array_equal(word_encode(signed,width),np.array([int(n)%size for n in signed]))
            np.testing.assert_array_equal(word_decode(word_encode(signed,width),width),signed)
            for bit in (0,width-1):
                expected = signed + np.where((signed // 2**bit)%2==0,2**bit,-2**bit)*(1 if bit==0 else -1)
                np.testing.assert_array_equal(xor_words(signed,width,1<<bit),expected)
            both = 1 | (1<<(width-1))
            self.assertEqual(int(xor_words(0,width,both)),1-size//2)
            np.testing.assert_array_equal(xor_words(xor_words(signed,width,both),width,both),signed)

    def test_reject_invalid_word_code_width(self):
        for args in ((8,4,0),(0,4,16),(0.5,4,0),(0,32,1),(np.uint64(2**64-1),16,0),(-9,4,0)):
            with self.assertRaises(ValueError):
                xor_words(*args)

    def test_rounding_clipping_and_reconstruction(self):
        for width,role in product((4,8,12,16),"WAB"):
            lo,hi = ranges(width,role)
            zero = 1 if role=="A" and width!=16 else 0
            x = np.array([-.75,-.25,0,.25,.75,-65536.,65536.])
            codes = encode(x,.5,zero,lo,hi)
            np.testing.assert_array_equal(codes,[-2+zero,-1+zero,zero,1+zero,2+zero,lo,hi])
            np.testing.assert_array_equal(decode(codes,.5,zero),(codes-zero)*.5)
            if lo != -(1<<(width-1)):
                self.assertEqual(int(xor_words(0,width,1<<(width-1))),lo-1)
        w = np.array([[-.75,.25],[-.75,.25]])
        s = np.array([[.5],[.25]])
        np.testing.assert_array_equal(encode(w,s,0,-7,7),[[-2,1],[-3,1]])
        with self.assertRaises(OverflowError):
            decode([32767],np.finfo(np.float32).max)

    def test_accumulation_interval_and_bias_compatibility(self):
        for width in (4,8,12,16):
            lo,hi = ranges(width,"A")
            for z in (0,hi,lo):
                w = [-2,1,-1,3]
                actual = [sum(a*(b-z) for a,b in zip(w,x)) for x in product((lo,hi),repeat=len(w))]
                self.assertEqual(mac_interval(w,lo,hi,z),(min(actual),max(actual)))
        self.assertGreater(mac_interval([32767]*3,-32768,32767,0)[1],2**31-1)
        self.assertEqual(product_bias_code(-3,.5,.5,.25),-12)
        self.assertIsNone(product_bias_code(1,.125,.5,.5))
        self.assertEqual(product_bias_code(0,.1,.3,.2),0)
        with self.assertRaises(ValueError):
            product_bias_code(1,0,.5,.5)

    def test_random_mask_matches_approved_generator(self):
        for width,role in product((4,8,12,16),"WAB"):
            mode = "FM2" if role=="A" else "FM3"
            trial = Trial(42,1,mode,"0.1")
            data = np.arange(48,dtype=np.int64).reshape(2,24) % (1<<(width-1))
            ids = ("one","two")
            provider = scheduled_masks(trial,ids)
            generated = provider("layer",role,data,width)
            np.testing.assert_array_equal(generated,provider("layer",role,data,width))
            groups = zip(data,ids,strict=True) if role=="A" else [(data,None)]
            expected = []
            for value,sample in groups:
                spec = SimpleNamespace(key=("layer",role,0),entries=value.size,width=width)
                expected.append(independent_mask(trial,sample,spec).apply(torch.tensor(value),width).numpy())
            np.testing.assert_array_equal(xor_words(data,width,generated),np.asarray(expected).reshape(data.shape))
        with self.assertRaises(ValueError):
            scheduled_masks(Trial(42,1,"FM3","0.1"))("layer","A",np.zeros((1,2),dtype=np.int64),4)
