"""Focused numerical and leakage tests for Phase 2, without raw-data downloads."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from common import config
from tinyfault.datasets import build_dataset_bundle
from tinyfault.datasets.common import ArrayDataset, channel_statistics, check_disjoint
from tinyfault.datasets.cifar10 import cifar_split
from tinyfault.datasets.mitbih import choose_validation, normalize_beats
from tinyfault.datasets.toycar import features


class DatasetTests(unittest.TestCase):
    def test_cifar_split_exact_and_independent_of_training_rng(self):
        y=np.tile(np.arange(10),5000)
        a,b=cifar_split(y)
        self.assertEqual((len(a),len(b)),(45000,5000))
        self.assertFalse(set(a)&set(b))
        self.assertEqual(np.bincount(y[b]).tolist(),[500]*10)
        expected=sorted(np.flatnonzero(y==0).tolist(),key=lambda i:(hashlib.sha256(f'20261121|cifar10-val|{i}'.encode()).digest(),str(i)))[:500]
        self.assertEqual(set(i for i in b if y[i]==0),set(expected))
        torch.manual_seed(4)
        self.assertEqual((a,b),cifar_split(y))

    def test_stats_fit_only_train_ddof_zero(self):
        x=np.array([[[1.,3.]],[[5.,7.]],[[999.,999.]]])
        s=channel_statistics(x,[0,1])
        self.assertAlmostEqual(s['mean'][0],4)
        self.assertAlmostEqual(s['std'][0],np.sqrt(5))
        ds=ArrayDataset(x,np.array([0,1,1]),[2],s)
        self.assertAlmostEqual(ds[0][0][0,0].item(),(999-4)/np.sqrt(5),places=4)

    def test_cifar_augmentation_is_restored_by_torch_rng(self):
        x=np.arange(3*32*32,dtype=np.uint8).reshape(1,3,32,32)
        ds=ArrayDataset(x,np.array([2]),[0],augment=True)
        torch.manual_seed(3); state=torch.get_rng_state(); a=ds[0]
        torch.set_rng_state(state); b=ds[0]
        self.assertTrue(torch.equal(a[0],b[0])); self.assertEqual(a[0].dtype,torch.float32)
        self.assertEqual(a[1].item(),2)

    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):check_disjoint({'train':[1,2],'test':[2]})
        with self.assertRaises(ValueError):check_disjoint({'train':[1,1]})

    def test_validation_selection_requires_four_classes_in_both_parts(self):
        counts={r:np.array([10,1,1,int(r in (1,5)),0]) for r in range(1,7)}
        val=choose_validation(counts)
        self.assertEqual(len(val),4)
        self.assertTrue(np.all(sum(counts[r] for r in val)[:4]>0))
        self.assertTrue(np.all(sum(counts[r] for r in counts if r not in val)[:4]>0))

    def test_mit_exact_window_and_population_zscore(self):
        sig=np.sin(np.arange(1000)/15)+np.arange(1000)/1000
        x=normalize_beats(sig,[90,500,834])
        self.assertEqual(x.shape,(3,1,256)); self.assertEqual(x.dtype,np.float32)
        expected=sig[410:666];expected=(expected-expected.mean())/expected.std(ddof=0)
        np.testing.assert_allclose(x[1,0],expected,atol=1e-7)
        np.testing.assert_allclose(x.mean(axis=2),0,atol=1e-7)
        np.testing.assert_allclose(x.std(axis=2),1,atol=1e-7)

    def test_toycar_frontend_frame_major_and_explicit_stft(self):
        import soundfile as sf
        import librosa
        from scipy.signal.windows import hann
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'audio.wav'
            audio=(0.2*np.sin(np.arange(16000)*2*np.pi*440/16000)).astype(np.float32)
            sf.write(path,audio,16000,subtype='FLOAT')
            got=features(path)
            padded=np.pad(audio,(512,512),mode='reflect')
            frames=np.lib.stride_tricks.sliding_window_view(padded,1024)[::512]
            power=abs(np.fft.rfft(frames*hann(1024,sym=False),axis=1))**2
            bank=librosa.filters.mel(sr=16000,n_fft=1024,n_mels=128,fmin=0,fmax=8000,htk=False,norm='slaney')
            lm=10*np.log10(bank@power.T+2.220446049250313e-16)
            expected=np.stack([lm[:,i:i+5].T.reshape(640) for i in range(lm.shape[1]-4)])
            np.testing.assert_allclose(got,expected,atol=0.003,rtol=0.001)
            self.assertEqual(got.dtype,np.float32)

    def test_toycar_rejects_wrong_rate_and_stereo(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as d:
            for samples,rate in ((np.zeros(16000),8000),(np.zeros((16000,2)),16000)):
                path=Path(d)/'bad.wav';sf.write(path,samples,rate)
                with self.assertRaises(ValueError):features(path)

    def test_toycar_cache_preserves_frames_windows_and_independent_targets(self):
        import soundfile as sf
        from unittest.mock import patch
        from tinyfault.datasets import toycar

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_id = "normal_id_01_00000000.wav"
            path = root / sample_id
            audio = np.random.default_rng(42).standard_normal(4096, dtype=np.float32)
            sf.write(path, audio, 16000, subtype="FLOAT")
            expected = features(path)
            cache = root / "clip.npz"
            counts = {sample_id: len(expected)}
            src = toycar.Clips(root, [sample_id], [0], counts, train=True, cache_paths={sample_id: cache})
            for i, row in enumerate(expected):
                x, y = src[i]
                np.testing.assert_array_equal(x.numpy(), row)
                self.assertTrue(torch.equal(x, y))
                x.zero_()
                np.testing.assert_array_equal(y.numpy(), row)
            self.assertEqual(src.frames(0).shape, (len(expected) + 4, 128))
            with patch.object(toycar, "log_mel_frames", side_effect=AssertionError("cache miss")):
                restored = toycar.load_clip_frames(path, len(expected), cache)
            np.testing.assert_array_equal(toycar.feature_windows(restored), expected)
            cache.write_bytes(b"not a cache")
            repaired = toycar.load_clip_frames(path, len(expected), cache)
            np.testing.assert_array_equal(restored, repaired)

    def test_toycar_clip_scoring_and_per_device_auc(self):
        from tinyfault.datasets.toycar import clip_score, machine_auc
        self.assertEqual(clip_score(np.zeros((3,640)),np.ones((3,640))),1)
        ids=np.repeat(['01','02','03','04'],4)
        labels=np.tile([0,0,1,1],4)
        result=machine_auc(ids,labels,np.tile([0,1,1,2],4))
        self.assertEqual(result['mean_machine_auc'],0.875)
        with self.assertRaises(ValueError):machine_auc(ids,np.zeros(16),np.zeros(16))

    def test_raw_paths_and_missing_speech(self):
        with self.assertRaises(ValueError):
            build_dataset_bundle(config(),raw_root=Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(FileNotFoundError, 'validation_list.txt'):
                build_dataset_bundle(config('m2_dscnn.yaml'), raw_root=d)

    def test_real_cli_cannot_fall_through_to_synthetic_training(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        import io
        from tinyfault.cli import main
        with patch('tinyfault.datasets.build_dataset_bundle',return_value=object()), \
             patch('tinyfault.training.reference.reference_components',return_value=object()) as real, \
             patch('tinyfault.training.smoke.synthetic_components') as synthetic, \
             patch('tinyfault.training.engine.TrainingSession') as session, redirect_stdout(io.StringIO()):
            session.return_value.run.return_value={'run_id':'probe','status':'complete'}
            code=main(['--config',str(Path(__file__).resolve().parents[1]/'configs/m1_resnet8.yaml'),'--seed','0','--device','cpu'])
        self.assertEqual(code,0)
        real.assert_called_once();synthetic.assert_not_called()
        self.assertFalse(session.call_args.kwargs['is_synthetic'])


if __name__=='__main__':unittest.main()
