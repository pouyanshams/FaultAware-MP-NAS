import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from common import ROOT, MemoryTracker, assert_nested_equal, config
from tinyfault.cli import main
from tinyfault.datasets import build_dataset_bundle, speech_commands as speech
from tinyfault.datasets.common import file_hash
from tinyfault.evaluation.aggregate import aggregate_records
from tinyfault.tracking.parquet import ParquetTracker
from tinyfault.training.checkpoint import load_checkpoint
from tinyfault.training.engine import TrainingSession
from tinyfault.training.reference import reference_components
from tinyfault.utils.seeds import capture_rng, ordered_split_ids, restore_rng, seed_everything


def fixture(root):
    root.mkdir()
    rng = np.random.default_rng(42)
    words = config("m2_dscnn.yaml")["dataset"]["classes"][:-2]
    for split, speaker in (("train", "aaa"), ("validation", "bbb"), ("test", "ccc")):
        ids = []
        for word in [*words, "bird", "cat", "tree"]:
            sample_id = f"{word}/{speaker}_nohash_0.wav"
            path = root / sample_id
            path.parent.mkdir(exist_ok=True)
            n = {"train": 15777, "validation": 16321, "test": 16000}[split]
            sf.write(path, rng.normal(0, 0.1, n).astype(np.float32), 16000)
            ids.append(sample_id)
        list_name = {"validation": "validation_list.txt", "test": "testing_list.txt"}.get(split)
        if list_name:
            (root / list_name).write_text("\n".join(reversed(ids)) + "\n")
    noise_root = root / speech.BACKGROUND
    noise_root.mkdir()
    for i, size in enumerate((16000, 17531, 17002, 16673)):
        sf.write(noise_root / f"noise_{i}.wav", rng.normal(0, 0.25, size).astype(np.float32), 16000)


class SpeechCommandsTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temp)
        self.dataset_root = self.root / "raw"
        self.dataset_root.mkdir()
        self.extracted = self.dataset_root / "Speech_Commands_V2"
        fixture(self.extracted)
        self.cfg = config("m2_dscnn.yaml")
        self.enterContext(patch.multiple(speech, OFFICIAL_BACKGROUND_COUNT=4,
                                         OFFICIAL_SPEECH_COUNTS={'train':13,'validation':13,'test':13}))
        torch.set_num_threads(1)

    def bundle(self, **args):
        return build_dataset_bundle(self.cfg, raw_root=self.dataset_root, **args)

    def test_exact_frozen_mfcc_against_independent_float64_reference(self):
        rng = np.random.default_rng(67)
        waveform = rng.normal(0, 0.2, 16000).astype(np.float32)
        front = speech.MFCC(self.cfg["dataset"]["preprocessing"]["mfcc"], 16000, 16000)
        coeffs = front(waveform)
        self.assertEqual(coeffs.shape, (1, 49, 10))
        self.assertEqual(coeffs.dtype, np.float32)
        window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(640) / 640)
        frames = np.stack([waveform[n:n + 640] * window for n in range(0, 15361, 320)])
        power = np.abs(np.fft.rfft(frames, n=1024, axis=-1)) ** 2
        mel_corners = np.linspace(2595 * np.log10(1 + 20 / 700), 2595 * np.log10(1 + 4000 / 700), 42)
        edges = 700 * (10 ** (mel_corners / 2595) - 1)
        frequencies = np.fft.rfftfreq(1024, d=1 / 16000)
        up = (frequencies - edges[:-2, None]) / np.diff(edges)[:-1, None]
        down = (edges[2:, None] - frequencies) / np.diff(edges)[1:, None]
        bank = np.maximum(0, np.minimum(up, down))
        log_mel = np.log(np.maximum(power @ bank.T, 1e-10))
        basis = np.cos(np.pi / 40 * np.outer(np.arange(40) + 0.5, np.arange(10))) * np.sqrt(2 / 40)
        basis[:, 0] /= np.sqrt(2)
        np.testing.assert_allclose(coeffs[0], log_mel @ basis, rtol=2e-5, atol=1e-5)

    def test_project_splits_all_twelve_classes_manifest_and_wav_inputs(self):
        a, b = self.root / 'a', self.root / 'b'
        bundle = self.bundle(manifest_root=a)
        other = self.bundle(manifest_root=b)
        self.assertEqual(bundle.manifest, other.manifest)
        for path in (a / 'speech_commands').glob('*.json'):
            self.assertEqual(file_hash(path), file_hash(b / 'speech_commands' / path.name))
        for split, ds in bundle.datasets.items():
            self.assertEqual(bundle.manifest['class_counts'][split], [1] * 12)
            speaker = {'train': 'aaa', 'validation': 'bbb', 'test': 'ccc'}[split]
            self.assertEqual(bundle.manifest['details']['speakers'][split], [speaker])
            expected_unknown = ordered_split_ids(f'speech-unknown-{split}', [f'{word}/{speaker}_nohash_0.wav'
                                                                            for word in ('bird','cat','tree')])[0]
            self.assertIn((expected_unknown, 10), ds.samples)
            self.assertIn((f'silence/{split}/000000', 11), ds.samples)
            for i in range(len(ds)):
                x, y = ds[i]
                self.assertEqual((x.shape, x.dtype, y.dtype), ((1,49,10),torch.float32,torch.int64))
                self.assertTrue(bool(torch.isfinite(x).all()))
        for item in bundle.manifest['raw_inventory']:
            self.assertEqual(file_hash(self.extracted / item['path']), item['sha256'])
        background = bundle.manifest['details']['background_files']
        self.assertEqual(len(set(sum(background.values(), []))), 4)

    def test_missing_split_overlap_and_invalid_header_are_rejected(self):
        valid = self.extracted / 'validation_list.txt'
        original = valid.read_text()
        valid.write_text(original + 'bird/not_a_real_wav.wav\n')
        with self.assertRaisesRegex(FileNotFoundError, 'references missing WAV'):
            self.bundle()
        valid.write_text(original + 'bird/aaa_nohash_0.wav\n')
        with self.assertRaisesRegex(ValueError, 'speaker overlap'):
            self.bundle()
        valid.write_text(original)
        train_clip = self.extracted / 'tree/aaa_nohash_0.wav'
        train_clip.rename(train_clip.with_suffix('.backup'))
        with self.assertRaisesRegex(ValueError, 'Incomplete Speech Commands v0.02 inventory'):
            self.bundle()
        train_clip.with_suffix('.backup').rename(train_clip)
        sf.write(self.extracted / 'up/aaa_nohash_0.wav', np.zeros(4000), 8000)
        with self.assertRaisesRegex(ValueError, 'mono 16 kHz'):
            self.bundle()

    def test_train_noise_and_silence_replay_and_evaluation_rng_independence(self):
        bundle = self.bundle()
        train = bundle.train
        sample = next(i for i, (_, y) in enumerate(train.samples) if y == 11)
        seed_everything(0)
        state = capture_rng()
        a, _ = train[sample]
        first = train.take_silence_provenance()[0]
        restore_rng(state)
        b, _ = train[sample]
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(first, train.take_silence_provenance()[0])
        self.assertIn(first['file'], bundle.manifest['details']['background_files']['train'])
        self.assertGreaterEqual(first['gain'], 0.0)
        self.assertLessEqual(first['gain'], 0.1)

        for split in ('validation','test'):
            ds = bundle.datasets[split]
            state = torch.get_rng_state()
            x = [ds[i][0] for i in range(len(ds))]
            self.assertTrue(torch.equal(torch.get_rng_state(), state))
            seed_everything(14)
            self.assertTrue(all(torch.equal(t, ds[i][0]) for i,t in enumerate(x)))
            provenance = bundle.manifest['details']['silence'][split][f'silence/{split}/000000']
            self.assertEqual(provenance['gain'], 0.05)
            self.assertIn(provenance['file'], bundle.manifest['details']['background_files'][split])

        i = train.samples.index(('up/aaa_nohash_0.wav', 2))
        seed_everything(0)
        augmented = train[i][0]
        train.augment = False
        self.assertFalse(torch.equal(augmented, train[i][0]))
        np.testing.assert_array_equal(speech.shift_audio(np.arange(1,6), 2), [0,0,1,2,3])
        np.testing.assert_array_equal(speech.shift_audio(np.arange(1,6), -2), [3,4,5,0,0])
        with patch.object(train, 'mfcc', side_effect=lambda waveform: waveform.copy()):
            raw, _ = train[i]
            self.assertTrue(torch.equal(raw[-223:], torch.zeros(223)))
        ds = bundle.validation
        i = ds.samples.index(('up/bbb_nohash_0.wav', 2))
        with patch.object(ds, 'mfcc', side_effect=lambda waveform: waveform.copy()):
            raw, _ = ds[i]
            self.assertEqual(len(raw), 16000)
            np.testing.assert_array_equal(raw.numpy(), sf.read(self.extracted / 'up/bbb_nohash_0.wav', dtype='float32')[0][:16000])

    def test_cli_builds_real_loader_and_logs_training_silence_on_fixture(self):
        result_root = self.root / 'run'

        def diagnostic(*args, **kwargs):
            return TrainingSession(*args, **kwargs, diagnostic_epochs=1)

        with patch('tinyfault.training.engine.TrainingSession', side_effect=diagnostic), contextlib.redirect_stdout(io.StringIO()):
            result = main(['--config', str(ROOT/'configs/m2_dscnn.yaml'), '--data-root', str(self.dataset_root),
                           '--output-root', str(result_root), '--device', 'cpu', '--seed', '0'])
        self.assertEqual(result, 0)
        log, = (result_root / 'logs').glob('*/events.jsonl')
        records = [json.loads(row) for row in log.read_text().splitlines()]
        step, = [row for row in records if row['event'] == 'step']
        draw, = step['silence_provenance']
        self.assertEqual(draw['sample_id'], 'silence/train/000000')
        self.assertEqual(set(draw), {'sample_id','file','offset','gain'})
        tracker = ParquetTracker(result_root / 'results/experiments.parquet')
        self.assertEqual(aggregate_records(tracker.read()), [])

    def test_speech_resume_preserves_dropout_augmentation_and_silence_draws(self):
        for path in self.extracted.glob('*/aaa_nohash_0.wav'):
            for variant in range(1, 10):
                os.link(path, path.with_name(f'aaa_nohash_{variant}.wav'))
        with patch.dict(speech.OFFICIAL_SPEECH_COUNTS, train=130):
            bundle = self.bundle()
        self.assertEqual(len(bundle.train), 120)

        def run(directory, resume=None, stop=None):
            seed_everything(0)
            session = TrainingSession(
                self.cfg, reference_components(self.cfg, bundle), repo_root=ROOT,
                output_root=self.root / directory, seed=0, device='cpu', diagnostic_epochs=1,
                tracker=MemoryTracker(), resume=resume,
            )
            session.run(stop_after_steps=stop, install_signal_handlers=False)
            return session.last_path

        baseline_path = run('baseline')
        paused = run('resumed', stop=1)
        resumed_path = run('resumed', resume=paused)
        original, recovered = map(load_checkpoint, (baseline_path, resumed_path))
        for key in ('model','optimizer','scheduler','sampler','rng','loader_rng'):
            assert_nested_equal(self, original[key], recovered[key])

        def steps(directory):
            log, = (self.root / directory / 'logs').glob('*/events.jsonl')
            return [(row['loss'], row.get('silence_provenance', []))
                    for row in map(json.loads, log.read_text().splitlines()) if row['event'] == 'step']

        self.assertEqual(steps('baseline'), steps('resumed'))
        self.assertEqual(sum(len(draws) for _, draws in steps('baseline')), 10)
