"""Frozen Speech Commands v0.02 splits, augmentation, and frame-first MFCC."""

from collections import Counter
from importlib.metadata import version
from pathlib import Path
import re

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.fft import dct, rfft
from scipy.signal.windows import hann
from torch.utils.data import Dataset

from ..utils.seeds import ordered_split_ids, split_key
from .common import check_disjoint, file_hash, finish, inventory

SPLITS = ("train", "validation", "test")
ARCHIVE_NAME = "speech_commands_v0.02.tar.gz"
ARCHIVE_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
BACKGROUND = "_background_noise_"
SPEAKER_FILE = re.compile(r"([a-zA-Z0-9]+)_nohash_\d+\.wav")
OFFICIAL_SPEECH_COUNTS = {"train": 84843, "validation": 9981, "test": 11005}
OFFICIAL_BACKGROUND_COUNT = 6


def find_extracted_root(root, split_files):
    locations = [
        root, root / "speech_commands_v0.02", root / "Speech_Commands_V2", root / "speech_commands_v2",
        root / "raw_archives" / "speech_commands_v0.02", root / "raw_datasets" / "speech_commands_v2",
    ]
    for parent in locations.copy():
        locations.extend((parent / "extracted", parent / "speech_commands_v0.02"))
    for path in locations:
        if any((path / name).is_file() for name in split_files):
            missing = [name for name in split_files if not (path / name).is_file()]
            if missing:
                raise FileNotFoundError(f"Speech Commands v0.02 is missing {', '.join(missing)} in {path}")
            return path
    raise FileNotFoundError(
        f"Speech Commands v0.02 not found under {root}. Supply the extracted {ARCHIVE_NAME} "
        f"with {', '.join(split_files)}, word directories of WAV files, and {BACKGROUND}/."
    )


def read_official_split(path, speech_ids):
    ids = path.read_text(encoding="utf-8").splitlines()
    if not ids or any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Empty or duplicate Speech Commands split IDs in {path.name}")
    unknown = set(ids) - speech_ids
    if unknown:
        raise FileNotFoundError(f"Speech Commands {path.name} references missing WAV: {min(unknown)}")
    return set(ids)


def read_audio(path, sample_rate):
    audio, rate = sf.read(path, dtype="float32")
    if rate != sample_rate or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Speech Commands requires finite mono {sample_rate} Hz audio: {path}")
    return audio


class MFCC:
    def __init__(self, recipe, sample_rate, samples):
        self.frame_length = recipe["frame_length"]
        self.hop_length = recipe["hop_length"]
        self.n_fft = recipe["n_fft"]
        self.n_mfcc = recipe["n_mfcc"]
        self.floor = recipe["log_clamp_min"]
        self.samples = samples
        self.window = hann(self.frame_length, sym=False).astype(np.float32)
        self.bank = librosa.filters.mel(
            sr=sample_rate, n_fft=self.n_fft, n_mels=recipe["n_mels"],
            fmin=recipe["f_min"], fmax=recipe["f_max"], htk=True, norm=None,
            dtype=np.float32,
        )

    def __call__(self, waveform):
        if waveform.shape != (self.samples,) or waveform.dtype != np.float32:
            raise ValueError("Speech Commands MFCC expects a 16,000-sample FP32 waveform")
        frames = np.lib.stride_tricks.sliding_window_view(waveform, self.frame_length)[::self.hop_length]
        spectrum = rfft(frames * self.window, n=self.n_fft, axis=-1)
        mel_power = (np.abs(spectrum) ** 2) @ self.bank.T
        log_mel = np.log(np.maximum(mel_power, self.floor))
        coefficients = dct(log_mel, type=2, norm="ortho", axis=-1)[:, :self.n_mfcc]
        return np.ascontiguousarray(coefficients[None, :, :], dtype=np.float32)


def shift_audio(audio, shift):
    if shift == 0:
        return audio
    result = np.zeros_like(audio)
    if shift > 0:
        result[shift:] = audio[:-shift]
    else:
        result[:shift] = audio[-shift:]
    return result


class SpeechCommands(Dataset):
    def __init__(self, root, samples, split, recipe, mfcc, noise, silence):
        self.root = root
        self.samples = samples
        self.training = split == "train"
        self.augment = self.training
        self.recipe = recipe
        self.mfcc = mfcc
        self.noise = noise
        self.silence = silence
        self._silence_draws = {}

    def __len__(self):
        return len(self.samples)

    def take_silence_provenance(self):
        draws = list(self._silence_draws.values())
        self._silence_draws.clear()
        return draws

    def random_noise(self, gain_range):
        files = tuple(self.noise)
        name = files[int(torch.randint(len(files), ()).item())]
        max_offset = len(self.noise[name]) - self.recipe["clip_samples"]
        offset = int(torch.randint(max_offset + 1, ()).item())
        low, high = gain_range
        gain = low + (high - low) * float(torch.rand(()).item())
        return {"file": name, "offset": offset, "gain": gain}

    def noise_segment(self, source):
        start = source["offset"]
        return self.noise[source["file"]][start:start + self.recipe["clip_samples"]] * np.float32(source["gain"])

    def __getitem__(self, index):
        sample_id, label = self.samples[index]
        if sample_id in self.silence:
            source = self.silence[sample_id]
            if self.training:
                source = self.random_noise(self.recipe["silence"]["train_gain"])
                self._silence_draws[sample_id] = {"sample_id": sample_id, **source}
            audio = self.noise_segment(source)
        else:
            samples = self.recipe["clip_samples"]
            audio = read_audio(self.root / sample_id, self.recipe["sample_rate"])[:samples]
            if len(audio) < samples:
                audio = np.pad(audio, (0, samples - len(audio)))
            if self.augment:
                policy = self.recipe["augmentation"]
                low, high = policy["time_shift_samples"]
                shift = int(torch.randint(low, high + 1, ()).item())
                audio = shift_audio(audio, shift)
                if float(torch.rand(()).item()) < policy["noise_probability"]:
                    audio = audio + self.noise_segment(self.random_noise(policy["noise_gain"]))
                audio = np.clip(audio, *policy["clamp"])
        return torch.from_numpy(self.mfcc(audio)), torch.tensor(label, dtype=torch.long)


def build(config, root, manifest_root, processed_root):
    dataset = config["dataset"]
    split_recipe, recipe = dataset["split"], dataset["preprocessing"]
    list_names = [split_recipe["validation_list"], split_recipe["test_list"]]
    extracted = find_extracted_root(root, list_names)
    words = {word: label for label, word in enumerate(dataset["classes"][:-2])}
    unknown_label, silence_label = len(words), len(words) + 1
    audio_paths = sorted(extracted.glob("*/*.wav"))
    speech_paths = [p for p in audio_paths if p.parent.name != BACKGROUND]
    background_paths = [p for p in audio_paths if p.parent.name == BACKGROUND]
    speakers = {}
    for path in speech_paths:
        match = SPEAKER_FILE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Speech Commands WAV lacks an official speaker ID: {path}")
        header = sf.info(path)
        if header.samplerate != recipe["sample_rate"] or header.channels != 1 or header.frames < 1:
            raise ValueError(f"Speech Commands requires nonempty mono 16 kHz WAV: {path}")
        speakers[path.relative_to(extracted).as_posix()] = match.group(1)
    speech_ids = set(speakers)
    paths = [extracted / name for name in list_names]
    validation, test = (read_official_split(path, speech_ids) for path in paths)
    official = {"train": speech_ids - validation - test, "validation": validation, "test": test}
    check_disjoint(official)
    groups = {split: sorted({speakers[sample_id] for sample_id in ids}) for split, ids in official.items()}
    try:
        check_disjoint(groups)
    except ValueError as exc:
        raise ValueError(f"Speech Commands speaker overlap: {exc}") from exc

    official_counts = {split: len(ids) for split, ids in official.items()}
    if official_counts != OFFICIAL_SPEECH_COUNTS:
        raise ValueError(f"Incomplete Speech Commands v0.02 inventory: {official_counts}, expected {OFFICIAL_SPEECH_COUNTS}")

    ranked_noise = ordered_split_ids(split_recipe["background_namespace"],
                                     [path.relative_to(extracted).as_posix() for path in background_paths])
    if len(ranked_noise) < 3:
        raise FileNotFoundError(f"Speech Commands needs at least three WAV files under {extracted / BACKGROUND}")
    if len(ranked_noise) != OFFICIAL_BACKGROUND_COUNT:
        raise ValueError(f"Speech Commands v0.02 expects {OFFICIAL_BACKGROUND_COUNT} background WAV files")
    noise_ids = {"train": ranked_noise[2:], "validation": ranked_noise[:1], "test": ranked_noise[1:2]}
    noise = {name: read_audio(extracted / name, recipe["sample_rate"]) for name in ranked_noise}
    samples_per_clip = recipe["clip_samples"]
    for name, waveform in noise.items():
        if len(waveform) < samples_per_clip:
            raise ValueError(f"Speech Commands background WAV is shorter than one second: {name}")

    mfcc = MFCC(recipe["mfcc"], recipe["sample_rate"], samples_per_clip)
    splits, labels, bundles, silence_by_split = {}, {}, {}, {}
    official_word_counts = {}
    for split in SPLITS:
        word_ids = {sample_id: sample_id.split("/", 1)[0] for sample_id in official[split]}
        official_word_counts[split] = dict(sorted(Counter(word_ids.values()).items()))
        missing = words.keys() - official_word_counts[split].keys()
        if missing:
            raise ValueError(f"Speech Commands {split} lacks target words: {', '.join(sorted(missing))}")
        targets = {sample_id: words[word] for sample_id, word in word_ids.items() if word in words}
        count = (len(targets) + 9) // 10
        candidates = [sample_id for sample_id, word in word_ids.items() if word not in words]
        namespace = split_recipe["unknown_namespace"].replace("<split>", split)
        unknown = ordered_split_ids(namespace, candidates)[:count]
        if len(unknown) != count:
            raise ValueError(f"Speech Commands {split} has too few unknown-word candidates")

        silence = {}
        for index in range(count):
            sample_id = f"silence/{split}/{index:06d}"
            source = None
            if split != "train":
                name = noise_ids[split][0]
                offset_count = len(noise[name]) - samples_per_clip + 1
                offset = int.from_bytes(split_key("speech-silence-offset", sample_id), "big") % offset_count
                source = {"file": name, "offset": offset, "gain": recipe["silence"]["evaluation_gain"]}
            silence[sample_id] = source

        labels_by_id = dict(targets)
        labels_by_id.update(dict.fromkeys(unknown, unknown_label))
        labels_by_id.update(dict.fromkeys(silence, silence_label))
        samples = sorted(labels_by_id.items())
        splits[split] = [sample_id for sample_id, _ in samples]
        labels[split] = [label for _, label in samples]
        silence_by_split[split] = silence
        bundles[split] = SpeechCommands(extracted, samples, split, recipe, mfcc,
                                        {name: noise[name] for name in noise_ids[split]}, silence)

    archive_digest = None
    for directory in dict.fromkeys((root, extracted, extracted.parent)):
        archive = directory / ARCHIVE_NAME
        if archive.is_file():
            archive_digest = file_hash(archive)
            if archive_digest != ARCHIVE_SHA256:
                raise ValueError(f"Speech Commands archive SHA-256 mismatch: {archive}")
            break
    return finish(config, bundles, splits, inventory(extracted, [*paths, *audio_paths]), {
        "labels": labels,
        "official_speech_counts": official_counts,
        "official_word_counts": official_word_counts,
        "speakers": groups,
        "background_files": noise_ids,
        "silence": silence_by_split,
        "silence_rule": "silence/<split>/<index:06d>; SHA-256 speech-silence-offset, big-endian modulo valid starts",
        "training_silence_provenance": "file, offset and gain in the committed step event",
        "frontend": "periodic Hann, frame-first scipy rFFT, librosa HTK mel, natural log, scipy ortho DCT-II",
        "frontend_packages": {name: version(name) for name in ("numpy", "scipy", "librosa", "soundfile")},
        "official_archive_sha256_verified": archive_digest,
    }, manifest_root)
