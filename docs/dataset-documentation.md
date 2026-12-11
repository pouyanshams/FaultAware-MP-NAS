# Week 1 dataset documentation

The five campaigns used fixed splits. The manifest bundles contain ordered split IDs, class counts and preprocessing fingerprints. Samples are images for CIFAR-10, keyword examples for Speech Commands, clips for ToyCar, inertial windows for UCI HAR, and individual beats for MIT-BIH. [Split fingerprints and file SHA-256 values](../manifests/week1/verification.json)

| Model | Dataset and version | Total | Train | Validation | Test | Per-input tensor |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| M1 | [CIFAR-10, official Python batches](../manifests/phase2/cifar10/) | 60,000 | 45,000 | 5,000 | 10,000 | 3 × 32 × 32 |
| M2 | [Speech Commands V2, v0.02](../manifests/week1/speech_commands/) | 46,258 | 36,923 | 4,445 | 4,890 | 1 × 49 × 10 |
| M3 | [ToyADMOS ToyCar, DCASE 2020 Task 2 development v1.0](../manifests/phase2/toycar/) | 6,459 | 4,000 | 1,231 | 1,228 | 640 per window |
| M4 | [UCI HAR, original 2012 release](../manifests/phase2/uci_har/) | 10,299 | 5,899 | 1,453 | 2,947 | 9 × 128 |
| M5 | [MIT-BIH Arrhythmia, v1.0.0](../manifests/phase2/mitbih/) | 98,731 | 39,330 | 9,709 | 49,692 | 1 × 256 |

Image and inertial tensors are channels-first. Speech MFCCs are frame-first with a singleton audio channel, and MIT-BIH has a singleton lead dimension. ToyCar evaluation uses a variable number of windows per clip. The Speech Commands preflight recorded finite FP32 features for representatives of all 12 configured classes and real batches of shape `100 × 1 × 49 × 10` in each split. [Recorded real-input checks](../manifests/week1/verification.json)

## Per-class sample counts

Each count vector follows the class order shown. ToyCar counts clips by label, including an explicit zero anomalous training clips. The model trains on normal windows and evaluates one score per clip. Its split window totals are 1,360,000 train, 418,540 validation, and 417,520 test.

| Dataset | Class order | Train | Validation | Test |
| --- | --- | --- | --- | --- |
| CIFAR-10 | airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck | 4,500 each | 500 each | 1,000 each |
| Speech Commands V2 | yes, no, up, down, left, right, on, off, stop, go, unknown, silence | 3,228, 3,130, 2,948, 3,134, 3,037, 3,019, 3,086, 2,970, 3,111, 3,106, 3,077, 3,077 | 397, 406, 350, 377, 352, 363, 363, 373, 350, 372, 371, 371 | 419, 405, 425, 406, 412, 396, 396, 402, 411, 402, 408, 408 |
| ToyADMOS ToyCar | normal, anomaly | 4,000, 0 | 700, 531 | 700, 528 |
| UCI HAR | WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING | 966, 868, 800, 1,029, 1,106, 1,130 | 260, 205, 186, 257, 268, 277 | 496, 471, 420, 491, 532, 537 |
| MIT-BIH | N, S, V, F, Q | 34,717, 810, 3,388, 409, 6 | 9,496, 6, 202, 3, 2 | 44,240, 1,837, 3,220, 388, 7 |

## Sources, splits, and preprocessing

- **CIFAR-10.** The split seed ranks each official training class and assigns 500 images per class to validation. The 10,000 official test images remain the test split. RGB values are scaled to [0, 1] and standardized using training-only channel statistics. Training uses a random crop with four pixels of padding and horizontal flips. [Official CIFAR-10 dataset](https://cave.cs.toronto.edu/kriz/cifar.html) · [CIFAR-10 manifest](../manifests/phase2/cifar10/manifest.json)
- **Speech Commands V2.** The official lists and their complement assigned 84,843 raw speech files to train, 9,981 to validation and 11,005 to test. The split has no shared speakers. Six background-noise files are assigned in a 4/1/1 split. Mono 16 kHz waveforms are cropped or right-padded to one second. The frontend uses 40 ms Hann frames, 20 ms hops, a 1,024-point FFT, and 40 HTK mel bands. A log transform and DCT-II yield the first 10 MFCCs, including coefficient zero, at 49 frame positions. Time shifting and background-noise mixing apply to training. Deterministic selection adds the unknown and silence classes. The inventory records every speech path and SHA-256 for the 42,402 selected speech WAVs, the six noise files and the two official lists. The CPU preflight checked path existence and the audit found zero byte-identical selected speech contents across split pairs. [Warden, Speech Commands](https://arxiv.org/abs/1804.03209) · [Official v0.02 corpus archive](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) · [Production manifest and splits](../manifests/week1/speech_commands/)
- **ToyCar.** Four machine IDs contribute normal-only training clips. Development evaluation clips are split by machine ID and normal/anomaly label before windowing. The 16 kHz log-mel frontend uses a 1,024-point FFT, a 512-sample hop, and 128 mel bands. Five consecutive frames are concatenated in chronological order into a 640-element input, advancing by one frame. [DCASE 2020 development dataset, Zenodo](https://zenodo.org/records/3678171) · [ToyCar manifest](../manifests/phase2/toycar/manifest.json)
- **UCI HAR.** Subjects 1, 11, 21 and 28 form validation from the official development group. The other 17 train, and the 9 official test subjects form the held-out split. The loader uses 128 samples at 50 Hz across nine channels for body acceleration, angular velocity, and total acceleration. Channel standardization uses training subjects only. [UCI dataset](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) · [UCI HAR manifest](../manifests/phase2/uci_har/manifest.json)
- **MIT-BIH.** Training uses 17 DS1 records and validation uses 101, 109, 115 and 215. The 22 DS2 records form the test split. Records 102, 104, 107 and 217 are excluded for pacing. Record 201 is excluded because it shares a patient with DS2 record 202. The loader selects MLII at 360 Hz, applies a 0.5–40 Hz Butterworth band-pass filter to the full record, and extracts a 256-sample window starting 90 samples before each annotated R peak. Each beat is z-normalized and mapped to N, S, V, F, or Q. [PhysioNet corpus](https://physionet.org/content/mitdb/1.0.0/) · [PhysioNet record directory](https://physionet.org/content/mitdb/1.0.0/mitdbdir/) · [MIT-BIH manifest](../manifests/phase2/mitbih/manifest.json)

The split files use SHA-256 for the exact file bytes. A separate split fingerprint hashes the ordered split IDs in canonical JSON. The preprocessing fingerprint covers the recipe, manifest details and recorded raw inventory. Speech Commands split files are distributed as gzip-compressed JSON, with both the publication checksums and the original uncompressed checksums recorded. [Publication checksums](../results/week1/SHA256SUMS.txt) · [Uncompressed checksums and split fingerprints](../manifests/week1/verification.json)

## Speech Commands inventory and archive provenance

The production inventory has 105,837 paths. The official split counts cover 105,829 speech WAVs. The remaining eight entries comprise six background-noise WAVs and two official split lists.

| Path | Role |
| --- | --- |
| `_background_noise_/doing_the_dishes.wav` | Training noise |
| `_background_noise_/dude_miaowing.wav` | Test noise |
| `_background_noise_/exercise_bike.wav` | Validation noise |
| `_background_noise_/pink_noise.wav` | Training noise |
| `_background_noise_/running_tap.wav` | Training noise |
| `_background_noise_/white_noise.wav` | Training noise |
| `testing_list.txt` | Official test split list |
| `validation_list.txt` | Official validation split list |

All 105,837 inventory paths are unique, relative, and free of traversal components. The 42,410 stored SHA-256 values cover 42,402 selected speech WAVs and the eight entries above. The other 63,427 speech entries record paths. Every speech ID in the production splits resolves to an inventory WAV. The 3,856 generated silence IDs are recorded in the manifest's silence map, with validation and test examples pointing to noise in their own split. Sample IDs are unique within each split and disjoint across splits. [Production manifest and splits](../manifests/week1/speech_commands/) · [Verification record](../manifests/week1/verification.json)

The December 5 dataset-preparation record reports verification of the official `speech_commands_v0.02.tar.gz` against SHA-256 `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58`. The M2 production notebook used the bounded loader on mounted extracted files. That loader skipped the archive lookup and hash step, so `details.official_archive_sha256_verified` is `null` in the original production manifest. The publication preserves that manifest byte for byte when decompressed. The production campaign export has its own archive receipt. [Dataset-preparation record](../kaggle/manifests/speech_commands_v2-manifest.json) · [M2 campaign export receipt](../results/week1/m2/export-verification.json)

## Data sizes

| Dataset | Source or preserved input archive (bytes) | Bytes represented by sized loader-inventory entries |
| --- | ---: | ---: |
| CIFAR-10 | 170,498,071 | 186,214,026 |
| Speech Commands V2 | 2,428,923,189 | 1,334,250,274 |
| ToyADMOS ToyCar | 1,816,443,231 | 2,273,852,196 |
| UCI HAR | 60,999,314 | 190,065,234 |
| MIT-BIH | 77,030,320 | 93,917,915 |

The first size column uses the recorded official or preserved source archives, including the inner UCI HAR ZIP that the loader checks. The second column describes the actual inventory coverage. For Speech Commands it totals the byte sizes recorded for 42,402 selected speech WAVs. The six noise files and the two split lists also have checksums, with no byte sizes in that inventory. Some inventory entries for the other datasets include a loader-verified ZIP.

The original M2 JSON bytes can be recovered with `gzip -dc`. The verification record contains their exact uncompressed SHA-256. The publication checksum list verifies the compressed files as proposed.

```bash
python scripts/week1_datasets.py
shasum -a 256 -c results/week1/SHA256SUMS.txt
```
