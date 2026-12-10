# Phase B — ToyCar data pipeline and sampler

The sampler lazily materializes the existing hash-seeded permutation once per epoch. A constant-time batch count is used for acknowledgement and bounds checks. Batch size, order, singleton merge, and the serialized `size`, `batch_size`, `seed`, `epoch`, and `cursor` fields follow the original contract. A new process reconstructs the epoch permutation from that state. It resumes at the committed cursor and restores the private iterator generator without consuming a second base-seed draw.

ToyCar now computes and holds each clip's contiguous FP32 log-mel frames once per split. Training constructs each 640-value window from five adjacent frames and returns an independent copy as its reconstruction target. Validation still reconstructs all windows per original clip, then computes mean per-machine ROC-AUC. The optional CLI setting `--processed-root` reuses uncompressed per-clip frame files across processes. Entries use a version tied to the frontend configuration, platform and audio/numeric software, plus the raw clip SHA-256. Files are written atomically and ZIP CRC detects corrupted members. The raw audio remains read-only. The cache and preprocessing fingerprints have separate roles. The scientific fingerprint still describes the frozen raw data and preprocessing.

The before benchmark imports the exact sampler and ToyCar loader from `f4b715b`. The after benchmark uses the same native Python, data, frozen batch 512, seed 0, and CPU optimizer. Regular benchmark steps use the training split, and score equivalence uses the validation split. The test split is included only in the feature and ID comparison.

[Phase B harnesses and evidence](../results/local-preparation-20261210/phase-b/)

## Mac CPU timings

| Measurement | Original | Optimized, cold | Optimized, warm |
| --- | ---: | ---: | ---: |
| Median 512-window batch, including Adam and sampler | 2.759 s | 1.404 s | 10.379 ms |
| Median loader time per batch | 2.692 s | 1.396 s | 3.928 ms |
| Median sampler commit | 53.662 ms | 1.208 µs | 0.833 µs |
| Full validation pass | 11.703 s | 10.482 s | 1.702 s |
| Process peak RSS | 707 MiB | — | 1,611 MiB |

The original and optimized cold samples use 8 updates each. The warm sample uses 80 updates after loading the compact training cache. The first update was omitted from each summary. The optimized warm median was about 266× faster than the original sample, including the sampler and update. The 4,000 training clips' frame arrays occupied 672 MiB. The 1,231 validation clips' arrays occupied another 207 MiB. The original implementation would need about 3.24 GiB just to keep the corresponding overlapping training windows expanded in memory.

M3 has 2,657 batches per epoch. Using the sampled mean batch time and the full measured validation pass, the original extrapolates to about 2.04 hours per epoch and 204 hours per seed. The optimized warm path projects to about 30.1 seconds per epoch, 50 minutes per seed, or 4 hours 11 minutes for five sequential seeds. Add the initial raw-data scan, about 20 seconds in the optimized run, and the one-time cache warm-up, validation warm-up, checkpoint writes, final test pass, and time for interruption or thermal effects. These are projections from bounded samples on the Mac CPU. The observed synthetic MPS update was slower for M3, and a T4 end-to-end comparison remains outstanding.

## Equivalence checks

The regenerated original and optimized manifests matched one another and the checked-in canonical manifest. Original and optimized feature values matched exactly for all 6,459 clips. All 1,231 validation clip scores and every per-machine AUC matched when both loaders evaluated the same frozen model instance. This was an equivalence probe on an untrained model. The replay matched the full-size window order from cursor 47 in epochs 0, 1, and 99, and 64 randomly selected real training windows had identical inputs and independent, identical reconstruction targets. A second dataset bundle reloaded all 4,000 training clip arrays from the versioned disk cache and matched every array, taking 3.02 seconds after the raw manifest build. The disk cache covering all three splits used about 1.1 GiB.

The real-data checkpoint test paused after update 3 and resumed in a fresh process. Its update-6 model, optimizer, scheduler, sampler, all global and private loader RNG state, source identity, and loss trace matched the reference run exactly. The focused cache, sampler, and checkpoint regressions passed. The first checkpoint regression attempt exposed a NumPy-array comparison error in the test helper. The corrected assertion compares arrays elementwise and passed on rerun.
