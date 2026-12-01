# Prediction speed

[← Back to README](../README.md)

Most of a trace's time is the nnU-Net prediction of each step's crop. How it is limited depends on the model:

- **Large patches** (aorta models, e.g. an 80³ patch with 5 stages) are limited by GPU arithmetic. A typical crop is one tile, predicted 8 times (nnU-Net's mirror test-time augmentation). A crop several patches wide is 64 tiles or more, each predicted 8 times. Only fewer forward passes make it faster: less mirroring, less tile overlap, or a faster GPU.
- **Small patches** (coronary models, e.g. 14³ with 2 stages) are limited by per-call overhead. nnU-Net sends one tile and one mirror flip to the network at a time, so a crop is 64–512 tiny calls. Batching them is much faster, with the same result.

## Options

All are off by default and apply to tracing and to the SeqSeg+ sweep.

| flag (`run single` and `run continue`: also with hyphens) | config key | effect | result |
|---|---|---|---|
| `--batched_predict` | `BATCHED_PREDICT` | Puts all tiles of a crop and their mirror flips into batched forward passes. Also loads the weights once (single fold), caches the gaussian, and skips nnU-Net's two device cache flushes per call | the same as nnU-Net to float rounding (probability differences ≲ 3e-4) |
| `--tta {all,xy,none}` | `TTA` | Mirror flips averaged: `all` 8 passes (default), `xy` 4 (last two array axes), `none` 1 | changes |
| `--tile_step_size S` | `TILE_STEP_SIZE` | Tile overlap as a fraction of the patch (default 0.5). At 0.75 a crop of 2.5 patches drops from 64 tiles to 27. Only crops larger than one patch are affected | changes |
| `--time_log` | `TIME_LOG` | Writes `timing.json` in each case folder: wall time per trace stage | — |
| — | `PREDICT_BATCH_VOXELS` | Network input voxels per batch with `--batched_predict` (default 2¹⁹: one 80³ tile, or ~190 tiles of 14³) | — |

The flags are written to the run's config, so `run continue` keeps them. Flags given to `run continue` replace the saved values for that continuation.

`--tta` and `--tile_step_size` change the segmentation. Check them against your data before using them for results.

## Measured (Apple M-series, MPS)

`python -m seqseg.scripts.bench_predict --model-folder … --spacing … --sides …` times one crop through `predict_single_npy_array`. It runs plain nnU-Net, then each option. The Dice is the segmentation against plain nnU-Net on a synthetic crop, so it's a rough check, not an accuracy result.

Coronary, `Dataset004` (14³ patch, 2 stages), crops at 0.3 mm:

| crop side | nnU-Net | batched | `tta none` | batched + `tta none` | `tile step 0.75` |
|---|---|---|---|---|---|
| 20 | 0.180 s | 0.017 s (10.8×) | 0.047 s (3.8×) | 0.006 s (31×) | 0.180 s (1.0×) |
| 33 | 0.883 s | 0.117 s (7.6×) | 0.175 s (5.1×) | 0.018 s (49×) | 0.416 s (2.1×) |

Batched matches nnU-Net to a probability difference of 3e-4 with an identical segmentation.

Aorta, `Dataset049` (80³ patch, 5 stages), crops at 0.0395 cm:

| crop side | nnU-Net | batched | `tta none` | `tta xy` | batched + `tta none` | `tile step 0.75` |
|---|---|---|---|---|---|---|
| 25 | 0.51 s | 0.36 s (1.4×) | 0.16 s (3.2×) | 0.31 s (1.6×) | 0.057 s (8.9×) | 0.51 s (1.0×) |
| 43 | 0.59 s | 0.75 s (0.8×) | 0.26 s (2.3×) | 0.42 s (1.4×) | 0.11 s (5.2×) | 0.77 s (0.8×) |
| 152 | 46 s | 52 s (0.9×) | 8.1 s (5.7×) | 26 s (1.8×) | 7.4 s (6.2×) | 22 s (2.1×) |

At sides 25 and 43 the crop is one tile, so `tile step 0.75` runs the same code as plain nnU-Net. Its spread (1.0×, 0.8×) shows the timing noise (about ±25 %): batching alone doesn't change the aorta's speed. Without mirroring, batched mode removes most of the per-call overhead. Synthetic-crop Dice against plain nnU-Net: `tta xy` 0.99–1.0, `tta none` 0.97–0.98, `tile step 0.75` 0.96 on the large crop.

In whole traces (the step logs of a 400-step aorta run and a 300-step coronary run), prediction was 92 % and 67 % of the step time. The rest of a step (crop, components, surface, local centerline, assembly) is 0.04–0.05 s. About 15–25 % of the trace wall time falls between steps (failed steps, branch ends, assembly flushes). `--time_log` splits it up. The sweep centerline at the start of SeqSeg+ is a fixed 1–1.5 minutes per case.

## Whole runs

SeqSeg+ for 200 steps on MPS, with the sweep loaded from an earlier run (`--global_seg_dir`), so the times cover the sweep centerline and the trace. Distance is from the output surface to the ground-truth surface. The median is used because vessels outside the ground-truth model inflate the mean.

| | aorta, nnU-Net | aorta, batched | aorta, batched + `tta none` | coronary, nnU-Net | coronary, batched | coronary, batched + `tta none` |
|---|---|---|---|---|---|---|
| whole run | 1220 s | 1170 s | 356 s | 362 s | 233 s | 265 s |
| trace | 1054 s | 999 s | 196 s | 210 s | 102 s | 111 s |
| network | 856 s | 791 s | 57 s | 103 s | 13 s | 4 s |
| median distance to ground truth | 0.58 mm | 0.58 mm | 0.58 mm | 0.163 mm | 0.163 mm | 0.162 mm |
| Dice vs nnU-Net run | — | 1.000 | 0.970 | — | 1.000 | 0.971 |

The cases are a VMR abdominal aortic aneurysm (`Dataset049`, 0.0395 cm grid) and ASOCA Normal_1 (`Dataset004`, 0.3 mm grid). Batched runs trace exactly the same steps as plain nnU-Net. Without mirroring the path changes slightly; on these two cases the surface stayed as close to the ground truth. That is one case each: check `--tta none` on your test set before using it for results. On the coronary run, the remaining trace time is the per-step local centerline (~50 s) and the assembly (~15 s).

A CUDA GPU speeds up the aorta models without any option. nnU-Net also uses mixed precision there; it does not on MPS, and fp16 gave no speed-up on MPS here.
