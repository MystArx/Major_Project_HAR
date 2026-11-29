# Laptop run report

Full from-scratch build and run of the project on the Dell G15 (Windows 11, RTX 3050), run date 2026-11-29.
Every number below is copied from a file in `logs/` or `results/` produced in this run.

## Setup notes
- At the start the project root held only `CLAUDE.md` and the four UCI zips (loose in the root).
  The zips were moved (not modified) into `datasets\`. There was no other pre-existing content, so
  `_old_copy\` was not needed. All four zips opened as valid archives.
- WISDM and PAMAP2 zips contain an inner zip; both were extracted too.

## Software and hardware (printed, `logs/versions_and_reference_diff.txt`)
| Item | Value |
|---|---|
| Python | 3.10.0 |
| PyTorch | 2.6.0+cu124 |
| CUDA (PyTorch build) | 12.4 |
| cuDNN | 90100 |
| `torch.cuda.is_available()` | True |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| NVIDIA driver (nvidia-smi) | 581.95 |
| numpy / scipy / scikit-learn / pandas / matplotlib | 2.2.6 / 1.15.3 / 1.7.2 / 2.3.3 / 3.10.9 |

Training ran on `cuda` (printed at the start of `logs/run_baselines.txt`). cuDNN deterministic mode is on;
re-running 1D-CNN / PAMAP2 / seed 0 twice gave identical results to the saved run
(acc 0.7721063982746226, `logs/determinism_check.txt`).

## Data checks (`logs/data_checks.txt`)
| Dataset | Subjects | Segments | fs (Hz) | STANDING mean \|acc\| (m/s²) |
|---|---|---|---|---|
| UCI-HAR (updated) | 30 | 856 | 50 | 10.133 |
| WISDM 2019 | 51 | 203 | 20 (after grid interpolation) | 9.772 |
| PAMAP2 | 8 | 65 | 100 | 9.957 |
| MHEALTH | 10 | 56 | 50 | 9.857 |

## Window counts (`logs/preprocess.txt`), all match the specification table exactly
| Dataset | Subjects | WALKING | SITTING | STANDING | STAIRS | LYING | All windows |
|---|---|---|---|---|---|---|---|
| UCI-HAR (updated) | 30 | 1439 | 1515 | 1662 | 2460 | 1646 | 8722 |
| WISDM 2019 | 51 | 6022 | 6024 | 6022 | 5902 | 0 | 23970 |
| PAMAP2 | 8 | 1579 | 1221 | 1253 | 1432 | 1272 | 6757 |
| MHEALTH | 10 | 390 | 390 | 390 | 380 | 390 | 1940 |

All arrays (N, 60, 6) float32, 0 NaN. Windows per subject (min / median / max, `results/eda/dataset_summary.csv`):
UCI-HAR 237 / 288.5 / 349; WISDM 354 / 472 / 476; PAMAP2 796 / 828 / 897; MHEALTH 186 / 195 / 195.

## Model parameter counts (`logs/param_counts.txt`)
1D-CNN 144,324 (expected 144,324, MATCH); LSTM 202,244 (expected 202,244, MATCH).

## Demo (`logs/demo.txt`)
MHEALTH from raw: 56 label segments, 10 subjects, windows (1940, 60, 6); 1D-CNN seed-0 split, test subjects
mhealth_05, mhealth_07; accuracy 0.7096, macro-F1 0.7197; run time 12.6 s.

## Results (`results/baselines/summary.csv`, mean ± population std over seeds 0–4)
| Dataset | 1D-CNN acc | 1D-CNN macro-F1 | LSTM acc | LSTM macro-F1 |
|---|---|---|---|---|
| UCI-HAR (updated) | 0.943 ± 0.023 | 0.936 ± 0.028 | 0.910 ± 0.032 | 0.899 ± 0.038 |
| WISDM 2019 | 0.805 ± 0.036 | 0.800 ± 0.043 | 0.731 ± 0.052 | 0.724 ± 0.054 |
| MHEALTH | 0.762 ± 0.126 | 0.739 ± 0.141 | 0.621 ± 0.131 | 0.565 ± 0.104 |
| PAMAP2 | 0.715 ± 0.049 | 0.686 ± 0.051 | 0.668 ± 0.037 | 0.632 ± 0.041 |

### Mean per-class F1
| Model | Dataset | WALKING | SITTING | STANDING | STAIRS |
|---|---|---|---|---|---|
| 1D-CNN | UCI-HAR (updated) | 0.998 | 0.870 | 0.878 | 0.999 |
| 1D-CNN | WISDM 2019 | 0.751 | 0.824 | 0.821 | 0.802 |
| 1D-CNN | PAMAP2 | 0.908 | 0.395 | 0.597 | 0.843 |
| 1D-CNN | MHEALTH | 0.988 | 0.477 | 0.590 | 0.900 |
| LSTM | UCI-HAR (updated) | 0.971 | 0.823 | 0.808 | 0.992 |
| LSTM | WISDM 2019 | 0.641 | 0.775 | 0.755 | 0.726 |
| LSTM | PAMAP2 | 0.926 | 0.297 | 0.469 | 0.837 |
| LSTM | MHEALTH | 0.904 | 0.003 | 0.540 | 0.812 |

Main confusions and per-seed detail: `docs/baseline_results.md`.

## Comparison with the earlier CPU reference run
Difference = this run − reference (mean over 5 seeds), from `logs/versions_and_reference_diff.txt`.

| Model | Dataset | acc (this / ref / diff) | macro-F1 (this / ref / diff) |
|---|---|---|---|
| 1D-CNN | UCI-HAR (updated) | 0.943 / 0.938 / +0.005 | 0.936 / 0.930 / +0.006 |
| 1D-CNN | WISDM 2019 | 0.805 / 0.807 / −0.002 | 0.800 / 0.805 / −0.005 |
| 1D-CNN | MHEALTH | 0.762 / 0.773 / −0.011 | 0.739 / 0.746 / −0.007 |
| 1D-CNN | PAMAP2 | 0.715 / 0.716 / −0.001 | 0.686 / 0.693 / −0.007 |
| LSTM | UCI-HAR (updated) | 0.910 / 0.903 / +0.007 | 0.899 / 0.893 / +0.006 |
| LSTM | WISDM 2019 | 0.731 / 0.748 / −0.017 | 0.724 / 0.741 / −0.017 |
| LSTM | MHEALTH | 0.621 / 0.642 / −0.021 | 0.565 / 0.616 / −0.051 |
| LSTM | PAMAP2 | 0.668 / 0.656 / +0.012 | 0.632 / 0.604 / +0.028 |

All 1D-CNN means are within 0.011 of the reference; LSTM differences are larger (up to −0.051 macro-F1 on
MHEALTH), and every difference is smaller than the corresponding seed std of this run. The ranking of
datasets and the 1D-CNN > LSTM ordering are the same as in the reference. Nothing was tuned.

## check_results (`logs/check_results.txt`)
All 40 runs `OK` (subjects disjoint; confusion-matrix total = saved test count = Core-4 test windows in
the processed data; accuracy and macro-F1 recomputed from the confusion matrix match). Final line:
`ALL CHECKS PASSED`.

## Run time per step
| Step | Time |
|---|---|
| 1. venv + PyTorch CUDA + packages install | > 600 s (exceeded the 10-min foreground limit and finished in the background; exact time not recorded) |
| 2. Load all four datasets + data checks | 110.6 s |
| 3. Preprocessing (load + resample + window + save) | 80.1 s |
| 4. EDA | 2.8 s |
| 5. Parameter counts | 4.7 s |
| 6. Demo | 12.6 s (script's own timer) |
| 7. All 40 baseline runs (GPU) | 281.0 s (script's timer; 285.1 s wall time including startup) |
| 8. check_results | 1.3 s |

## Open points carried forward (see `docs/preprocessing_decisions.md`)
- MHEALTH "gyroscope" channels have magnitude ≈ 1.0 in every activity, including standing, sitting and
  lying (≈ 0.03–0.12 rad/s for the other datasets when still), so their unit/meaning is uncertain.
- Gravity axis while standing: +x for UCI-HAR and PAMAP2, −y for MHEALTH, none dominant on average for WISDM.
- WISDM: no anti-aliasing filter for files recorded faster than 20 Hz (16 of 51 accelerometer files ≈ 50 Hz).
