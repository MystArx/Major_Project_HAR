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
MHEALTH from raw (after the gyroscope fix): 56 label segments, 10 subjects, windows (1940, 60, 6); 1D-CNN
seed-0 split, test subjects mhealth_05, mhealth_07; accuracy 0.8647, macro-F1 0.8602; run time 14.2 s.
(Before the fix: accuracy 0.7096, macro-F1 0.7197, 12.6 s; old log in `_before_mhealth_fix\logs\demo.txt`.)

## Results (`results/baselines/summary.csv`, mean ± population std over seeds 0–4; MHEALTH after the gyroscope fix)
| Dataset | 1D-CNN acc | 1D-CNN macro-F1 | LSTM acc | LSTM macro-F1 |
|---|---|---|---|---|
| UCI-HAR (updated) | 0.943 ± 0.023 | 0.936 ± 0.028 | 0.910 ± 0.032 | 0.899 ± 0.038 |
| WISDM 2019 | 0.805 ± 0.036 | 0.800 ± 0.043 | 0.731 ± 0.052 | 0.724 ± 0.054 |
| MHEALTH | 0.755 ± 0.102 | 0.743 ± 0.113 | 0.703 ± 0.043 | 0.650 ± 0.054 |
| PAMAP2 | 0.715 ± 0.049 | 0.686 ± 0.051 | 0.668 ± 0.037 | 0.632 ± 0.041 |

### Mean per-class F1
| Model | Dataset | WALKING | SITTING | STANDING | STAIRS |
|---|---|---|---|---|---|
| 1D-CNN | UCI-HAR (updated) | 0.998 | 0.870 | 0.878 | 0.999 |
| 1D-CNN | WISDM 2019 | 0.751 | 0.824 | 0.821 | 0.802 |
| 1D-CNN | PAMAP2 | 0.908 | 0.395 | 0.597 | 0.843 |
| 1D-CNN | MHEALTH | 1.000 | 0.451 | 0.563 | 0.957 |
| LSTM | UCI-HAR (updated) | 0.971 | 0.823 | 0.808 | 0.992 |
| LSTM | WISDM 2019 | 0.641 | 0.775 | 0.755 | 0.726 |
| LSTM | PAMAP2 | 0.926 | 0.297 | 0.469 | 0.837 |
| LSTM | MHEALTH | 0.989 | 0.099 | 0.591 | 0.921 |

Main confusions and per-seed detail: `docs/baseline_results.md`.

## Comparison with the earlier CPU reference run
Difference = this run − reference (mean over 5 seeds), from `logs/versions_and_reference_diff.txt`.

| Model | Dataset | acc (this / ref / diff) | macro-F1 (this / ref / diff) |
|---|---|---|---|
| 1D-CNN | UCI-HAR (updated) | 0.943 / 0.938 / +0.005 | 0.936 / 0.930 / +0.006 |
| 1D-CNN | WISDM 2019 | 0.805 / 0.807 / −0.002 | 0.800 / 0.805 / −0.005 |
| 1D-CNN | MHEALTH (after fix) | 0.755 / 0.773 / −0.018 | 0.743 / 0.746 / −0.003 |
| 1D-CNN | PAMAP2 | 0.715 / 0.716 / −0.001 | 0.686 / 0.693 / −0.007 |
| LSTM | UCI-HAR (updated) | 0.910 / 0.903 / +0.007 | 0.899 / 0.893 / +0.006 |
| LSTM | WISDM 2019 | 0.731 / 0.748 / −0.017 | 0.724 / 0.741 / −0.017 |
| LSTM | MHEALTH (after fix) | 0.703 / 0.642 / +0.061 | 0.650 / 0.616 / +0.034 |
| LSTM | PAMAP2 | 0.668 / 0.656 / +0.012 | 0.632 / 0.604 / +0.028 |

Note: the CLAUDE.md reference used the README MHEALTH columns (before the fix), so the MHEALTH rows compare
different inputs (MHEALTH diffs from `logs/mhealth_fix_comparison.txt`; others from
`logs/versions_and_reference_diff.txt`). For the three unchanged datasets, every difference is within
±0.028 and smaller than the corresponding seed std of this run. On MHEALTH after the fix, 1D-CNN is within
0.018 of the reference, and LSTM is higher (+0.061 acc, +0.034 macro-F1). The 1D-CNN > LSTM ordering holds
on all four datasets. The LSTM dataset ranking now differs from the reference: MHEALTH (0.703) is above
PAMAP2 (0.668) instead of below. Before the fix, MHEALTH differed from the reference by −0.011 / −0.007
(1D-CNN acc / macro-F1) and −0.021 / −0.051 (LSTM). Nothing was tuned.

## check_results (`logs/check_results.txt`)
All 40 runs `OK` (subjects disjoint; confusion-matrix total = saved test count = Core-4 test windows in
the processed data; accuracy and macro-F1 recomputed from the confusion matrix match). Final line:
`ALL CHECKS PASSED`. Re-run after the MHEALTH fix: again all 40 runs `OK`, `ALL CHECKS PASSED`.

## MHEALTH gyroscope fix
Done per `FIX_MHEALTH.md`. The MHEALTH README lists the left-ankle gyroscope as 0-based columns 8–10 and
the magnetometer as 11–13; the data shows they are swapped (our own analysis, no official erratum found).
Evidence, from the raw files (`logs/mhealth_column_check.txt`), mean vector magnitude:

| Activity | Cols 8–10 (as given) | Cols 11–13 × π/180 |
|---|---|---|
| STANDING | 0.9921 | 0.0170 |
| SITTING | 1.0061 | 0.0134 |
| LYING | 0.9098 | 0.0133 |
| WALKING | 0.9888 | 1.4822 |
| STAIRS | 1.0400 | 0.7117 |

Fix: in `src/loaders/mhealth.py`, gyroscope = 0-based columns 11–13 × π/180 (deg/s → rad/s);
accelerometer unchanged (5–7). CLAUDE.md Section 5 was updated to match. Backup of everything before the
fix: `_before_mhealth_fix\`.

Checks after rebuilding (`logs/preprocess_mhealth_fix.txt`): shape (1940, 60, 6), 0 NaN; counts unchanged
(WALKING 390, SITTING 390, STANDING 390, STAIRS 380, LYING 390); accelerometer channels, labels, subjects and
native labels identical to the backup (only gyro channels differ); STANDING mean |acc| unchanged at 9.857 m/s².
Mean |gyro| per window after the fix (rad/s): WALKING 1.418, STAIRS 0.698, SITTING 0.013, STANDING 0.017,
LYING 0.013 (`logs/gyro_scale_check.txt`, "after MHEALTH fix"). These match the FIX_MHEALTH.md reference values.
EDA counts unchanged. Only MHEALTH runs were redone (`logs/run_baselines_mhealth_fix.txt`); `summary.csv` still
has 8 rows and the 6 non-MHEALTH rows are identical to the backup; no non-MHEALTH result file was modified.
Determinism: re-running 1D-CNN / MHEALTH / seed 0 gave identical accuracy, macro-F1 and confusion matrix
(`logs/determinism_check_mhealth_fix.txt`).

Before / after (mean ± population std over 5 seeds; `logs/mhealth_fix_comparison.txt`):

| Model | Version | Accuracy | Macro-F1 | F1 WALKING | F1 SITTING | F1 STANDING | F1 STAIRS |
|---|---|---|---|---|---|---|---|
| 1D-CNN | before (cols 8–10) | 0.762 ± 0.126 | 0.739 ± 0.141 | 0.988 | 0.477 | 0.590 | 0.900 |
| 1D-CNN | after (cols 11–13) | 0.755 ± 0.102 | 0.743 ± 0.113 | 1.000 | 0.451 | 0.563 | 0.957 |
| LSTM | before (cols 8–10) | 0.621 ± 0.131 | 0.565 ± 0.104 | 0.904 | 0.003 | 0.540 | 0.812 |
| LSTM | after (cols 11–13) | 0.703 ± 0.043 | 0.650 ± 0.054 | 0.989 | 0.099 | 0.591 | 0.921 |

Main confusions (summed over 5 seeds, row-normalised; before from `_before_mhealth_fix\logs\confusions.txt`,
after from `logs/confusions_mhealth_fix.txt`):

| Model | Before | After |
|---|---|---|
| 1D-CNN | STANDING→SITTING 0.400, SITTING→STANDING 0.300, SITTING→STAIRS 0.200 | SITTING→STANDING 0.500, STANDING→SITTING 0.364, SITTING→STAIRS 0.100 |
| LSTM | SITTING→STANDING 0.800, STANDING→SITTING 0.200, SITTING→STAIRS 0.197 | SITTING→STANDING 0.800, STANDING→SITTING 0.205, SITTING→STAIRS 0.100 |

Compared with the FIX_MHEALTH.md CPU reference (macro-F1): after the fix 1D-CNN 0.743 vs 0.698 (+0.045),
LSTM 0.650 vs 0.692 (−0.042); before the fix 1D-CNN 0.739 vs 0.746 (−0.007), LSTM 0.565 vs 0.615 (−0.050).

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
| MHEALTH fix: demo rerun | 14.2 s (script's own timer) |
| MHEALTH fix: 10 MHEALTH baseline runs (GPU) | 15.7 s (script's timer) |

## Open points carried forward (see `docs/preprocessing_decisions.md`)
- Resolved: the MHEALTH gyroscope/magnetometer column swap (see "MHEALTH gyroscope fix" above).
- Gravity axis while standing: +x for UCI-HAR and PAMAP2, −y for MHEALTH, none dominant on average for WISDM.
- WISDM: no anti-aliasing filter for files recorded faster than 20 Hz (16 of 51 accelerometer files ≈ 50 Hz).
