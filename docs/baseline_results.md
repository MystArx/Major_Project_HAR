# Baseline results (within-dataset, subject-disjoint)

Source: `results/baselines/summary.csv` and `results/baselines/<model>/<dataset>/metrics_seed*.json`
(this laptop run, GPU). Core-4 classes (WALKING, SITTING, STANDING, STAIRS); test split = 20 % of
subjects; mean ± population std over seeds 0–4. All 40 runs passed `src.check_results`.

MHEALTH numbers are from the rerun after the gyroscope column fix (gyro = 0-based columns 11–13 × π/180;
see `docs/preprocessing_decisions.md`). The pre-fix MHEALTH results are kept in `_before_mhealth_fix\`
and compared in `docs/laptop_run_report.md`.

## Accuracy and macro-F1

| Dataset | 1D-CNN acc | 1D-CNN macro-F1 | LSTM acc | LSTM macro-F1 |
|---|---|---|---|---|
| UCI-HAR (updated) | 0.943 ± 0.023 | 0.936 ± 0.028 | 0.910 ± 0.032 | 0.899 ± 0.038 |
| WISDM 2019 | 0.805 ± 0.036 | 0.800 ± 0.043 | 0.731 ± 0.052 | 0.724 ± 0.054 |
| PAMAP2 | 0.715 ± 0.049 | 0.686 ± 0.051 | 0.668 ± 0.037 | 0.632 ± 0.041 |
| MHEALTH | 0.755 ± 0.102 | 0.743 ± 0.113 | 0.703 ± 0.043 | 0.650 ± 0.054 |

The 1D-CNN has higher mean accuracy and macro-F1 than the LSTM on all four datasets.

## Mean per-class F1 (over 5 seeds)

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

## Main confusions (confusion matrices summed over 5 seeds, row-normalised)

From `logs/confusions.txt` (MHEALTH: `logs/confusions_mhealth_fix.txt`) /
`results/baselines/<model>/<dataset>/confusion_matrix.png`
(fraction of true-class windows predicted as the other class):

| Model | Dataset | Largest confusions |
|---|---|---|
| 1D-CNN | UCI-HAR | STANDING→SITTING 0.140, SITTING→STANDING 0.101 |
| 1D-CNN | WISDM 2019 | WALKING→STAIRS 0.318, STANDING→SITTING 0.164, SITTING→STANDING 0.162 |
| 1D-CNN | PAMAP2 | SITTING→STANDING 0.511, STANDING→SITTING 0.328, WALKING→STAIRS 0.116 |
| 1D-CNN | MHEALTH | SITTING→STANDING 0.500, STANDING→SITTING 0.364, SITTING→STAIRS 0.100 |
| LSTM | UCI-HAR | STANDING→SITTING 0.239, SITTING→STANDING 0.097 |
| LSTM | WISDM 2019 | WALKING→STAIRS 0.379, STANDING→SITTING 0.230, SITTING→STANDING 0.183 |
| LSTM | PAMAP2 | SITTING→STANDING 0.678, STANDING→SITTING 0.456, STAIRS→WALKING 0.129 |
| LSTM | MHEALTH | SITTING→STANDING 0.800, STANDING→SITTING 0.205, SITTING→STAIRS 0.100 |

What the numbers show:
- The dominant error everywhere except WISDM is between the two static postures, SITTING and STANDING.
  It is largest for the ankle-worn datasets (PAMAP2, MHEALTH).
- On WISDM 2019 the largest error is WALKING predicted as STAIRS.
- WALKING and STAIRS are near-perfect on UCI-HAR (F1 ≥ 0.97 for both models).
- MHEALTH has only 2 test subjects per split, and results vary with the split: 1D-CNN accuracy ranges
  from 0.625 (seed 4) to 0.875 (seed 1); LSTM from 0.625 (seed 4) to 0.743 (seed 3).
  On MHEALTH, WALKING and STAIRS are near-perfect for both models (F1 ≥ 0.92). LSTM SITTING F1 is 0.099:
  0.800 of SITTING windows are predicted as STANDING.
