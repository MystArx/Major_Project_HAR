# FIX_MHEALTH.md: correct the MHEALTH gyroscope columns and rerun MHEALTH

This task follows CLAUDE.md. All rules there still apply (no invented numbers, no deleting files,
stop and ask if something does not match). This file overrides CLAUDE.md **only** for the MHEALTH
column choice described below.

## The problem

The MHEALTH README says the left-ankle sensor is in columns (1-based):
6–8 acceleration, 9–11 gyroscope, 12–14 magnetometer. The current loader follows this and uses
0-based columns 5–10 (acc 5–7, "gyro" 8–10).

The data shows that the gyroscope and magnetometer columns are **swapped** in the files:

- 0-based columns 8–10 (README "gyro") have a magnitude of about 1.0 in every activity, including
  standing, sitting and lying. A gyroscope should read about 0 when the person is still (as in
  UCI-HAR, WISDM and PAMAP2). A constant-size vector is how a magnetometer behaves.
- 0-based columns 11–13 (README "magnetometer") are near 0 when still and grow with movement
  (walking < jogging < running). That is how a gyroscope behaves. Values are consistent with deg/s.
- The rate at which columns 8–10 change direction is explained by columns 11–13 used as an angular
  rate (strong correlation for all 10 subjects). The arm unit (cols 17–19 vs 20–22) shows the same.

## The fix

In `src/loaders/mhealth.py`, for the left ankle use:
- accelerometer: 0-based columns **5, 6, 7** (unchanged, m/s²)
- gyroscope: 0-based columns **11, 12, 13**, converted from deg/s to rad/s: **multiply by π/180**

Write a short comment in the loader explaining the swap and pointing to
`docs/preprocessing_decisions.md`. Also update the MHEALTH paragraph in CLAUDE.md Section 5 so the
spec matches the code. Change nothing else in the method, and nothing for the other three datasets.

## Steps

1. **Back up first.** Copy (do not move) these to `_before_mhealth_fix\` keeping their folder structure:
   `data\processed\mhealth.npz`, `results\baselines\cnn\mhealth\`, `results\baselines\lstm\mhealth\`,
   `results\baselines\summary.csv`, `results\eda\`, `logs\` (whole folder), `docs\` (whole folder).
   Never edit `_before_mhealth_fix\`.

2. **Evidence check, before changing code.** From the raw MHEALTH files, print a table of the mean
   vector magnitude per activity (STANDING, SITTING, LYING, WALKING, STAIRS) for 0-based columns
   8–10 and for columns 11–13 × π/180. Save to `logs/mhealth_column_check.txt`.
   Expected pattern: columns 8–10 ≈ 1.0 for every activity; columns 11–13 × π/180 near 0 for the
   three still postures and clearly higher for walking and stairs. If the data does not show this
   pattern, **stop and show me**; do not apply the fix.

3. **Apply the fix** (section above). Show me the diff.

4. **Rebuild MHEALTH:** `python -m src.preprocess.pipeline mhealth`. Checks (print them):
   - shape (1940, 60, 6), no NaN
   - counts unchanged: WALKING 390, SITTING 390, STANDING 390, STAIRS 380, LYING 390
   - accelerometer channels and labels identical to `_before_mhealth_fix\data\processed\mhealth.npz`
     (only channels 3–5 may differ)
   - mean |gyro| per activity, next to the same numbers for UCI-HAR, WISDM and PAMAP2; append to
     `logs/gyro_scale_check.txt` under a heading "after MHEALTH fix"
   - STANDING mean |acc| for MHEALTH (must be unchanged)

5. **Rerun EDA** (`python -m src.eda.run_eda`). MHEALTH counts must be unchanged.

6. **Rerun the demo** (`python -m src.demo`), save the output to `logs/demo.txt`
   (the old one is in the backup).

7. **Rerun only the MHEALTH baselines:** `python -m src.run_baselines cnn mhealth` and
   `python -m src.run_baselines lstm mhealth` (or one command if the script supports it).
   Append the console output to `logs/run_baselines_mhealth_fix.txt`.
   Afterwards check that `results/baselines/summary.csv` still has **all 8 rows**
   (2 models × 4 datasets) and that the UCI-HAR, WISDM and PAMAP2 rows are **unchanged** compared with
   the backup. If the script overwrote or dropped the other rows, stop and tell me.

8. **Run `python -m src.check_results`.** Must print ALL CHECKS PASSED for all 40 runs. Save to
   `logs/check_results.txt`.

9. **Determinism check:** rerun 1D-CNN / MHEALTH / seed 0 once more and confirm the result is identical.

10. **Update the docs** (numbers only from this run's files):
    - `docs/preprocessing_decisions.md`: replace open point (a) with a section
      "MHEALTH gyroscope and magnetometer columns are swapped", containing the evidence from step 2,
      the fix, and that this is our own analysis (the README lists them the other way round; we found
      no official erratum).
    - `docs/baseline_results.md`: update the MHEALTH rows, per-class F1 and main confusions.
    - `docs/laptop_run_report.md`: add a section "MHEALTH gyroscope fix" with a before/after table
      (accuracy, macro-F1 mean ± std, per-class F1, main confusions for both models), and update every
      other MHEALTH number in the report.

11. **Show me a summary in chat:** the evidence table, the before/after MHEALTH results for both models,
    the check_results outcome, and confirmation that the other three datasets were not touched.

## For reference only

A test of this exact fix on another machine (CPU) gave, on MHEALTH (mean ± std over 5 seeds):

| Version | 1D-CNN macro-F1 | LSTM macro-F1 |
|---|---|---|
| README columns (before) | 0.746 ± 0.149 | 0.615 ± 0.136 |
| Fixed columns (after) | 0.698 ± 0.082 | 0.692 ± 0.041 |

and mean |gyro| (rad/s) with the fix: STANDING 0.017, SITTING 0.013, LYING 0.013, WALKING 1.418,
STAIRS 0.698. The gyro values should match closely (same data, deterministic preprocessing).
The model results will differ somewhat on the GPU; report your own numbers and do not tune anything.
