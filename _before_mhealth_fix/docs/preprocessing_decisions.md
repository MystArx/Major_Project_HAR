# Preprocessing decisions

All settings live in `src/config.py`. Numbers quoted below come from `logs/data_checks.txt`,
`logs/preprocess.txt` and `logs/gyro_scale_check.txt` produced in this run.

## Sensors and body location
- **One tri-axial accelerometer + one tri-axial gyroscope per dataset**, 6 channels:
  acc_x, acc_y, acc_z (m/s²), gyro_x, gyro_y, gyro_z (rad/s). This is the sensor pair all four
  datasets share.
- **UCI-HAR (updated)** and **WISDM 2019**: the smartphone (waist / pocket). WISDM: phone files only
  (the watch is ignored).
- **PAMAP2 and MHEALTH: ankle.** Both have accelerometer + gyroscope at the ankle and at the wrist;
  MHEALTH's chest unit has no gyroscope, so the chest is not an option. The ankle is used for both so
  the two body-worn datasets use the same location.
  PAMAP2 ankle uses the ±16 g accelerometer (already m/s²) and the gyroscope (rad/s).

## Units
- UCI-HAR accelerometer is in g → multiplied by G = 9.80665. Gyroscope already rad/s.
- WISDM, PAMAP2: already m/s² and rad/s. MHEALTH: values used as given (see open point (a)).
- Units check (mean acceleration magnitude during STANDING, expected ≈ 9.81 m/s²):
  UCI-HAR 10.133, WISDM 2019 9.772, PAMAP2 9.957, MHEALTH 9.857.

## Sampling rate, windows
- **20 Hz** target, because WISDM 2019 is nominally 20 Hz (the lowest common rate); higher-rate data
  (50 Hz UCI-HAR/MHEALTH, 100 Hz PAMAP2) is downsampled with `scipy.signal.resample_poly`
  (rational factor `Fraction(20/fs).limit_denominator(100)`, which includes an anti-aliasing filter).
- **3 s windows (60 samples), 50 % overlap (step 30).**
- **Windows never cross segments.** A segment is one continuous recording of one subject doing one
  activity; windows are cut inside each segment only and segments shorter than 60 samples (after
  resampling) are dropped. So a window never mixes two activities, two subjects or a gap.
- **No normalisation in preprocessing.** Per-channel z-score statistics are fitted on the training
  subjects' windows only, inside each training run, and then applied to validation and test windows,
  so no information from test subjects leaks into training.

## WISDM 2019: mixed real sampling rates
The files are nominally 20 Hz but the actual timestamp spacing differs between files, and accelerometer
and gyroscope timestamps are not aligned. Median sampling rate per file, measured in this run
(`logs/wisdm_rates.txt`): accelerometer 26 files ≈20 Hz, 9 ≈25 Hz, 16 ≈50–51 Hz; gyroscope 33 files
≈20 Hz, 18 ≈25 Hz. For each subject and activity:
sort by time and drop duplicate timestamps per sensor; take the overlap of both sensors' time spans
(skip if < 3 s); build a uniform 20 Hz grid (`np.arange(t0, t1, 1/20)`); linearly interpolate each axis
of both sensors onto it; mark grid points strictly inside a gap > 1.0 s in either sensor as bad; keep each
continuous good run of ≥ 3 s as its own segment (fs = 20). Subjects without a gyro file are skipped.
Result: 51 subjects, 203 segments.

## PAMAP2: missing values
Each Protocol file is split into runs of the activity column. A run of a wanted activity is skipped if
more than 10 % of its six channel values are NaN; otherwise NaNs are linearly interpolated (in both
directions). Subject 109 has none of the shared activities, so 8 subjects remain.

## Known open points
**(a) MHEALTH gyroscope scale.** The MHEALTH readme gives the gyroscope in deg/s. The data here does not
behave like an angular rate in either unit. Mean |gyro| per window (from `logs/gyro_scale_check.txt`):

| Dataset | WALKING | STAIRS | SITTING | STANDING | LYING |
|---|---|---|---|---|---|
| UCI-HAR (rad/s) | 0.707 | 0.817 | 0.033 | 0.059 | 0.040 |
| WISDM 2019 (rad/s) | 1.800 | 1.568 | 0.081 | 0.118 | – |
| PAMAP2 (rad/s) | 2.935 | 2.301 | 0.080 | 0.105 | 0.075 |
| MHEALTH (as given) | 0.987 | 1.037 | 1.006 | 0.992 | 0.910 |

MHEALTH's values during walking are far smaller than PAMAP2's rad/s values, and its magnitude stays
close to 1.0 even while standing, sitting or lying (STANDING per-channel means: gyro_x −0.082,
gyro_y −0.664, gyro_z 0.252), where a true angular rate should be near zero as in the other three
datasets. The true scale/meaning is therefore uncertain. It does not affect within-dataset results,
because each dataset is normalised on its own training subjects, but it matters for cross-dataset
transfer.

**(b) Sensor axes are not aligned between datasets.** Mean acceleration per axis while STANDING
(`logs/data_checks.txt`):

| Dataset | acc_x | acc_y | acc_z | Gravity axis |
|---|---|---|---|---|
| UCI-HAR (updated) | 9.820 | −1.631 | −0.204 | +x |
| WISDM 2019 | −0.572 | −1.593 | −0.687 | none dominant on average (|acc| = 9.772, so phone orientation differs between subjects/recordings) |
| PAMAP2 (ankle) | 9.382 | −0.817 | −2.087 | +x |
| MHEALTH (ankle) | 0.881 | −9.693 | 1.091 | −y |

**(c) WISDM interpolation has no anti-aliasing filter.** Files sampled faster than 20 Hz are linearly
interpolated onto the 20 Hz grid without low-pass filtering first, so some aliasing is possible for those
files (unlike the other datasets, which go through `resample_poly`).
