# CLAUDE.md: build and run the HAR major project from scratch

## 0. Read this first

This folder is a B.Tech ECE major project (JIIT Noida):
**Cross-Domain Generalization in Wearable Human Activity Recognition**
(Yash Dev Tyagi, Madhuram Abhiyansh; supervisor Prof. Richa Gupta).

Your job is to **write all the code from scratch and run it on this laptop**, up to the current
checkpoint: four datasets prepared in one common format, and 1D-CNN and LSTM baselines evaluated
within each dataset on subject-disjoint splits. The exact specification is below. Follow it
exactly: the report and slides already describe this method, so do not change any decision
(sampling rate, window, labels, model layers, training settings, metrics) on your own.

- Machine: Dell G15 laptop, 16 GB RAM, NVIDIA GeForce RTX 3050, Windows.
- Project root: `C:\Major Project\Major Project 7th sem final`
- Datasets: the 4 UCI zip files in `datasets\` (do not modify, move or delete them):
  - `smartphone+based+recognition+of+human+activities+and+postural+transitions.zip` (UCI-HAR updated, UCI 341)
  - `wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip` (WISDM 2019, UCI 507)
  - `pamap2+physical+activity+monitoring.zip` (PAMAP2, UCI 231)
  - `mhealth+dataset.zip` (MHEALTH, UCI 319)

**If the root contains anything besides `datasets\` and `CLAUDE.md`** (for example `src\`, `docs\`,
`results\`, `README.md` from an earlier copy), do not use or read it. Move it into `_old_copy\`
and tell me. Everything must be written fresh.

### Working rules
- Work step by step (Section 9). After each step, tell me briefly what was done and what the checks showed.
- Never invent, estimate or hand-edit a number. Every number you report must come from a file or
  a command output produced in this run.
- If something in the data does not match this spec, or a step fails, stop, show me the evidence
  and ask. Do not quietly change the method to make it work.
- Do not download anything from the internet except Python packages. Do not delete files.
  Do not use git unless I ask.

---

## 1. Environment

1. Python 3.10+ in a virtual environment `.venv`.
2. Install PyTorch **with CUDA** (official PyTorch command for Windows + CUDA), then
   `numpy pandas scipy scikit-learn matplotlib`. Write `requirements.txt`.
3. Check `torch.cuda.is_available()` is `True`. If not, stop and tell me.
4. Use the GPU for training (`device = "cuda" if available else "cpu"`); move the model and every
   batch to the device; move outputs to CPU before NumPy. Set seeds with `torch.manual_seed`,
   `numpy.random.default_rng(seed)`, and `torch.backends.cudnn.deterministic = True`,
   `torch.backends.cudnn.benchmark = False`.

## 2. Code layout (create this)

```
src/config.py              all settings below, in one place
src/loaders/common.py      Segment dataclass + runs() helper
src/loaders/taxonomy.py    label maps (Section 4)
src/loaders/uci_hapt.py, wisdm2019.py, pamap2.py, mhealth.py
src/preprocess/pipeline.py resample + window + save .npz
src/eda/run_eda.py         class-distribution plots + summary table
src/models/cnn1d.py, lstm.py
src/training/splits.py     subject-disjoint splits with leakage asserts
src/training/train.py      training + evaluation for one model/dataset/seed
src/run_baselines.py       all models x datasets x seeds, summary
src/check_results.py       independent re-check of saved results
src/demo.py                short end-to-end demo on MHEALTH (one split)
data/raw/                  extracted datasets
data/processed/            <dataset>.npz
results/eda/, results/baselines/, logs/
docs/                      decisions + results write-ups
README.md
```
All scripts run from the root as modules, e.g. `python -m src.preprocess.pipeline`.

## 3. Settings (`src/config.py`)

| Setting | Value |
|---|---|
| DATASETS | `uci_hapt`, `wisdm2019`, `pamap2`, `mhealth` |
| Channels | acc_x, acc_y, acc_z (m/s²), gyro_x, gyro_y, gyro_z (rad/s) |
| PAMAP2 / MHEALTH body location | ankle |
| TARGET_HZ | 20 |
| WINDOW_SEC | 3.0 (= 60 samples) |
| OVERLAP | 0.5 (step 30 samples) |
| G | 9.80665 |
| CORE4 | WALKING, SITTING, STANDING, STAIRS |
| EXTENDED5 | CORE4 + LYING |
| SEEDS | 0, 1, 2, 3, 4 |
| SPLIT (fractions of subjects) | train 0.7, val 0.1, test 0.2 |
| MAX_EPOCHS / PATIENCE | 40 / 8 (early stopping on validation macro-F1) |
| BATCH_SIZE / LR / WEIGHT_DECAY | 128 / 1e-3 / 1e-4 |

## 4. Shared labels (`taxonomy.py`)

Upstairs and downstairs are merged into STAIRS (MHEALTH has no direction). All other activities are dropped.

| Shared | UCI-HAR (label id) | WISDM 2019 (letter) | PAMAP2 (id) | MHEALTH (id) |
|---|---|---|---|---|
| WALKING | 1 | A | 4 | 4 |
| STAIRS | 2 upstairs, 3 downstairs | C | 12 ascending, 13 descending | 5 |
| SITTING | 4 | D | 2 | 2 |
| STANDING | 5 | E | 3 | 1 |
| LYING | 6 | (none) | 1 | 3 |

Keep the dataset's own label name too (field `native`), e.g. WALKING_UPSTAIRS.

## 5. Loaders

Extract each zip into `data/raw/` (some zips contain another zip inside: extract that too). Each
loader returns a list of `Segment(dataset, subject, activity, native, fs, data)` where a segment
is one continuous recording of ONE subject doing ONE activity and `data` has shape (time, 6),
float32, acc in m/s² and gyro in rad/s. Subject ids are prefixed with the dataset name
(e.g. `mhealth_03`). `runs(labels)` yields (start, end, label) for each run of identical
consecutive labels.

**UCI-HAR updated** → `data/raw/UCI_HAPT/RawData/`. Files `acc_expXX_userYY.txt`,
`gyro_expXX_userYY.txt` (50 Hz, 3 columns each) and `labels.txt` (columns: exp, user, activity,
start, end; start/end are 1-based inclusive sample indices). Accelerometer is in g: multiply by
G. Gyroscope already rad/s. Truncate acc and gyro to the same length, then cut each labelled
row `[start-1 : end]` as one segment. fs = 50. Skip activity ids 7–12 (transitions).

**WISDM 2019** → `data/raw/WISDM_2019/wisdm-dataset/raw/phone/` (`accel/data_<id>_accel_phone.txt`,
`gyro/data_<id>_gyro_phone.txt`). Each line: `subject,activity_letter,timestamp_ns,x,y,z;`
(strip the trailing `;`, coerce to numeric, drop bad rows, strip spaces from the letter). Units
already m/s² and rad/s. Phone data only. The real sample spacing varies by file (≈20, 25 or
50 Hz) and acc/gyro timestamps are not aligned, so for each subject and each wanted activity:
sort by time and drop duplicate timestamps for each sensor; take the overlapping time span of
both sensors (skip if shorter than 3 s); build a uniform 20 Hz time grid over it
(`np.arange(t0, t1, 1/20)`); linearly interpolate (`np.interp`) each axis of both sensors onto the
grid; mark grid points that fall strictly inside a gap longer than 1.0 s in either sensor as bad;
keep every continuous run of good points of at least 3 s as its own segment with fs = 20. Skip a
subject if its gyro file is missing.

**PAMAP2** → find `Protocol/subject1*.dat` anywhere under `data/raw/PAMAP2/`. Space-separated,
100 Hz, 54 columns: col 1 = activity id; IMU blocks start at column offset hand 3, chest 20,
ankle 37. For the ankle use columns `[o+1, o+2, o+3]` (±16 g accelerometer, already m/s²) and
`[o+7, o+8, o+9]` (gyroscope, rad/s), with o = 37. Split each subject's file into runs of the
activity column; for runs with a wanted id: skip the run if more than 10% of its values are NaN,
otherwise linearly interpolate NaNs (both directions). fs = 100.

**MHEALTH** → `data/raw/MHEALTH/MHEALTHDATASET/mHealth_subject1.log … 10.log`, whitespace-separated,
50 Hz, 24 columns, label in column index 23 (0 = unlabelled). Left ankle unit: accelerometer =
column indices 5–7 (m/s², as given); gyroscope = column indices 11–13, in deg/s, multiplied by π/180
to get rad/s. The README lists 8–10 as gyroscope and 11–13 as magnetometer, but the data shows these
are swapped (see FIX_MHEALTH.md and `docs/preprocessing_decisions.md`). Split into label runs, keep
wanted labels. fs = 50.

## 6. Preprocessing (`pipeline.py`)

For every segment: resample to 20 Hz with `scipy.signal.resample_poly` using the rational factor
`Fraction(20/fs).limit_denominator(100)` (skip if fs is already 20); then cut windows of 60
samples with step 30 inside the segment only (drop the segment if shorter than 60). Save
`data/processed/<dataset>.npz` with `X` (N, 60, 6) float32, `y` shared label strings, `subject`,
`native`. **No normalisation here** (it is fitted on training subjects only, in training).

## 7. Models

**1D-CNN** (input (batch, time, channels), transpose to (batch, channels, time)):
Conv1d(6→64, k=7, padding=3) → BatchNorm → ReLU → MaxPool(2);
Conv1d(64→128, k=5, padding=2) → BatchNorm → ReLU → MaxPool(2);
Conv1d(128→256, k=3, padding=1) → BatchNorm → ReLU → AdaptiveAvgPool1d(1);
Flatten → Dropout(0.4) → Linear(256→C). With C = 4 this has **144,324** parameters.

**LSTM**: LSTM(input 6, hidden 128, 2 layers, batch_first, dropout 0.3) → final hidden state of
the top layer → Dropout(0.4) → Linear(128→C). With C = 4 this has **202,244** parameters.

Print both parameter counts and check they match.

## 8. Training and evaluation

**Splits** (`splits.py`): sort the unique subject ids, shuffle with `np.random.default_rng(seed)`,
then n_test = max(1, round(0.2·n)), n_val = max(1, round(0.1·n)); first n_test ids → test,
next n_val → val, rest → train. Return boolean window masks. Assert no subject is in two groups
and every window is in exactly one group.

**One run** (`train.py`, one model, one dataset, one seed), on Core-4 windows only (labels 0–3 in CORE4 order):
1. Per-channel z-score: mean and std over all time steps of **training** windows only
   (std + 1e-6); apply to all windows.
2. Class weights from training labels: `w_c = N / (C · N_c)`; `CrossEntropyLoss(weight=w)`.
3. AdamW(lr 1e-3, weight decay 1e-4); CosineAnnealingLR(T_max = 40) stepped once per epoch;
   gradient clipping at norm 1.0; batches of 128, shuffled each epoch with the seeded rng.
4. After each epoch compute validation macro-F1; keep the state with the best value; stop when it
   has not improved for 8 epochs (max 40).
5. Load the best state, predict the test windows, and save: accuracy, macro-F1, weighted-F1,
   best validation macro-F1, best epoch, epochs run, per-class precision/recall/F1/support,
   confusion matrix (labels 0–3), the split's subject lists and window counts, and the seed.

**All runs** (`run_baselines.py`): models {cnn, lstm} × 4 datasets × seeds 0–4 = 40 runs. Write
`results/baselines/<model>/<dataset>/metrics_seed<k>.json`, `model_seed0.pt` (state dict, class
names, normalisation mean/std), `confusion_matrix.png` (row-normalised, summed over the 5 seeds,
title "<Model> on <Dataset> (all seeds)", Blues colormap, values printed in cells), and
`results/baselines/summary.csv` with mean and std (`np.std`, population) over seeds of accuracy
and macro-F1, plus mean per-class F1. Display names: UCI-HAR (updated), WISDM 2019, PAMAP2,
MHEALTH, 1D-CNN, LSTM. Optional arguments filter by model/dataset, e.g. `python -m src.run_baselines cnn pamap2`.

**EDA** (`run_eda.py`): for each dataset a horizontal bar chart of windows per class
(Extended-5 order, counts printed on the bars, x-label "Number of 3 s windows at 20 Hz", title
"<Dataset>: windows per class") → `results/eda/<dataset>_class_dist.png`; and
`results/eda/dataset_summary.csv` with subjects, total windows, Core-4 windows, windows per class
and min/median/max windows per subject.

**Checks** (`check_results.py`), from the saved files only, for every one of the 40 runs:
train/val/test subjects disjoint; confusion-matrix total = saved test window count = number of
Core-4 windows of the test subjects in the processed data; accuracy and macro-F1 recomputed from
the confusion matrix equal the saved values (|diff| < 1e-9). Print OK/FAILED per run and
"ALL CHECKS PASSED" at the end.

**Demo** (`demo.py`): load MHEALTH from raw, preprocess, train the CNN on the seed-0 split, print
recordings/subjects found, window array shape, test subjects, accuracy, macro-F1, confusion matrix
and run time. It must not overwrite anything in `results/`.

## 9. Steps to follow

1. Environment (Section 1).
2. Extract datasets into `data/raw/` and write the four loaders. **Data checks** (print and show me):
   subjects per dataset, and for each dataset the mean acceleration magnitude during STANDING
   (must be close to 9.81 m/s²; units check).
3. Preprocessing → `.npz` files. **Checks**: shapes (N, 60, 6), no NaN, and these counts (they
   come from deterministic preprocessing, so they should match exactly; if not, stop and show me):

   | Dataset | Subjects | WALKING | SITTING | STANDING | STAIRS | LYING | All windows |
   |---|---|---|---|---|---|---|---|
   | UCI-HAR (updated) | 30 | 1439 | 1515 | 1662 | 2460 | 1646 | 8722 |
   | WISDM 2019 | 51 | 6022 | 6024 | 6022 | 5902 | 0 | 23970 |
   | PAMAP2 | 8 (subject 109 has none of these activities) | 1579 | 1221 | 1253 | 1432 | 1272 | 6757 |
   | MHEALTH | 10 | 390 | 390 | 390 | 380 | 390 | 1940 |

4. EDA.
5. Models: print parameter counts (must be 144,324 and 202,244).
6. Demo run (`python -m src.demo`), save its output to `logs/demo.txt`.
7. All 40 baseline runs. Save console output to `logs/run_baselines.txt` and record total time.
8. `python -m src.check_results` → must print ALL CHECKS PASSED. Save to `logs/check_results.txt`.
9. Write the docs (Section 10) and `README.md` (what the project is, layout, how to run).
10. Write `docs/laptop_run_report.md` and show me a summary in chat.

For reference only: an earlier run of this same method on another machine (CPU) gave these
test results (mean ± std over 5 seeds). Your GPU run will differ somewhat; report your own
numbers and the differences, do not tune anything to match:

| Dataset | 1D-CNN acc | 1D-CNN macro-F1 | LSTM acc | LSTM macro-F1 |
|---|---|---|---|---|
| UCI-HAR (updated) | 0.938 ± 0.023 | 0.930 ± 0.028 | 0.903 ± 0.043 | 0.893 ± 0.046 |
| WISDM 2019 | 0.807 ± 0.028 | 0.805 ± 0.029 | 0.748 ± 0.040 | 0.741 ± 0.046 |
| MHEALTH | 0.773 ± 0.126 | 0.746 ± 0.150 | 0.642 ± 0.141 | 0.616 ± 0.136 |
| PAMAP2 | 0.716 ± 0.075 | 0.693 ± 0.074 | 0.656 ± 0.025 | 0.604 ± 0.023 |

## 10. Docs to write

- `docs/preprocessing_decisions.md`: the decisions above and why: one accelerometer + gyroscope per
  dataset; ankle for PAMAP2/MHEALTH (both have acc + gyro there and at the wrist; MHEALTH's chest unit
  has no gyroscope); 20 Hz because WISDM is nominally 20 Hz; 3 s windows, 50% overlap; windows never
  cross segments; normalisation on training subjects only; WISDM's mixed real sampling rates and the
  interpolation approach; PAMAP2 NaN handling; known open points: (a) MHEALTH's readme says gyroscope
  in deg/s but its values look far smaller than PAMAP2's rad/s values, so the true scale is uncertain
  (it does not affect within-dataset results because of per-dataset normalisation); (b) sensor axes
  are not aligned between datasets (check which axis carries gravity while standing, per dataset,
  and report it from the data); (c) WISDM interpolation has no anti-aliasing filter for faster files.
- `docs/activity_taxonomy.md`: the label table in Section 4.
- `docs/baseline_results.md`: results tables from `summary.csv`, per-class F1, and the main
  confusions read from the confusion matrices (state only what the numbers show).
- `docs/laptop_run_report.md`: Python, PyTorch, CUDA versions and GPU name (printed, not guessed);
  data counts; results tables; per-class F1; check_results output; run time of each step;
  comparison with the reference table above.
