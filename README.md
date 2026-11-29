# Cross-Domain Generalization in Wearable Human Activity Recognition

B.Tech ECE major project, JIIT Noida. Yash Dev Tyagi, Madhuram Abhiyansh; supervisor Prof. Richa Gupta.

Four public wearable HAR datasets (UCI-HAR updated, WISDM 2019, PAMAP2, MHEALTH) are brought into one
common format (accelerometer + gyroscope, 6 channels, 20 Hz, 3 s windows with 50 % overlap, shared
activity labels). 1D-CNN and LSTM baselines are then evaluated **within each dataset** on
subject-disjoint train/val/test splits (5 seeds). This is the checkpoint before cross-dataset
experiments.

The original Phase 1 version of this repository is kept in `archive/phase1/`.

## Data
The datasets are **not included** in this repository. Download them from the UCI Machine Learning Repository:

- UCI-HAR (updated; Smartphone-Based Recognition of Human Activities and Postural Transitions): https://archive.ics.uci.edu/dataset/341
- WISDM 2019 (Smartphone and Smartwatch Activity and Biometrics): https://archive.ics.uci.edu/dataset/507
- PAMAP2 (Physical Activity Monitoring): https://archive.ics.uci.edu/dataset/231
- MHEALTH: https://archive.ics.uci.edu/dataset/319

Extract them into `data/raw/` as the loaders expect (WISDM and PAMAP2 contain an inner zip; extract that too):

| Dataset | Folder | Files the loader reads |
|---|---|---|
| UCI-HAR (updated) | `data/raw/UCI_HAPT/` | `RawData/acc_expXX_userYY.txt`, `RawData/gyro_expXX_userYY.txt`, `RawData/labels.txt` |
| WISDM 2019 | `data/raw/WISDM_2019/` | `wisdm-dataset/raw/phone/accel/*.txt`, `wisdm-dataset/raw/phone/gyro/*.txt` |
| PAMAP2 | `data/raw/PAMAP2/` | `PAMAP2_Dataset/Protocol/subject1*.dat` (found anywhere under `data/raw/PAMAP2/`) |
| MHEALTH | `data/raw/MHEALTH/` | `MHEALTHDATASET/mHealth_subject1.log` … `mHealth_subject10.log` |

## Layout
```
datasets/                  original UCI zip files (not included in the repo)
data/raw/                  extracted datasets
data/processed/            <dataset>.npz: X (N,60,6) float32, y, subject, native
src/config.py              all settings
src/loaders/               common.py (Segment, runs), taxonomy.py, one loader per dataset,
                           check_loaders.py (subject counts + units check)
src/preprocess/pipeline.py resample to 20 Hz, window, save .npz
src/eda/run_eda.py         class-distribution plots + dataset_summary.csv
src/models/                cnn1d.py (1D-CNN, also prints parameter counts), lstm.py
src/training/splits.py     subject-disjoint splits with leakage asserts
src/training/train.py      one model / dataset / seed
src/run_baselines.py       2 models x 4 datasets x 5 seeds, summary.csv
src/check_results.py       independent re-check of saved results
src/demo.py                short end-to-end demo on MHEALTH
results/eda/, results/baselines/   outputs
logs/                      console output of every step
docs/                      preprocessing decisions, taxonomy, baseline results, laptop run report
```

## How to run (Windows, from the project root)
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install numpy pandas scipy scikit-learn matplotlib
```
Extract the zips (and the inner zips of WISDM and PAMAP2) into `data/raw/UCI_HAPT`, `data/raw/WISDM_2019`,
`data/raw/PAMAP2`, `data/raw/MHEALTH`. Then:
```powershell
.\.venv\Scripts\python.exe -m src.loaders.check_loaders     # subjects + units check
.\.venv\Scripts\python.exe -m src.preprocess.pipeline       # -> data/processed/*.npz
.\.venv\Scripts\python.exe -m src.eda.run_eda               # -> results/eda/
.\.venv\Scripts\python.exe -m src.models.cnn1d              # parameter counts
.\.venv\Scripts\python.exe -m src.demo                      # quick demo (writes nothing to results/)
.\.venv\Scripts\python.exe -m src.run_baselines             # all 40 runs (filters: e.g. cnn pamap2)
.\.venv\Scripts\python.exe -m src.check_results             # must print ALL CHECKS PASSED
```

Results: `results/baselines/summary.csv`, `docs/baseline_results.md`, `docs/laptop_run_report.md`.
