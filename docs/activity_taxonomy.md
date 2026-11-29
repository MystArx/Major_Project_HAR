# Activity taxonomy

All four datasets are mapped to one shared label set (`src/loaders/taxonomy.py`).
Upstairs and downstairs are merged into **STAIRS** because MHEALTH records stair climbing without a
direction. All other activities are dropped. Each window also keeps the dataset's own label name
(field `native`, e.g. `WALKING_UPSTAIRS`).

| Shared | UCI-HAR (label id) | WISDM 2019 (letter) | PAMAP2 (id) | MHEALTH (id) |
|---|---|---|---|---|
| WALKING | 1 | A | 4 | 4 |
| STAIRS | 2 upstairs, 3 downstairs | C | 12 ascending, 13 descending | 5 |
| SITTING | 4 | D | 2 | 2 |
| STANDING | 5 | E | 3 | 1 |
| LYING | 6 | (none) | 1 | 3 |

- **Core-4** = WALKING, SITTING, STANDING, STAIRS (present in all four datasets; used for the baselines,
  labels 0–3 in this order).
- **Extended-5** = Core-4 + LYING (WISDM 2019 has no lying activity).
- UCI-HAR activity ids 7–12 (postural transitions) are skipped.

Native names stored in `native`: UCI-HAR `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`,
`STANDING`, `LAYING`; WISDM `walking`, `stairs`, `sitting`, `standing`; PAMAP2 `walking`,
`ascending stairs`, `descending stairs`, `sitting`, `standing`, `lying`; MHEALTH `Walking`,
`Climbing stairs`, `Sitting and relaxing`, `Standing still`, `Lying down`.
