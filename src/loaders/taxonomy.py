"""Shared activity labels (CLAUDE.md Section 4). Upstairs/downstairs merged into STAIRS."""

# native id -> (shared label, native name)
UCI_HAPT = {
    1: ("WALKING", "WALKING"),
    2: ("STAIRS", "WALKING_UPSTAIRS"),
    3: ("STAIRS", "WALKING_DOWNSTAIRS"),
    4: ("SITTING", "SITTING"),
    5: ("STANDING", "STANDING"),
    6: ("LYING", "LAYING"),
}

WISDM2019 = {
    "A": ("WALKING", "walking"),
    "C": ("STAIRS", "stairs"),
    "D": ("SITTING", "sitting"),
    "E": ("STANDING", "standing"),
}

PAMAP2 = {
    4: ("WALKING", "walking"),
    12: ("STAIRS", "ascending stairs"),
    13: ("STAIRS", "descending stairs"),
    2: ("SITTING", "sitting"),
    3: ("STANDING", "standing"),
    1: ("LYING", "lying"),
}

MHEALTH = {
    4: ("WALKING", "Walking"),
    5: ("STAIRS", "Climbing stairs"),
    2: ("SITTING", "Sitting and relaxing"),
    1: ("STANDING", "Standing still"),
    3: ("LYING", "Lying down"),
}

TAXONOMY = {"uci_hapt": UCI_HAPT, "wisdm2019": WISDM2019, "pamap2": PAMAP2, "mhealth": MHEALTH}
