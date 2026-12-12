"""
Step 5: Pick a sample of cells to review by hand.

The question: when OUR model finds a mine that Earth Index missed, is it right?
That is the only part of the map where the model claims something new, so it is
the only part where checking by eye tells us something Earth Index can't.

A few cells the model said NO to are mixed in as controls, and the order is
shuffled. During the review I then can't tell which is which, so I can't be
biased by knowing what the model thought (a blind review).

Round 1 checks the baseline model from step 3. Later rounds check the model that
step 7 retrained with my answers, on cells I have never reviewed before, which is
the only fair way to see whether retraining helped.

Usage:  python 05_select_sample.py [round]      (round defaults to 1)
Input:  data/cells.parquet, and earlier rounds' samples
Output: data/review_sample_round<N>.csv
"""
import os
import sys

import pandas as pd

from mining_model import (CELLS_FILE, MINE_THRESHOLD, read_round_number, reviewed_model_column,
                          sample_file)

NEW_FINDING_COUNT = 50
CONTROL_COUNT = 10
CONTROL_THRESHOLD = 0.1
SAMPLE_SEED = 42


def collect_reviewed_ids(round_number):
    """
    Collect the ids of every cell picked in earlier rounds.

    Args:
        round_number: the round about to be sampled.

    Returns:
        Set of cell ids that must not be reviewed again.
    """
    reviewed_ids = set()
    for earlier_round in range(1, round_number):
        earlier_file = sample_file(earlier_round)
        if not os.path.exists(earlier_file):
            raise FileNotFoundError(f"Round {earlier_round} is missing: {earlier_file}")
        reviewed_ids.update(pd.read_csv(earlier_file).id)

    return reviewed_ids


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    round_number = read_round_number("Pick cells to review by hand.")

    cells = pd.read_parquet(CELLS_FILE)
    probability_column = reviewed_model_column(round_number)
    if probability_column not in cells.columns:
        raise KeyError(f"{CELLS_FILE} has no {probability_column}; run step 7 for round "
                       f"{round_number - 1} first")
    probability = cells[probability_column]

    is_labelled = cells.is_earth_index_hit | cells.is_own_positive | cells.is_own_negative
    is_available = ~is_labelled & ~cells.id.isin(collect_reviewed_ids(round_number))

    new_findings = cells[(probability > MINE_THRESHOLD) & is_available]
    controls = cells[(probability < CONTROL_THRESHOLD) & is_available]
    print(f"Round {round_number}, model: {probability_column}")
    print(f"Model finds mines that Earth Index missed (not yet reviewed): {len(new_findings):,} cells")

    seed = SAMPLE_SEED + round_number
    sample = pd.concat([
        new_findings.sample(NEW_FINDING_COUNT, random_state=seed).assign(group="new_finding"),
        controls.sample(CONTROL_COUNT, random_state=seed).assign(group="control"),
    ])
    sample = sample.sample(frac=1, random_state=seed)
    sample = sample.rename(columns={probability_column: "model_probability"})

    output_file = sample_file(round_number)
    sample[["id", "lon", "lat", "group", "model_probability", "is_in_concession"]].to_csv(
        output_file, index=False)
    print(f"Saved {len(sample)} cells ({NEW_FINDING_COUNT} new findings, {CONTROL_COUNT} controls) "
          f"in {output_file}")


if __name__ == "__main__":
    main()
