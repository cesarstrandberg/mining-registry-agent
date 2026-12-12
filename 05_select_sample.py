"""
Step 5: Pick a sample of cells to review by hand.

Two ways to pick:

Default - measure precision. The question: when OUR model finds a mine that Earth Index
missed, is it right? A few cells the model said NO to are mixed in as controls, and the
order is shuffled, so during the review I can't tell which is which (a blind review).

--uncertain - active learning. Picks cells the model is unsure about (probability
between 30 % and 70 %). The model already knows the clear cases, so an answer on an
unsure cell teaches it far more per click. These rounds improve the model but do not
measure its precision, since unsure cells are not what the model would report as mines.

Round 1 checks the baseline model from step 3. Later rounds check the model that step 7
retrained after the round before, always on cells I have never reviewed.

Usage:  python 05_select_sample.py [round] [--uncertain]      (round defaults to 1)
Input:  data/cells.parquet, and earlier rounds' samples
Output: data/review_sample_round<N>.csv
"""
import os
import sys

import pandas as pd

from mining_model import (CELLS_FILE, MINE_THRESHOLD, build_round_parser, reviewed_model_column,
                          sample_file)

NEW_FINDING_COUNT = 50
CONTROL_COUNT = 10
CONTROL_THRESHOLD = 0.1
UNCERTAIN_COUNT = 60
UNCERTAIN_LOW = 0.3
UNCERTAIN_HIGH = 0.7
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


def pick_precision_sample(available, probability, seed):
    """
    Pick new findings plus controls, for measuring precision.

    Args:
        available: cells that may be picked.
        probability: the reviewed model's mine probability, aligned with `available`.
        seed: random seed for this round.

    Returns:
        DataFrame of picked cells with a "group" column.
    """
    new_findings = available[probability > MINE_THRESHOLD]
    controls = available[probability < CONTROL_THRESHOLD]
    print(f"Model finds mines that Earth Index missed (not yet reviewed): {len(new_findings):,} cells")

    return pd.concat([
        new_findings.sample(NEW_FINDING_COUNT, random_state=seed).assign(group="new_finding"),
        controls.sample(CONTROL_COUNT, random_state=seed).assign(group="control"),
    ])


def pick_uncertain_sample(available, probability, seed):
    """
    Pick cells the model is unsure about, for active learning.

    Picking at random inside the uncertain band, rather than the cells closest to 50 %,
    spreads the sample over many kinds of unclear cells instead of one cluster of lookalikes.

    Args:
        available: cells that may be picked.
        probability: the reviewed model's mine probability, aligned with `available`.
        seed: random seed for this round.

    Returns:
        DataFrame of picked cells with a "group" column.
    """
    is_uncertain = (probability > UNCERTAIN_LOW) & (probability < UNCERTAIN_HIGH)
    uncertain = available[is_uncertain]
    print(f"Model is unsure ({UNCERTAIN_LOW:.0%}-{UNCERTAIN_HIGH:.0%}) about: {len(uncertain):,} cells")

    return uncertain.sample(UNCERTAIN_COUNT, random_state=seed).assign(group="uncertain")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_round_parser("Pick cells to review by hand.")
    parser.add_argument("--uncertain", action="store_true",
                        help="pick cells the model is unsure about (active learning)")
    arguments = parser.parse_args()
    round_number = arguments.round
    if round_number < 1:
        parser.error("round must be 1 or higher")

    cells = pd.read_parquet(CELLS_FILE)
    probability_column = reviewed_model_column(round_number)
    if probability_column not in cells.columns:
        raise KeyError(f"{CELLS_FILE} has no {probability_column}; run step 7 for round "
                       f"{round_number - 1} first")

    is_labelled = cells.is_earth_index_hit | cells.is_own_positive | cells.is_own_negative
    available = cells[~is_labelled & ~cells.id.isin(collect_reviewed_ids(round_number))]
    probability = available[probability_column]
    print(f"Round {round_number}, model: {probability_column}")

    seed = SAMPLE_SEED + round_number
    if arguments.uncertain:
        sample = pick_uncertain_sample(available, probability, seed)
    else:
        sample = pick_precision_sample(available, probability, seed)
    sample = sample.sample(frac=1, random_state=seed)
    sample = sample.rename(columns={probability_column: "model_probability"})

    output_file = sample_file(round_number)
    sample[["id", "lon", "lat", "group", "model_probability", "is_in_concession"]].to_csv(
        output_file, index=False)
    print(f"Saved {len(sample)} cells in {output_file}")


if __name__ == "__main__":
    main()
