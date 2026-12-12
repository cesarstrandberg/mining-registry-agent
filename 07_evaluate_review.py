"""
Step 7: Score the model against my own review, then retrain with the new labels.

1. Honest precision: of the mines the model found that Earth Index missed, how many
   did I confirm by eye? Reported with a 95 % interval, because 50 cells is a small
   sample and the true value could be quite far from the measured one.
2. Controls: did any cells the model rejected turn out to be mines? Those are misses.
3. Retrain: add my answers as labels (the Earth Index loop: label, search, review,
   repeat) and show how the map changes.

The retrained model cannot be scored on the cells it just learned from. Measuring
whether it actually improved needs a fresh sample: the next round of steps 5-7.
Retraining uses the answers from this round and every earlier one.

Usage:  python 07_evaluate_review.py [round]      (round defaults to 1)
Input:  data/review_sample_round<N>.csv, data/review_labels_round<N>.csv (all rounds up to N),
        data/cells.parquet, data/embeddings.npy
Output: data/cells.parquet with a new column mine_probability_after_round<N>
"""
import math
import sys

import numpy as np
import pandas as pd

from mining_model import (CELLS_FILE, EMBEDDINGS_FILE, MINE_THRESHOLD, build_labels, create_model,
                          labels_file, read_round_number, retrained_column, review_weight_for_round,
                          reviewed_model_column, sample_file)

Z_SCORE_95 = 1.96

# What a "mine" answer means in each kind of sample group (see step 5).
GROUP_DESCRIPTIONS = {
    "new_finding": "Honest precision (confirmed mines)",
    "control": "Mines the model missed",
    "uncertain": "Unsure cells that turned out to be mines",
}


def wilson_interval(successes, total):
    """
    95 % confidence interval for a proportion, which stays sensible for small samples.

    Args:
        successes: number of hits, e.g. confirmed mines.
        total: number of trials, e.g. reviewed cells.

    Returns:
        (low, high) as fractions between 0 and 1.
    """
    if total == 0:
        raise ValueError("Cannot compute an interval from zero reviewed cells")

    share = successes / total
    z_squared = Z_SCORE_95 ** 2
    center = (share + z_squared / (2 * total)) / (1 + z_squared / total)
    margin = (Z_SCORE_95 / (1 + z_squared / total)
              * math.sqrt(share * (1 - share) / total + z_squared / (4 * total ** 2)))

    # Rounding can push the bounds a hair outside 0-1 when the share is exactly 0 or 1.
    return max(0.0, center - margin), min(1.0, center + margin)


def print_group_result(reviewed, group, description):
    """
    Print how many cells in one sample group I judged to be mines.

    Args:
        reviewed: sample rows merged with my answers.
        group: "new_finding", "control" or "uncertain".
        description: what a "mine" answer means for this group.
    """
    in_group = reviewed[reviewed.group == group]
    is_decided = in_group.answer != "unsure"
    mine_count = int((in_group.answer == "mine").sum())
    decided_count = int(is_decided.sum())

    print(f"\n{group}: {len(in_group)} reviewed, {len(in_group) - decided_count} unsure")
    if decided_count == 0:
        print("  No clear answers yet.")
        return

    low, high = wilson_interval(mine_count, decided_count)
    print(f"  {description}: {mine_count} of {decided_count} = {mine_count / decided_count:.0%} "
          f"(95 % interval {low:.0%}-{high:.0%})")


def retrain_with_review(cells, embeddings, reviewed, review_weight):
    """
    Retrain the baseline model with my review answers added as labels.

    Args:
        cells: DataFrame from data/cells.parquet.
        embeddings: array with one embedding per row in `cells`.
        reviewed: sample rows merged with my answers.
        review_weight: how much each reviewed cell counts compared with an automatic label.

    Returns:
        Array of retrained mine probabilities, one per row in `cells`.
    """
    row_indices, labels = build_labels(cells)
    label_by_row = dict(zip(row_indices, labels))
    weight_by_row = dict.fromkeys(row_indices, 1.0)

    row_by_id = pd.Series(np.arange(len(cells)), index=cells.id)
    decided = reviewed[reviewed.answer != "unsure"]
    for cell_id, answer in zip(decided.id, decided.answer):
        # My own review overrides any earlier label, including a random negative.
        row = row_by_id[cell_id]
        label_by_row[row] = int(answer == "mine")
        weight_by_row[row] = float(review_weight)

    training_rows = np.array(list(label_by_row.keys()))
    training_labels = np.array([label_by_row[row] for row in training_rows])
    training_weights = np.array([weight_by_row[row] for row in training_rows])
    model = create_model().fit(embeddings[training_rows], training_labels,
                               sample_weight=training_weights)

    return model.predict_proba(embeddings)[:, 1]


def load_round(round_number):
    """
    Join one round's sample with my answers for it.

    Args:
        round_number: which review round to load.

    Returns:
        DataFrame with one row per answered cell, including its group and my answer.
    """
    sample = pd.read_csv(sample_file(round_number))
    answers = pd.read_csv(labels_file(round_number))
    reviewed = sample.merge(answers, on="id", how="inner")
    if reviewed.empty:
        raise ValueError(f"No answers in {labels_file(round_number)} match the cells in "
                         f"{sample_file(round_number)}")

    return reviewed.assign(round=round_number)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    round_number = read_round_number("Score the model against my review and retrain it.")

    all_rounds = [load_round(number) for number in range(1, round_number + 1)]
    reviewed = all_rounds[-1]
    sample_size = len(pd.read_csv(sample_file(round_number)))

    print(f"=== ROUND {round_number}: {len(reviewed)} of {sample_size} cells answered ===")
    for group, description in GROUP_DESCRIPTIONS.items():
        if (reviewed.group == group).any():
            print_group_result(reviewed, group, description)

    cells = pd.read_parquet(CELLS_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)
    is_hit_before = cells[reviewed_model_column(round_number)] > MINE_THRESHOLD

    all_reviewed = pd.concat(all_rounds, ignore_index=True)
    output_column = retrained_column(round_number)
    review_weight = review_weight_for_round(round_number)
    cells[output_column] = retrain_with_review(cells, embeddings, all_reviewed, review_weight)
    cells.to_parquet(CELLS_FILE)
    is_hit_after = cells[output_column] > MINE_THRESHOLD

    print(f"\n=== RETRAINED WITH {len(all_reviewed)} REVIEWED CELLS FROM {round_number} ROUND(S), "
          f"WEIGHT x{review_weight} ===")
    print(f"Cells over {MINE_THRESHOLD:.0%}: {is_hit_before.sum():,} before, {is_hit_after.sum():,} after")
    print(f"  dropped: {(is_hit_before & ~is_hit_after).sum():,}   "
          f"added: {(~is_hit_before & is_hit_after).sum():,}")
    print(f"To measure whether it improved, review round {round_number + 1} (steps 5-7 again).")
    print(f"Saved {output_column} in {CELLS_FILE}")


if __name__ == "__main__":
    main()
