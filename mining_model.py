"""
Shared building blocks for the mine classifier, used by steps 3 and 7.

Keeping them in one place guarantees that the retrained model in step 7 is built
exactly like the baseline in step 3, so the before/after comparison is fair.
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score

CELLS_FILE = "data/cells.parquet"
EMBEDDINGS_FILE = "data/embeddings.npy"

RANDOM_SEED = 42
RANDOM_NEGATIVE_COUNT = 5000
MAX_ITERATIONS = 2000

# Grid size for the geographic split: 0.1 degrees is about 11 x 11 km at this latitude.
BLOCK_SIZE_DEGREES = 0.1
# Combines the x and y block numbers into one id; larger than the number of blocks along y.
BLOCK_ID_MULTIPLIER = 1000
FOLD_COUNT = 5

# A cell counts as a mine on the map and in the review when the model is this sure.
MINE_THRESHOLD = 0.9

BASELINE_PROBABILITY_COLUMN = "mine_probability"

# How much one hand-reviewed cell counts in retraining, compared with one automatic label.
# Round 1 was retrained with weight 1. Step 8 then showed that x30 gives clearly higher
# precision, so it is used from round 2 on. Kept per round so every round can be reproduced.
FIRST_ROUND_REVIEW_WEIGHT = 1
REVIEW_WEIGHT = 30


def review_weight_for_round(round_number):
    """Return the weight given to my reviewed cells when retraining after a round."""
    if round_number == 1:
        return FIRST_ROUND_REVIEW_WEIGHT

    return REVIEW_WEIGHT


def retrained_column(round_number):
    """
    Name of the column holding the model retrained after a review round.

    Each round gets its own column, so re-running step 7 never overwrites the model
    that a later round was sampled from.
    """
    return f"mine_probability_after_round{round_number}"


def reviewed_model_column(round_number):
    """
    Name of the column holding the model that a review round checks.

    Round 1 checks the baseline from step 3; every later round checks the model
    retrained after the round before it.
    """
    if round_number == 1:
        return BASELINE_PROBABILITY_COLUMN

    return retrained_column(round_number - 1)


def build_round_parser(description):
    """
    Create a command-line parser that takes the review round, e.g. `python 07_evaluate_review.py 2`.

    Args:
        description: what the calling script does, shown in --help.

    Returns:
        ArgumentParser with a positional "round" argument; scripts may add more options.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("round", type=int, nargs="?", default=1, help="review round (default 1)")

    return parser


def read_round_number(description):
    """
    Read the review round from the command line.

    Args:
        description: what the calling script does, shown in --help.

    Returns:
        The round number, 1 if none was given.
    """
    parser = build_round_parser(description)
    round_number = parser.parse_args().round
    if round_number < 1:
        parser.error("round must be 1 or higher")

    return round_number


def sample_file(round_number):
    """Return the path of the cells picked for review in a round."""
    return f"data/review_sample_round{round_number}.csv"


def labels_file(round_number):
    """Return the path of my review answers for a round."""
    return f"data/review_labels_round{round_number}.csv"


def review_page_file(round_number):
    """Return the path of the review gallery for a round."""
    return f"review_round{round_number}.html"


def build_labels(cells):
    """
    Choose the training cells and their labels.

    Positives are cells Earth Index found or I labelled as mines. Negatives are my own
    negatives plus random cells, like Earth Index's "random negatives": almost all of the
    area is forest, but a few random cells may be unlabelled mines, which adds some noise.

    Args:
        cells: DataFrame from data/cells.parquet.

    Returns:
        (row_indices, labels): row positions in `cells` used for training, and
        a 0/1 array with 1 = mine.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    is_positive = (cells.is_earth_index_hit | cells.is_own_positive).to_numpy()

    unlabelled_rows = np.where(~is_positive)[0]
    random_rows = rng.choice(unlabelled_rows, RANDOM_NEGATIVE_COUNT, replace=False)
    is_negative = cells.is_own_negative.to_numpy().copy()
    is_negative[random_rows] = True

    row_indices = np.where(is_positive | is_negative)[0]

    return row_indices, is_positive[row_indices].astype(int)


def create_model():
    """
    Create an untrained baseline classifier.

    Returns:
        LogisticRegression with balanced class weights, since mines are rare.
    """
    return LogisticRegression(max_iter=MAX_ITERATIONS, class_weight="balanced")


def assign_blocks(cells, row_indices):
    """
    Give each cell the id of the ~11 km grid block it lies in.

    Args:
        cells: DataFrame with lon and lat columns.
        row_indices: rows of `cells` to assign.

    Returns:
        Integer array of block ids, one per row in row_indices.
    """
    block_x = np.floor(cells.lon.to_numpy()[row_indices] / BLOCK_SIZE_DEGREES).astype(int)
    block_y = np.floor(cells.lat.to_numpy()[row_indices] / BLOCK_SIZE_DEGREES).astype(int)

    return block_x * BLOCK_ID_MULTIPLIER + block_y


def print_scores(name, true_labels, predicted_labels):
    """
    Print precision and recall on one line.

    Args:
        name: what is being evaluated.
        true_labels: 0/1 array of correct answers.
        predicted_labels: 0/1 array of model answers.
    """
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    print(f"{name:<45} precision {precision:5.0%}   recall {recall:5.0%}")
