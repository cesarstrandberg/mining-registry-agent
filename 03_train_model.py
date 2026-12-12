"""
Step 3: Train a baseline model on the Earth Index embeddings and evaluate it.

Model: logistic regression, the simplest classifier there is. It gets 384 numbers per
cell (the embedding) and learns to answer "mine" or "not mine".

Three experiments:
  A) Labels from Earth Index + me, random train/test split
  B) Same labels, but a GEOGRAPHIC split (tests on areas the model has never seen)
  C) Labels taken straight from the REGISTRY: what happens if we trust it blindly?

Input:  data/cells.parquet, data/embeddings.npy (from step 2)
Output: data/cells.parquet with a new column mine_probability
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

from mining_model import (CELLS_FILE, EMBEDDINGS_FILE, FOLD_COUNT, MINE_THRESHOLD,
                          assign_blocks, build_labels, create_model, print_scores)

TEST_SHARE = 0.3
SPLIT_SEED = 0


def predict_out_of_fold(features, training_labels, blocks):
    """
    Predict every cell with a model that never saw its geographic block.

    Neighbouring cells look alike, so a random split lets the model "cheat" by
    memorising the area. Holding out whole blocks gives a more honest score.

    Args:
        features: embeddings of the training cells.
        training_labels: 0/1 labels the model learns from.
        blocks: block id per cell, from assign_blocks().

    Returns:
        0/1 array of predictions, one per cell.
    """
    predictions = np.zeros_like(training_labels)
    for train_rows, test_rows in GroupKFold(n_splits=FOLD_COUNT).split(features, training_labels, blocks):
        model = create_model().fit(features[train_rows], training_labels[train_rows])
        predictions[test_rows] = model.predict(features[test_rows])

    return predictions


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    cells = pd.read_parquet(CELLS_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)

    row_indices, labels = build_labels(cells)
    features = embeddings[row_indices]
    print(f"Training data: {labels.sum()} mines, {(1 - labels).sum()} non-mines\n")

    # A) Random split
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=TEST_SHARE, stratify=labels, random_state=SPLIT_SEED)
    print_scores("A) Random split", test_y, create_model().fit(train_x, train_y).predict(test_x))

    # B) Geographic split
    blocks = assign_blocks(cells, row_indices)
    print_scores("B) Geographic split (more honest)", labels,
                 predict_out_of_fold(features, labels, blocks))

    # C) Registry as labels: train on "inside an active concession", score against real mines
    registry_labels = cells.is_in_active_concession.to_numpy()[row_indices].astype(int)
    print_scores("C) Trained on the registry as labels", labels,
                 predict_out_of_fold(features, registry_labels, blocks))

    # Final model: train on everything and score the whole area
    final_model = create_model().fit(features, labels)
    cells["mine_probability"] = final_model.predict_proba(embeddings)[:, 1]
    cells.to_parquet(CELLS_FILE)

    found_count = (cells.mine_probability > MINE_THRESHOLD).sum()
    print(f"\nFinal model: {found_count:,} cells with >{MINE_THRESHOLD:.0%} mine probability "
          f"(Earth Index Quick Search gave {int(cells.is_earth_index_hit.sum())})")
    print(f"Saved probabilities in {CELLS_FILE}")


if __name__ == "__main__":
    main()
