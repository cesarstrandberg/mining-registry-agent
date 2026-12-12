"""
Step 8: Compare ways of training the model, scored against my own review.

The cells I reviewed by hand (steps 5-7) are the only ground truth we have that does
not come from Earth Index. Here they serve as the test set:

  - Each variant is trained on the Earth Index labels plus my answers from 4 of 5
    folds, and scored on the reviewed cells of the 5th fold, which it never saw.
  - Variants differ in model type and in how much weight my answers get. With weight 1
    my ~120 answers drown among ~5,700 other labels; a higher weight says "trust the
    hand-checked cells more than the automatic ones".

Caveat: the reviewed cells are not a random sample of the map. They are cells an earlier
model was very sure about (yes or no), so the scores show which variant handles those
hard cases best, not its precision across the whole area.

Input:  data/cells.parquet, data/embeddings.npy, all review rounds in data/
Output: printed table of scores per variant
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from mining_model import (CELLS_FILE, EMBEDDINGS_FILE, MINE_THRESHOLD, RANDOM_SEED, build_labels,
                          create_model, labels_file, sample_file)

FOLD_COUNT = 5
REVIEW_WEIGHTS = [0, 1, 10, 30]
NEIGHBOR_COUNT = 15
TREE_COUNT = 300


def load_all_reviews():
    """
    Collect my decided answers from every review round on disk.

    Returns:
        DataFrame with columns id and is_mine, one row per reviewed cell that was
        not marked unsure.
    """
    rounds = []
    round_number = 1
    while os.path.exists(labels_file(round_number)):
        sample = pd.read_csv(sample_file(round_number))
        answers = pd.read_csv(labels_file(round_number))
        rounds.append(sample[["id"]].merge(answers, on="id"))
        round_number += 1
    if not rounds:
        raise FileNotFoundError(f"No review answers found, expected {labels_file(1)}")

    reviews = pd.concat(rounds, ignore_index=True)
    reviews = reviews[reviews.answer != "unsure"]

    return pd.DataFrame({"id": reviews.id, "is_mine": (reviews.answer == "mine").astype(int)})


def create_variant(model_name):
    """
    Create an untrained classifier of the given kind.

    Args:
        model_name: "logistic_regression", "nearest_neighbors" or "random_forest".

    Returns:
        A scikit-learn classifier with predict_proba.
    """
    if model_name == "logistic_regression":
        return create_model()
    if model_name == "nearest_neighbors":
        # Looks at the most similar labelled cells: a direct take on Earth Index's similarity search.
        return KNeighborsClassifier(n_neighbors=NEIGHBOR_COUNT, weights="distance")
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=TREE_COUNT, class_weight="balanced",
                                      random_state=RANDOM_SEED, n_jobs=-1)

    raise ValueError(f"Unknown model: {model_name}")


def score_variant(model_name, review_weight, base_rows, base_labels, review_rows, review_labels,
                  embeddings):
    """
    Cross-validate one variant on the reviewed cells.

    Args:
        model_name: which classifier to use, see create_variant().
        review_weight: how much each reviewed cell counts in training; 0 leaves them out.
        base_rows, base_labels: Earth Index training cells (reviewed cells removed).
        review_rows, review_labels: my reviewed cells and answers.
        embeddings: array with one embedding per cell.

    Returns:
        Predicted 0/1 label for every reviewed cell, each made by a model that did
        not train on that cell.
    """
    predictions = np.zeros_like(review_labels)
    folds = StratifiedKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=RANDOM_SEED)

    for train_folds, test_fold in folds.split(review_rows, review_labels):
        rows = base_rows
        labels = base_labels
        weights = np.ones(len(base_rows))
        if review_weight > 0:
            rows = np.concatenate([rows, review_rows[train_folds]])
            labels = np.concatenate([labels, review_labels[train_folds]])
            weights = np.concatenate([weights, np.full(len(train_folds), float(review_weight))])

        model = create_variant(model_name)
        if model_name == "nearest_neighbors":
            # k-NN has no sample weights; a neighbour vote counts the same whoever labelled it.
            model.fit(embeddings[rows], labels)
        else:
            model.fit(embeddings[rows], labels, sample_weight=weights)

        probability = model.predict_proba(embeddings[review_rows[test_fold]])[:, 1]
        predictions[test_fold] = (probability > MINE_THRESHOLD).astype(int)

    return predictions


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    cells = pd.read_parquet(CELLS_FILE)
    embeddings = np.load(EMBEDDINGS_FILE)
    reviews = load_all_reviews()

    row_by_id = pd.Series(np.arange(len(cells)), index=cells.id)
    review_rows = row_by_id[reviews.id].to_numpy()
    review_labels = reviews.is_mine.to_numpy()

    # A reviewed cell must never also sit in the training data as an automatic label,
    # or the test would partly check the model on cells it has already seen.
    base_rows, base_labels = build_labels(cells)
    is_unreviewed = ~np.isin(base_rows, review_rows)
    base_rows, base_labels = base_rows[is_unreviewed], base_labels[is_unreviewed]

    print(f"Test set: {len(review_labels)} reviewed cells "
          f"({review_labels.sum()} mines, {len(review_labels) - review_labels.sum()} not mines)")
    print(f"Training set: {len(base_rows):,} Earth Index cells + reviewed cells in the other folds\n")
    print(f"{'Model':<22}{'Review weight':>14}{'Precision':>11}{'Recall':>8}{'Correct':>9}")

    variants = [("logistic_regression", weight) for weight in REVIEW_WEIGHTS]
    variants += [("nearest_neighbors", 0), ("nearest_neighbors", 1)]
    variants += [("random_forest", weight) for weight in REVIEW_WEIGHTS]

    for model_name, review_weight in variants:
        predictions = score_variant(model_name, review_weight, base_rows, base_labels,
                                    review_rows, review_labels, embeddings)
        precision = precision_score(review_labels, predictions, zero_division=0)
        recall = recall_score(review_labels, predictions, zero_division=0)
        correct = (predictions == review_labels).mean()
        weight_text = "not used" if review_weight == 0 else f"x{review_weight}"
        print(f"{model_name:<22}{weight_text:>14}{precision:>11.0%}{recall:>8.0%}{correct:>9.0%}")

    print("\nPrecision: of the cells called mines, how many I confirmed.")
    print("Recall:    of the mines I confirmed, how many the model found.")
    print(f"With ~{len(review_labels)} test cells, differences under ~10 points may be chance.")


if __name__ == "__main__":
    main()
