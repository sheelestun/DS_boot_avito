"""Model input and probability transformations shared by training and inference."""

import pandas as pd
import polars as pl

from avito_rank.features import CATEGORICAL


def classifier_input(frame, numeric):
    matrix = pd.DataFrame(frame.select(numeric).to_numpy(), columns=numeric)
    for column in CATEGORICAL:
        matrix[column] = frame[column].cast(pl.String).fill_null("__missing__").to_numpy()
    return matrix


def class_probabilities(model, valid, trees=None):
    probabilities = model.predict_proba(valid, ntree_end=trees or 0)
    classes = model.classes_.tolist()
    return probabilities[:, classes.index(1)], probabilities[:, classes.index(3)]
