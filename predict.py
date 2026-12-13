"""Run a saved three-model CatBoost ensemble on the Avito candidate data."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier
import joblib
import numpy as np
import polars as pl

from avito_rank.char_features import CHAR_COLUMNS, apply_char_tfidf
from avito_rank.data import BLOCKS, KEYS, RAW_COLUMNS, read_data, validate_keys
from avito_rank.features import build_features
from avito_rank.model_inputs import class_probabilities, classifier_input


def predict_frame(raw, model_dir):
    validate_keys(raw)
    plan = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    keys = raw.select(*KEYS)
    vectorizer = joblib.load(model_dir / "char_tfidf.joblib")
    frame = apply_char_tfidf(raw.select(RAW_COLUMNS), vectorizer)
    frame, numeric = build_features(frame, BLOCKS)
    if numeric + CHAR_COLUMNS != plan["features"]:
        raise ValueError("Model feature order differs from the saved plan")
    matrix = classifier_input(frame, plan["features"])
    total_open = np.zeros(frame.height)
    total_contact = np.zeros(frame.height)
    for seed in plan["seeds"]:
        model = CatBoostClassifier()
        model.load_model(str(model_dir / "models" / f"catboost-{seed}.cbm"))
        p_open, p_contact = class_probabilities(model, matrix)
        total_open += p_open
        total_contact += p_contact
    scores = (total_open + plan["contact_weight"] * total_contact) / len(plan["seeds"])
    if not np.isfinite(scores).all():
        raise ValueError("Inference produced a non-finite score")
    return keys.with_columns(pl.Series("score", scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="test.csv.gz or candidate parquet")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scores = predict_frame(read_data(args.input), args.model_dir)
    scores.write_csv(args.output)
    print(f"Saved {scores.height:,} scores to {args.output}", flush=True)


if __name__ == "__main__":
    main()
