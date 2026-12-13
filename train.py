"""Train the chosen ensemble on days 0–3 and save its inference artifacts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from avito_rank.char_features import CHAR_COLUMNS, apply_char_tfidf, fit_char_vectorizer
from avito_rank.data import BLOCKS, KEYS, read_data, validate_keys
from avito_rank.features import CATEGORICAL, build_features, normalized_text
from avito_rank.model_inputs import classifier_input


TRAIN_DAYS = (0, 1, 2, 3)
SEEDS = (73, 127, 251)
FRACTION = 0.8
CONTACT_WEIGHT = 3
MODEL_SEED = 42
PARAMETERS = {
    "depth": 6,
    "learning_rate": 0.15108568418650856,
    "l2_leaf_reg": 7.423898007815308,
    "iterations": 160,
}


def train(train_path, model_dir, threads):
    if model_dir.exists():
        raise FileExistsError(model_dir)

    raw = read_data(train_path, training=True).filter(pl.col("day").is_in(TRAIN_DAYS)).sort(KEYS)
    validate_keys(raw)
    if set(raw["day"].unique().to_list()) != set(TRAIN_DAYS):
        raise ValueError("Training data must include days 0, 1, 2 and 3")
    if set(raw["target"].unique().to_list()) != {0, 1, 3}:
        raise ValueError("Training data must contain the three target classes 0, 1 and 3")

    titles = raw.select(normalized_text("title"))["title"]
    vectorizer = fit_char_vectorizer(titles)
    frame, numeric = build_features(apply_char_tfidf(raw, vectorizer), BLOCKS)
    features = numeric + CHAR_COLUMNS
    sizes = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
    labels = frame["target"].to_numpy()
    matrix = classifier_input(frame, features)
    sampled_groups = int(FRACTION * len(sizes))

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".catboost-", dir=model_dir.parent) as temp:
        stage = Path(temp) / "model"
        models = stage / "models"
        models.mkdir(parents=True)
        joblib.dump(vectorizer, stage / "char_tfidf.joblib", compress=3)
        for seed in SEEDS:
            indices = np.random.default_rng(seed).choice(len(sizes), sampled_groups, replace=False)
            selected = np.zeros(len(sizes), dtype=bool)
            selected[indices] = True
            rows = np.repeat(selected, sizes)
            model = CatBoostClassifier(
                loss_function="MultiClass", thread_count=threads, random_seed=MODEL_SEED,
                cat_features=CATEGORICAL, verbose=False, allow_writing_files=False, **PARAMETERS,
            )
            model.fit(matrix.iloc[rows], labels[rows])
            model.save_model(str(models / f"catboost-{seed}.cbm"))
            print(f"Seed {seed}: {sampled_groups:,} searches, {int(rows.sum()):,} candidates", flush=True)
        manifest = {
            "train_days": list(TRAIN_DAYS),
            "seeds": list(SEEDS),
            "fraction": FRACTION,
            "model_seed": MODEL_SEED,
            "parameters": PARAMETERS,
            "features": features,
            "contact_weight": CONTACT_WEIGHT,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(model_dir)
    print(f"Saved ensemble to {model_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="train.csv.gz from the task archive")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least one")
    train(args.train, args.model_dir, args.threads)


if __name__ == "__main__":
    main()
