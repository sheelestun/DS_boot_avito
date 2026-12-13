"""Dataset schema shared by training and inference."""

import polars as pl

from avito_rank.features import BASE_NUMERIC, CATEGORICAL, HISTORY, needed_columns


KEYS = ["search_id", "item_id"]
BLOCKS = ["relative", "text", "history"]
RAW_COLUMNS = [
    name for name in needed_columns(BLOCKS + ["char-tfidf"])
    if name not in ("day", "target")
]
SCHEMA = {
    **dict.fromkeys(KEYS + ["query", "title"], pl.String),
    **dict.fromkeys(CATEGORICAL + ["day", "target"], pl.Int32),
    **dict.fromkeys(BASE_NUMERIC + HISTORY, pl.Float64),
}


def read_data(path, *, training=False):
    columns = RAW_COLUMNS + (["day", "target"] if training else [])
    if path.suffix == ".parquet":
        return pl.read_parquet(path, columns=columns)
    schema = {name: SCHEMA[name] for name in columns}
    return pl.read_csv(path, columns=columns, schema_overrides=schema)


def validate_keys(frame):
    keys = frame.select(KEYS)
    empty_keys = keys.select(
        pl.any_horizontal(pl.col(KEYS).is_null() | (pl.col(KEYS) == "")).any()
    ).item()
    if frame.is_empty() or empty_keys or keys.n_unique() != frame.height:
        raise ValueError("Expected non-empty and unique search_id, item_id pairs")
