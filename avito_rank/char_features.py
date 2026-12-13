"""Fold-local character similarity between query and title."""

import numpy as np
import pandas as pd
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

from avito_rank.features import normalized_text


CHAR_COLUMNS = ["char_tfidf", "char_tfidf_minus_search_mean"]
FIT_TITLES = 75000
BATCH_SIZE = 20000


def normalized_pairs(frame):
    return frame.select(
        normalized_text("query").alias("query"), normalized_text("title").alias("title"),
    )


def fit_char_vectorizer(titles):
    fit_titles = titles.filter(titles != "").unique(maintain_order=True)
    if len(fit_titles) > FIT_TITLES:
        fit_titles = fit_titles.sample(n=FIT_TITLES, seed=42)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 4), dtype=np.float32,
        min_df=3, max_features=60000, sublinear_tf=True,
    )
    return vectorizer.fit(fit_titles.to_list())


def add_char_tfidf(frame, train_days):
    texts = normalized_pairs(frame)
    titles = texts.filter(frame["day"].is_in(train_days))["title"]
    return apply_vectors(frame, texts, fit_char_vectorizer(titles))


def apply_char_tfidf(frame, vectorizer):
    return apply_vectors(frame, normalized_pairs(frame), vectorizer)


def apply_vectors(frame, texts, vectorizer):
    query_index, unique_queries = pd.factorize(texts["query"].to_numpy(), sort=False)
    query_vectors = vectorizer.transform(unique_queries.tolist())
    similarities = np.empty(frame.height, dtype=np.float32)
    for start in range(0, frame.height, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, frame.height)
        title_vectors = vectorizer.transform(texts["title"][start:stop].to_list())
        aligned_queries = query_vectors[query_index[start:stop]]
        similarities[start:stop] = np.asarray(aligned_queries.multiply(title_vectors).sum(axis=1)).ravel()

    similarity = pl.col("char_tfidf")
    return frame.with_columns(pl.Series("char_tfidf", similarities)).with_columns(
        (similarity - similarity.mean().over("search_id")).alias("char_tfidf_minus_search_mean")
    )
