"""Feature blocks that can be compared on the same validation split."""

import polars as pl


CATEGORICAL = ["category", "location_id"]
BASE_NUMERIC = ["pctr", "price", "item_age_days"]
HISTORY = [
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
RELATIVE = [
    "search_size", "pctr_rank", "pctr_rank_fraction", "pctr_minus_median", "pctr_below_max",
    "log_price_to_search_median", "age_minus_search_median",
]
TEXT = [
    "query_has_text", "title_has_text", "query_token_count", "title_token_count",
    "shared_word_count", "query_words_covered", "title_words_covered", "query_phrase_in_title",
    "query_model_token_count", "shared_model_token_count", "query_model_tokens_covered",
]


def needed_columns(blocks):
    columns = ["search_id", "item_id", "day", "target"] + BASE_NUMERIC + CATEGORICAL
    if "text" in blocks or "char-tfidf" in blocks:
        columns += ["query", "title"]
    if "history" in blocks:
        columns += HISTORY
    return columns


def add_relative(frame):
    pctr = pl.col("pctr")
    price = pl.col("price")
    age = pl.col("item_age_days")
    search = "search_id"
    positive_price = price.filter(price > 0).median().over(search)
    return frame.with_columns(
        pl.len().over(search).alias("search_size"),
        pctr.rank(method="min", descending=True).over(search).alias("pctr_rank"),
        (pctr - pctr.median().over(search)).alias("pctr_minus_median"),
        (pctr.max().over(search) - pctr).alias("pctr_below_max"),
        pl.when(price > 0).then(price.log1p() - positive_price.log1p()).alias("log_price_to_search_median"),
        (age - age.median().over(search)).alias("age_minus_search_median"),
    ).with_columns(
        ((pl.col("pctr_rank") - 1) / (pl.col("search_size") - 1).clip(lower_bound=1))
        .alias("pctr_rank_fraction")
    )


def normalized_text(column):
    return (
        pl.col(column).fill_null("").str.to_lowercase().str.replace_all("ё", "е")
        .str.replace_all(r"\[скрыто\]", " ").str.replace_all(r"[^\p{L}\p{N}]+", " ")
        .str.strip_chars()
    )


def add_text(frame):
    word_pattern = r"[\p{L}\p{N}]+"
    model_pattern = r"[\p{L}\p{N}]*\p{N}[\p{L}\p{N}]*"
    query = pl.col("query_norm")
    title = pl.col("title_norm")
    query_words = query.str.extract_all(word_pattern).list.unique()
    title_words = title.str.extract_all(word_pattern).list.unique()
    query_models = query.str.extract_all(model_pattern).list.unique()
    title_models = title.str.extract_all(model_pattern).list.unique()
    query_phrase = pl.concat_str([pl.lit(" "), query, pl.lit(" ")])
    title_phrase = pl.concat_str([pl.lit(" "), title, pl.lit(" ")])
    return (
        frame.with_columns(
            normalized_text("query").alias("query_norm"), normalized_text("title").alias("title_norm"),
        )
        .with_columns(
            (query != "").alias("query_has_text"),
            (title != "").alias("title_has_text"),
            query_words.list.len().alias("query_token_count"),
            title_words.list.len().alias("title_token_count"),
            query_words.list.set_intersection(title_words).list.len().alias("shared_word_count"),
            ((query != "") & title_phrase.str.contains(query_phrase, literal=True)).alias("query_phrase_in_title"),
            query_models.list.len().alias("query_model_token_count"),
            query_models.list.set_intersection(title_models).list.len().alias("shared_model_token_count"),
        )
        .with_columns(
            (pl.col("shared_word_count") / pl.col("query_token_count").clip(lower_bound=1))
            .alias("query_words_covered"),
            (pl.col("shared_word_count") / pl.col("title_token_count").clip(lower_bound=1))
            .alias("title_words_covered"),
            (pl.col("shared_model_token_count") / pl.col("query_model_token_count").clip(lower_bound=1))
            .alias("query_model_tokens_covered"),
        )
        .drop("query_norm", "title_norm", "query", "title")
    )


def build_features(frame, blocks):
    numeric = list(BASE_NUMERIC)
    if "relative" in blocks:
        frame = add_relative(frame)
        numeric += RELATIVE
    if "text" in blocks:
        frame = add_text(frame)
        numeric += TEXT
    if "history" in blocks:
        numeric += HISTORY
    return (
        frame.with_columns(
            pl.col(numeric).cast(pl.Float32),
            pl.col(CATEGORICAL).cast(pl.Int32),
        ),
        numeric,
    )
