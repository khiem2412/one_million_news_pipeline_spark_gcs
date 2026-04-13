"""
Step 2: Distributed Text Feature Engineering
=============================================
- Compute length-based features (num_chars, num_words, unique_words, lexical_richness)
- Compute ratio features (uppercase_ratio, digit_ratio, punct_ratio)
- Compute text brightness
- Build TF-IDF pipeline (Tokenizer → StopWordsRemover → HashingTF → IDF)
- Write feature table to Parquet on GCS
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from spark_utils import get_spark_session
from config import METADATA_PATH, FEATURES_PATH, TFIDF_NUM_FEATURES, TFIDF_MIN_DOC_FREQ
from display_utils import header, section, kv, kvs, table, success, info, done_banner


def load_metadata(spark):
    """Load the metadata Parquet file."""
    section("Loading Metadata from GCS")
    df = spark.read.parquet(METADATA_PATH)
    count = df.count()
    kvs([("Source", METADATA_PATH), ("Records", f"{count:,}")])
    return df


def compute_length_features(df):
    """Compute length-based features from headlines."""
    section("Computing Length-Based Features")
    info("num_chars, num_words, unique_words, lexical_richness")

    df = df.withColumn("num_chars", F.length(F.col("headline")))
    df = df.withColumn("_words_array", F.split(F.lower(F.col("headline")), r"\s+"))
    df = df.withColumn("num_words", F.size(F.col("_words_array")))
    df = df.withColumn("unique_words", F.size(F.array_distinct(F.col("_words_array"))))
    df = df.withColumn(
        "lexical_richness",
        F.when(F.col("num_words") > 0, F.col("unique_words") / F.col("num_words"))
        .otherwise(0.0)
    )
    df = df.drop("_words_array")
    success("Length features computed")
    return df


def compute_ratio_features(df):
    """Compute ratio features: uppercase_ratio, digit_ratio, punct_ratio."""
    section("Computing Ratio Features")
    info("uppercase_ratio, digit_ratio, punct_ratio")

    df = df.withColumn(
        "uppercase_ratio",
        F.when(F.col("num_chars") > 0,
               F.length(F.regexp_replace(F.col("headline"), r"[^A-Z]", "")) / F.col("num_chars"))
        .otherwise(0.0)
    )
    df = df.withColumn(
        "digit_ratio",
        F.when(F.col("num_chars") > 0,
               F.length(F.regexp_replace(F.col("headline"), r"[^0-9]", "")) / F.col("num_chars"))
        .otherwise(0.0)
    )
    df = df.withColumn(
        "punct_ratio",
        F.when(F.col("num_chars") > 0,
               F.length(F.regexp_replace(F.col("headline"), r"[A-Za-z0-9\s]", "")) / F.col("num_chars"))
        .otherwise(0.0)
    )
    success("Ratio features computed")
    return df


def compute_text_brightness(df):
    """Compute text brightness = num_chars / num_words (avg word length)."""
    section("Computing Text Brightness")
    info("text_brightness = num_chars / num_words")

    df = df.withColumn(
        "text_brightness",
        F.when(F.col("num_words") > 0, F.col("num_chars") / F.col("num_words"))
        .otherwise(0.0)
    )
    success("Text brightness computed")
    return df


def build_tfidf_pipeline(df):
    """Build and apply the TF-IDF pipeline using Spark ML."""
    section("Building TF-IDF Pipeline")
    kvs([
        ("Pipeline", "Tokenizer → StopWordsRemover → HashingTF → IDF"),
        ("HashingTF features", f"{TFIDF_NUM_FEATURES:,}"),
        ("IDF min doc freq", str(TFIDF_MIN_DOC_FREQ)),
    ])

    start = time.time()

    tokenizer = Tokenizer(inputCol="headline", outputCol="words")
    stopwords_remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    hashing_tf = HashingTF(inputCol="filtered_words", outputCol="tf_features",
                           numFeatures=TFIDF_NUM_FEATURES)
    idf = IDF(inputCol="tf_features", outputCol="tfidf_features",
              minDocFreq=TFIDF_MIN_DOC_FREQ)

    pipeline = Pipeline(stages=[tokenizer, stopwords_remover, hashing_tf, idf])
    model = pipeline.fit(df)
    df = model.transform(df)

    elapsed = time.time() - start
    success(f"TF-IDF pipeline completed in {elapsed:.1f}s")

    df = df.drop("words", "filtered_words", "tf_features")
    return df, model


def write_features(df, output_path):
    """Write features to Parquet on GCS."""
    section("Writing Features to GCS")
    kv("Destination", output_path)
    start = time.time()
    df.write.mode("overwrite").parquet(output_path)
    elapsed = time.time() - start
    success(f"Write completed in {elapsed:.1f}s")


def validate_features(spark, output_path):
    """Validate written features by reading back from Parquet."""
    section("Validation — Reading Back from GCS")

    df = spark.read.parquet(output_path)

    feature_cols = [
        "num_chars", "num_words", "unique_words", "lexical_richness",
        "uppercase_ratio", "digit_ratio", "punct_ratio", "text_brightness"
    ]

    # Single-pass null check + count
    exprs = [F.count("*").alias("total")]
    for c in feature_cols:
        exprs.append(F.sum(F.when(F.isnull(c), 1).otherwise(0)).alias(f"nulls_{c}"))

    row = df.select(exprs).collect()[0]
    total = row["total"]
    kv("Total rows", f"{total:,}")

    null_rows = []
    for c in feature_cols:
        n = row[f'nulls_{c}']
        status = "✓ no nulls" if n == 0 else f"⚠ {n:,} nulls"
        null_rows.append((c, status))
    table(["Feature", "Null Check"], null_rows)

    # Descriptive statistics
    section("Feature Descriptive Statistics")
    df.select(feature_cols).describe().show(truncate=False)

    # Sample data
    section("Sample Feature Data (5 rows)")
    df.select("article_id", "category", "num_chars", "num_words",
              "lexical_richness", "text_brightness", "uppercase_ratio"
    ).show(5, truncate=False)


def main():
    t_start = time.time()

    header("STEP 2: DISTRIBUTED TEXT FEATURE ENGINEERING",
           "Numeric features + TF-IDF pipeline")

    spark = get_spark_session("FeatureEngineering")

    try:
        df = load_metadata(spark)
        df = compute_length_features(df)
        df = compute_ratio_features(df)
        df = compute_text_brightness(df)
        df.cache()
        df, tfidf_model = build_tfidf_pipeline(df)
        write_features(df, FEATURES_PATH)
        df.unpersist()
        validate_features(spark, FEATURES_PATH)
    finally:
        spark.stop()

    done_banner("STEP 2 — FEATURE ENGINEERING", time.time() - t_start)


if __name__ == "__main__":
    main()
