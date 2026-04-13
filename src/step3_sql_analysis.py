"""
Step 3: Data Analysis with Spark SQL
======================================
- Category Distribution (count + percentage)
- Temporal Distribution (articles per year, year × category)
- Feature Statistics by Category
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import functions as F
from spark_utils import get_spark_session
from config import (
    FEATURES_PATH,
    CATEGORY_DIST_PATH, YEAR_DIST_PATH,
    YEAR_CATEGORY_DIST_PATH, FEATURE_STATS_PATH
)
from display_utils import header, section, kv, kvs, table, success, info, done_banner


def load_features(spark):
    """Load the features Parquet."""
    section("Loading Feature Data from GCS")
    df = spark.read.parquet(FEATURES_PATH)
    count = df.count()
    kvs([("Source", FEATURES_PATH), ("Records", f"{count:,}")])
    return df


def category_distribution(spark, df):
    """Compute article count and percentage per category."""
    section("Analysis 1 — Category Distribution")

    df.createOrReplaceTempView("features")

    result = spark.sql("""
        SELECT 
            category,
            COUNT(*) AS article_count,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS percentage
        FROM features
        GROUP BY category
        ORDER BY article_count DESC
    """)

    rows = [(r["category"], f"{r['article_count']:,}", f"{r['percentage']:.2f}%")
            for r in result.collect()]
    table(["Category", "Articles", "Percentage"], rows)

    result.coalesce(1).write.mode("overwrite").parquet(CATEGORY_DIST_PATH)
    success(f"Saved → {CATEGORY_DIST_PATH}")
    return result


def temporal_distribution(spark, df):
    """Compute articles per year and year × category breakdown."""
    section("Analysis 2 — Temporal Distribution (by Year)")

    year_dist = spark.sql("""
        SELECT year, COUNT(*) AS article_count
        FROM features
        WHERE year IS NOT NULL
        GROUP BY year
        ORDER BY year
    """)

    rows = [(str(r["year"]), f"{r['article_count']:,}") for r in year_dist.collect()]
    table(["Year", "Articles"], rows)

    year_dist.coalesce(1).write.mode("overwrite").parquet(YEAR_DIST_PATH)
    success(f"Saved → {YEAR_DIST_PATH}")

    # Year × Category
    section("Analysis 2b — Year × Category Breakdown")

    year_cat_dist = spark.sql("""
        SELECT year, category, COUNT(*) AS article_count
        FROM features
        WHERE year IS NOT NULL
        GROUP BY year, category
        ORDER BY year, category
    """)

    print("  (showing first 30 rows)")
    year_cat_dist.show(30, truncate=False)

    year_cat_dist.coalesce(1).write.mode("overwrite").parquet(YEAR_CATEGORY_DIST_PATH)
    success(f"Saved → {YEAR_CATEGORY_DIST_PATH}")
    return year_dist, year_cat_dist


def feature_statistics(spark, df):
    """Compute average feature statistics by category."""
    section("Analysis 3 — Feature Statistics by Category")

    result = spark.sql("""
        SELECT 
            category,
            COUNT(*) AS count,
            ROUND(AVG(num_words), 2) AS avg_words,
            ROUND(AVG(num_chars), 2) AS avg_chars,
            ROUND(AVG(unique_words), 2) AS avg_unique,
            ROUND(AVG(lexical_richness), 4) AS avg_lex_rich,
            ROUND(AVG(text_brightness), 2) AS avg_brightness,
            ROUND(AVG(uppercase_ratio), 4) AS avg_upper,
            ROUND(AVG(digit_ratio), 4) AS avg_digit,
            ROUND(AVG(punct_ratio), 4) AS avg_punct,
            ROUND(STDDEV(num_words), 2) AS std_words,
            ROUND(STDDEV(text_brightness), 2) AS std_brightness,
            ROUND(MIN(num_words), 0) AS min_words,
            ROUND(MAX(num_words), 0) AS max_words
        FROM features
        GROUP BY category
        ORDER BY count DESC
    """)

    # Print a condensed table
    collected = result.collect()
    rows = []
    for r in collected:
        rows.append((
            r["category"],
            f"{r['count']:,}",
            f"{r['avg_words']:.1f}",
            f"{r['avg_chars']:.0f}",
            f"{r['avg_lex_rich']:.4f}",
            f"{r['avg_brightness']:.2f}",
            f"{r['avg_upper']:.4f}",
        ))
    table(["Category", "Count", "AvgWords", "AvgChars", "LexRich", "Bright", "Upper%"],
          rows)

    # Also show full Spark table
    print("\n  Full statistics table:")
    result.show(20, truncate=False)

    result.coalesce(1).write.mode("overwrite").parquet(FEATURE_STATS_PATH)
    success(f"Saved → {FEATURE_STATS_PATH}")
    return result


def main():
    t_start = time.time()

    header("STEP 3: DATA ANALYSIS WITH SPARK SQL",
           "Category distribution · Temporal analysis · Feature statistics")

    spark = get_spark_session("SQLAnalysis")

    try:
        df = load_features(spark)
        df.cache()

        cat_dist = category_distribution(spark, df)
        year_dist, year_cat_dist = temporal_distribution(spark, df)
        feat_stats = feature_statistics(spark, df)

        # Summary
        header("STEP 3 — ANALYSIS SUMMARY")
        kvs([
            ("Total records analysed", f"{df.count():,}"),
            ("Categories", "9"),
            ("Outputs saved to GCS", "4 Parquet files"),
        ])
        print()
        info(f"1. {CATEGORY_DIST_PATH}")
        info(f"2. {YEAR_DIST_PATH}")
        info(f"3. {YEAR_CATEGORY_DIST_PATH}")
        info(f"4. {FEATURE_STATS_PATH}")

        df.unpersist()
    finally:
        spark.stop()

    done_banner("STEP 3 — SQL ANALYSIS", time.time() - t_start)


if __name__ == "__main__":
    main()
