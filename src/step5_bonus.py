"""
Bonus: Temporal Drift Analysis & Spark Performance Optimization
================================================================
- Temporal drift: Category distribution and feature changes over time
- Performance: Measure and compare Spark optimization strategies
- Visualization data: Produce data for dashboards
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import functions as F
from spark_utils import get_spark_session
from config import FEATURES_PATH, BONUS_RESULTS_PATH
from display_utils import header, section, kv, kvs, table, success, info, done_banner


def load_features(spark):
    """Load features Parquet."""
    section("Loading Feature Data from GCS")
    df = spark.read.parquet(FEATURES_PATH)
    count = df.count()
    kvs([("Source", FEATURES_PATH), ("Records", f"{count:,}")])
    return df


# ════════════════════════════════════════════════════════════════
# BONUS 1: Temporal Drift Analysis
# ════════════════════════════════════════════════════════════════

def temporal_drift_analysis(spark, df):
    """Analyze how category distribution and text features change over time."""
    header("BONUS 1: TEMPORAL DRIFT ANALYSIS")

    df.createOrReplaceTempView("features")

    # 1. Category share drift by year
    section("Category Share Drift by Year")
    category_drift = spark.sql("""
        WITH yearly_totals AS (
            SELECT year, COUNT(*) AS year_total
            FROM features WHERE year IS NOT NULL GROUP BY year
        ),
        yearly_cats AS (
            SELECT f.year, f.category, COUNT(*) AS cat_count
            FROM features f WHERE f.year IS NOT NULL GROUP BY f.year, f.category
        )
        SELECT 
            yc.year, yc.category, yc.cat_count, yt.year_total,
            ROUND(yc.cat_count * 100.0 / yt.year_total, 2) AS category_pct
        FROM yearly_cats yc
        JOIN yearly_totals yt ON yc.year = yt.year
        ORDER BY yc.year, yc.category
    """)
    category_drift.show(30, truncate=False)

    drift_path = f"{BONUS_RESULTS_PATH}/category_drift_by_year.parquet"
    category_drift.coalesce(1).write.mode("overwrite").parquet(drift_path)
    success(f"Saved → {drift_path}")

    # 2. Feature drift by year
    section("Feature Drift by Year")
    feature_drift = spark.sql("""
        SELECT 
            year,
            ROUND(AVG(num_words), 2) AS avg_words,
            ROUND(AVG(num_chars), 2) AS avg_chars,
            ROUND(AVG(lexical_richness), 4) AS avg_lex_rich,
            ROUND(AVG(text_brightness), 2) AS avg_brightness,
            ROUND(AVG(uppercase_ratio), 4) AS avg_upper,
            ROUND(AVG(digit_ratio), 4) AS avg_digit,
            ROUND(STDDEV(num_words), 2) AS std_words,
            COUNT(*) AS articles
        FROM features WHERE year IS NOT NULL
        GROUP BY year ORDER BY year
    """)

    rows = []
    for r in feature_drift.collect():
        rows.append((str(r["year"]), f"{r['articles']:,}",
                      f"{r['avg_words']:.1f}", f"{r['avg_chars']:.0f}",
                      f"{r['avg_lex_rich']:.4f}", f"{r['avg_brightness']:.2f}"))
    table(["Year", "Articles", "AvgWords", "AvgChars", "LexRich", "Bright"], rows)

    fd_path = f"{BONUS_RESULTS_PATH}/feature_drift_by_year.parquet"
    feature_drift.coalesce(1).write.mode("overwrite").parquet(fd_path)
    success(f"Saved → {fd_path}")

    # 3. Year-over-Year change
    section("Year-over-Year Change in Headline Characteristics")
    yoy_change = spark.sql("""
        WITH yearly_stats AS (
            SELECT year,
                AVG(num_words) AS avg_words,
                AVG(text_brightness) AS avg_brightness,
                AVG(lexical_richness) AS avg_richness,
                COUNT(*) AS total_articles
            FROM features WHERE year IS NOT NULL GROUP BY year
        )
        SELECT 
            curr.year, curr.total_articles,
            ROUND(curr.avg_words, 2) AS avg_words,
            ROUND(curr.avg_words - prev.avg_words, 2) AS words_chg,
            ROUND(curr.avg_brightness, 2) AS avg_bright,
            ROUND(curr.avg_brightness - prev.avg_brightness, 2) AS bright_chg,
            ROUND(curr.avg_richness, 4) AS avg_rich,
            ROUND(curr.avg_richness - prev.avg_richness, 4) AS rich_chg
        FROM yearly_stats curr
        LEFT JOIN yearly_stats prev ON curr.year = prev.year + 1
        ORDER BY curr.year
    """)

    rows = []
    for r in yoy_change.collect():
        wc = r["words_chg"]
        bc = r["bright_chg"]
        wc_s = f"{wc:+.2f}" if wc is not None else "—"
        bc_s = f"{bc:+.2f}" if bc is not None else "—"
        rows.append((str(r["year"]), f"{r['total_articles']:,}",
                      f"{r['avg_words']:.2f}", wc_s,
                      f"{r['avg_bright']:.2f}", bc_s))
    table(["Year", "Articles", "AvgWords", "Δ Words", "AvgBright", "Δ Bright"], rows)

    yoy_path = f"{BONUS_RESULTS_PATH}/yoy_change.parquet"
    yoy_change.coalesce(1).write.mode("overwrite").parquet(yoy_path)
    success(f"Saved → {yoy_path}")

    # 4. Monthly seasonality
    section("Monthly Seasonality")
    monthly = spark.sql("""
        SELECT month, category, COUNT(*) AS article_count,
               ROUND(AVG(num_words), 2) AS avg_words
        FROM features WHERE month IS NOT NULL
        GROUP BY month, category ORDER BY month, category
    """)
    monthly_path = f"{BONUS_RESULTS_PATH}/monthly_seasonality.parquet"
    monthly.coalesce(1).write.mode("overwrite").parquet(monthly_path)
    success(f"Saved → {monthly_path}")

    return category_drift, feature_drift


# ════════════════════════════════════════════════════════════════
# BONUS 2: Spark Performance Optimization
# ════════════════════════════════════════════════════════════════

def performance_analysis(spark, df):
    """Measure and compare Spark optimization strategies."""
    header("BONUS 2: SPARK PERFORMANCE OPTIMIZATION")

    results = []

    # Test 1: Default vs Cached
    section("Test 1 — Cache vs No-Cache")
    df_uncached = spark.read.parquet(FEATURES_PATH)
    t0 = time.time()
    df_uncached.groupBy("category").agg(F.avg("num_words")).collect()
    t_nocache = time.time() - t0
    kv("Without cache", f"{t_nocache:.2f}s")
    results.append({"test": "no_cache", "time_seconds": round(t_nocache, 3)})

    df_cached = spark.read.parquet(FEATURES_PATH)
    df_cached.cache()
    df_cached.count()
    t0 = time.time()
    df_cached.groupBy("category").agg(F.avg("num_words")).collect()
    t_cached = time.time() - t0
    kv("With cache", f"{t_cached:.2f}s")
    kv("Speedup", f"{t_nocache / max(t_cached, 0.001):.1f}x")
    results.append({"test": "cached", "time_seconds": round(t_cached, 3)})

    # Test 2: Repartition strategies
    section("Test 2 — Repartition Strategies")
    for n_parts in [4, 10, 50]:
        t0 = time.time()
        df_cached.repartition(n_parts).groupBy("category").agg(
            F.avg("num_words"), F.avg("text_brightness")
        ).collect()
        elapsed = time.time() - t0
        kv(f"repartition({n_parts})", f"{elapsed:.2f}s")
        results.append({"test": f"repartition_{n_parts}", "time_seconds": round(elapsed, 3)})

    t0 = time.time()
    df_cached.coalesce(4).groupBy("category").agg(
        F.avg("num_words"), F.avg("text_brightness")
    ).collect()
    elapsed = time.time() - t0
    kv("coalesce(4)", f"{elapsed:.2f}s")
    results.append({"test": "coalesce_4", "time_seconds": round(elapsed, 3)})

    # Test 3: SQL vs DataFrame API
    section("Test 3 — SQL vs DataFrame API")
    df_cached.createOrReplaceTempView("perf_features")

    t0 = time.time()
    spark.sql("""
        SELECT category, AVG(num_words), AVG(text_brightness), COUNT(*)
        FROM perf_features GROUP BY category
    """).collect()
    t_sql = time.time() - t0
    kv("Spark SQL", f"{t_sql:.2f}s")
    results.append({"test": "spark_sql", "time_seconds": round(t_sql, 3)})

    t0 = time.time()
    df_cached.groupBy("category").agg(
        F.avg("num_words"), F.avg("text_brightness"), F.count("*")
    ).collect()
    t_df = time.time() - t0
    kv("DataFrame API", f"{t_df:.2f}s")
    results.append({"test": "dataframe_api", "time_seconds": round(t_df, 3)})

    # Summary table
    section("Performance Summary")
    perf_rows = [(r["test"], f"{r['time_seconds']:.3f}s") for r in results]
    table(["Test", "Time"], perf_rows)

    # Save
    perf_df = spark.createDataFrame(results)
    perf_path = f"{BONUS_RESULTS_PATH}/performance_report.parquet"
    perf_df.coalesce(1).write.mode("overwrite").parquet(perf_path)
    success(f"Saved → {perf_path}")

    # Recommendations
    section("Optimization Recommendations")
    info("1. Cache DataFrames that are reused multiple times")
    info("2. Use coalesce() instead of repartition() to reduce partitions (no shuffle)")
    info("3. Partition Parquet by commonly-filtered columns (year, category)")
    info("4. Use broadcast joins for small lookup tables")
    info("5. Enable adaptive query execution (spark.sql.adaptive.enabled=true)")
    info("6. Use predicate push-down by filtering early in the pipeline")

    df_cached.unpersist()
    return results


# ════════════════════════════════════════════════════════════════
# BONUS 3: Visualization-ready Data
# ════════════════════════════════════════════════════════════════

def prepare_visualization_data(spark, df):
    """Prepare data tables for visualization dashboards."""
    header("BONUS 3: VISUALIZATION DATA PREPARATION")

    df.createOrReplaceTempView("viz_features")

    # 1. Pie chart data
    section("Generating Visualization Datasets")

    pie = spark.sql("""
        SELECT category, COUNT(*) AS count,
               ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM viz_features), 2) AS pct
        FROM viz_features GROUP BY category ORDER BY count DESC
    """)
    pie_path = f"{BONUS_RESULTS_PATH}/viz_category_pie.parquet"
    pie.coalesce(1).write.mode("overwrite").parquet(pie_path)
    success(f"Category pie chart → {pie_path}")

    # 2. Timeline
    timeline = spark.sql("""
        SELECT year, category, COUNT(*) AS article_count,
               ROUND(AVG(num_words), 2) AS avg_words,
               ROUND(AVG(text_brightness), 2) AS avg_brightness
        FROM viz_features WHERE year IS NOT NULL
        GROUP BY year, category ORDER BY year, category
    """)
    tl_path = f"{BONUS_RESULTS_PATH}/viz_timeline.parquet"
    timeline.coalesce(1).write.mode("overwrite").parquet(tl_path)
    success(f"Timeline data      → {tl_path}")

    # 3. Histogram
    hist = spark.sql("""
        SELECT category, ROUND(num_words, 0) AS word_count_bin, COUNT(*) AS frequency
        FROM viz_features GROUP BY category, ROUND(num_words, 0)
        ORDER BY category, word_count_bin
    """)
    hist_path = f"{BONUS_RESULTS_PATH}/viz_word_count_histogram.parquet"
    hist.coalesce(1).write.mode("overwrite").parquet(hist_path)
    success(f"Word count hist    → {hist_path}")

    # 4. Heatmap: category × month
    heatmap = spark.sql("""
        SELECT month, category, COUNT(*) AS article_count
        FROM viz_features WHERE month IS NOT NULL
        GROUP BY month, category ORDER BY month, category
    """)
    hm_path = f"{BONUS_RESULTS_PATH}/viz_category_month_heatmap.parquet"
    heatmap.coalesce(1).write.mode("overwrite").parquet(hm_path)
    success(f"Category×Month map → {hm_path}")

    # 5. Feature correlations
    corr = spark.sql("""
        SELECT category,
            ROUND(CORR(num_words, text_brightness), 4) AS corr_words_bright,
            ROUND(CORR(num_words, lexical_richness), 4) AS corr_words_rich,
            ROUND(CORR(num_chars, uppercase_ratio), 4) AS corr_chars_upper,
            ROUND(CORR(num_words, digit_ratio), 4) AS corr_words_digit
        FROM viz_features GROUP BY category ORDER BY category
    """)
    corr_path = f"{BONUS_RESULTS_PATH}/viz_feature_correlations.parquet"
    corr.coalesce(1).write.mode("overwrite").parquet(corr_path)
    success(f"Feature corr       → {corr_path}")

    # Show correlation table
    section("Feature Correlations by Category")
    rows = []
    for r in corr.collect():
        rows.append((r["category"],
                     f"{r['corr_words_bright']:.4f}",
                     f"{r['corr_words_rich']:.4f}",
                     f"{r['corr_chars_upper']:.4f}",
                     f"{r['corr_words_digit']:.4f}"))
    table(["Category", "Words↔Bright", "Words↔Rich", "Chars↔Upper", "Words↔Digit"], rows)

    info("All visualization data generated — ready for Tableau/Superset/Grafana")


def main():
    t_start = time.time()

    header("STEP 5 (BONUS): TEMPORAL DRIFT, PERFORMANCE & VISUALIZATION",
           "Advanced analysis and optimization benchmarks")

    spark = get_spark_session("Bonus")

    try:
        df = load_features(spark)
        df.cache()

        temporal_drift_analysis(spark, df)
        performance_analysis(spark, df)
        prepare_visualization_data(spark, df)

        df.unpersist()

        # Final summary
        header("BONUS STEPS — SUMMARY")
        kvs([
            ("Temporal drift analyses", "4 datasets"),
            ("Performance benchmarks", "7 tests"),
            ("Visualization datasets", "5 files"),
            ("All saved to", f"{BONUS_RESULTS_PATH}/"),
        ])

    finally:
        spark.stop()

    done_banner("STEP 5 — BONUS ANALYSIS", time.time() - t_start)


if __name__ == "__main__":
    main()
