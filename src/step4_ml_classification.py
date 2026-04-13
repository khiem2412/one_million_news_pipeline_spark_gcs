"""
Step 4: Machine Learning with Spark MLlib
==========================================
- Label preparation with StringIndexer
- Data split: 70% train / 15% validation / 15% test
- Feature assembly with VectorAssembler
- Train Logistic Regression + Random Forest
- Evaluate: Accuracy, F1, Precision, Recall, Confusion Matrix
- Compare Full vs Reduced feature sets
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, VectorAssembler, StandardScaler
)
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from spark_utils import get_spark_session
from config import (
    FEATURES_PATH, ML_RESULTS_PATH,
    ML_METRICS_PATH, ML_MODELS_PATH,
    TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO, RANDOM_SEED,
    USE_TOP_N_CATEGORIES, MAX_ITER_LR, NUM_TREES_RF, MAX_DEPTH_RF,
    ML_SAMPLE_FRACTION
)
from display_utils import header, section, kv, kvs, table, success, info, done_banner


# ════════════════════════════════════════════════════════════════
# Data Loading & Preparation
# ════════════════════════════════════════════════════════════════

def load_data(spark):
    """Load features, optionally sample for memory safety."""
    section("Loading Feature Data")
    df = spark.read.parquet(FEATURES_PATH)
    total = df.count()
    kv("Source", FEATURES_PATH)
    kv("Total records", f"{total:,}")

    if 0 < ML_SAMPLE_FRACTION < 1.0:
        df = df.sample(fraction=ML_SAMPLE_FRACTION, seed=RANDOM_SEED)
        sampled = df.count()
        kv("Sample fraction", f"{ML_SAMPLE_FRACTION*100:.0f}%")
        kv("Sampled records", f"{sampled:,}")
    return df


def filter_top_categories(df, top_n):
    """Optionally filter to top N categories."""
    if top_n > 0:
        section(f"Filtering to Top {top_n} Categories")
        top_cats = (
            df.groupBy("category").count()
            .orderBy(F.desc("count")).limit(top_n)
            .select("category").rdd.flatMap(lambda x: x).collect()
        )
        df = df.filter(F.col("category").isin(top_cats))
        kv("Categories kept", str(top_cats))
        kv("Remaining records", f"{df.count():,}")
    return df


def prepare_labels(df):
    """Convert category string to numeric label using StringIndexer."""
    section("StringIndexer — Label Encoding")

    indexer = StringIndexer(inputCol="category", outputCol="label", handleInvalid="keep")
    model = indexer.fit(df)
    df = model.transform(df)

    labels = model.labels
    # Single groupBy instead of N individual filter+count queries
    label_counts = df.groupBy("label").count().orderBy("label").collect()
    rows = []
    for row in label_counts:
        idx = int(row["label"])
        name = labels[idx] if idx < len(labels) else "unknown"
        rows.append((str(idx), name, f"{row['count']:,}"))
    table(["Label", "Category", "Count"], rows)

    return df, model


def split_data(df):
    """Split into train/validation/test sets."""
    section(f"Data Split — {TRAIN_RATIO}/{VALIDATION_RATIO}/{TEST_RATIO}")

    train, val, test = df.randomSplit(
        [TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO], seed=RANDOM_SEED
    )

    # Force materialization to get accurate counts
    tr_n, va_n, te_n = train.count(), val.count(), test.count()
    total = tr_n + va_n + te_n
    rows = [
        ("Train",      f"{tr_n:,}", f"{tr_n/total*100:.1f}%"),
        ("Validation", f"{va_n:,}", f"{va_n/total*100:.1f}%"),
        ("Test",       f"{te_n:,}", f"{te_n/total*100:.1f}%"),
        ("Total",      f"{total:,}", "100.0%"),
    ]
    table(["Split", "Records", "Pct"], rows)
    return train, val, test


# ════════════════════════════════════════════════════════════════
# Feature Assembly
# ════════════════════════════════════════════════════════════════

NUMERIC_COLS = [
    "num_chars", "num_words", "unique_words", "lexical_richness",
    "uppercase_ratio", "digit_ratio", "punct_ratio", "text_brightness"
]


def assemble_full_features(train, val, test):
    """Assemble numeric + TF-IDF into a single feature vector."""
    info("Assembling FULL feature set (8 numeric + TF-IDF)...")

    numeric_assembler = VectorAssembler(
        inputCols=NUMERIC_COLS, outputCol="numeric_features", handleInvalid="skip"
    )
    scaler = StandardScaler(
        inputCol="numeric_features", outputCol="scaled_numeric_features",
        withStd=True, withMean=False
    )
    final_assembler = VectorAssembler(
        inputCols=["scaled_numeric_features", "tfidf_features"],
        outputCol="features", handleInvalid="skip"
    )

    pipeline = Pipeline(stages=[numeric_assembler, scaler, final_assembler])
    model = pipeline.fit(train)
    return model.transform(train), model.transform(val), model.transform(test)


def assemble_tfidf_only(train, val, test):
    """Assemble TF-IDF features only (reduced)."""
    info("Assembling REDUCED feature set (TF-IDF only)...")

    assembler = VectorAssembler(
        inputCols=["tfidf_features"], outputCol="features", handleInvalid="skip"
    )
    return assembler.transform(train), assembler.transform(val), assembler.transform(test)


# ════════════════════════════════════════════════════════════════
# Evaluation
# ════════════════════════════════════════════════════════════════

def evaluate_model(predictions, model_name, split_name):
    """Evaluate with Accuracy, F1, Precision, Recall."""
    evaluators = {
        "Accuracy":            "accuracy",
        "F1 (weighted)":       "f1",
        "Precision (weighted)":"weightedPrecision",
        "Recall (weighted)":   "weightedRecall",
    }
    metrics = {}
    rows = []
    for label, metric_name in evaluators.items():
        ev = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=metric_name
        )
        val = ev.evaluate(predictions)
        metrics[metric_name.replace("weighted", "").lower().strip()] = val
        # Normalise key
        key = label.split("(")[0].strip().lower()
        metrics[key] = val
        rows.append((label, f"{val:.4f}"))

    print(f"\n  {model_name} — {split_name}:")
    table(["Metric", "Value"], rows)
    return metrics


def print_confusion_matrix(predictions):
    """Print confusion matrix summary (top misclassifications)."""
    cm = (predictions.groupBy("label", "prediction")
          .count().orderBy("label", "prediction"))
    print("\n  Confusion Matrix (label × prediction):")
    cm.show(50, truncate=False)


# ════════════════════════════════════════════════════════════════
# Training
# ════════════════════════════════════════════════════════════════

def train_and_evaluate(model_cls, model_kwargs, model_name,
                       train_df, val_df, test_df, feature_set_name):
    """Train a classifier, evaluate on val and test, return metrics."""
    section(f"{model_name} — {feature_set_name} features")

    t0 = time.time()
    clf = model_cls(**model_kwargs)
    fitted = clf.fit(train_df)
    elapsed = time.time() - t0
    kv("Training time", f"{elapsed:.1f}s")

    # Feature importances (Random Forest only)
    if hasattr(fitted, "featureImportances"):
        imp = fitted.featureImportances.toArray()
        top_idx = sorted(range(len(imp)), key=lambda i: imp[i], reverse=True)[:10]
        imp_rows = [(f"#{r+1}", f"feature[{i}]", f"{imp[i]:.6f}")
                     for r, i in enumerate(top_idx)]
        print()
        info("Top-10 Feature Importances:")
        table(["Rank", "Feature", "Importance"], imp_rows)

    # Validation
    val_preds = fitted.transform(val_df)
    evaluate_model(val_preds, model_name, "Validation")
    del val_preds

    # Test
    test_preds = fitted.transform(test_df)
    metrics = evaluate_model(test_preds, model_name, "Test")
    print_confusion_matrix(test_preds)
    del test_preds

    metrics["model"] = model_name
    metrics["feature_set"] = feature_set_name
    metrics["training_time_s"] = elapsed
    return metrics


# ════════════════════════════════════════════════════════════════
# Comparison & Saving
# ════════════════════════════════════════════════════════════════

def compare_feature_sets(all_metrics):
    """Print full vs reduced comparison table."""
    header("FULL vs REDUCED FEATURE SET COMPARISON")

    for model_name in ["LogisticRegression", "RandomForest"]:
        full = [m for m in all_metrics if m["model"] == model_name and m["feature_set"] == "full"]
        reduced = [m for m in all_metrics if m["model"] == model_name and m["feature_set"] == "reduced"]
        if full and reduced:
            full, reduced = full[0], reduced[0]
            print(f"\n  {model_name}:")
            rows = []
            for metric in ["accuracy", "f1", "precision", "recall"]:
                f_val = full.get(metric, 0)
                r_val = reduced.get(metric, 0)
                diff = f_val - r_val
                rows.append((metric.capitalize(), f"{f_val:.4f}", f"{r_val:.4f}", f"{diff:+.4f}"))
            rows.append(("Training time (s)",
                         f"{full['training_time_s']:.1f}",
                         f"{reduced['training_time_s']:.1f}", "—"))
            table(["Metric", "Full", "Reduced", "Diff"], rows)

    print()
    info("Full features = 8 numeric + TF-IDF  |  Reduced = TF-IDF only")
    info("Numeric features capture structural properties (length, richness, ratios)")
    info("that complement semantic TF-IDF, typically improving classification.")


def save_results(spark, all_metrics):
    """Save ML metrics to Parquet and print final summary."""
    section("Saving ML Results to GCS")

    rows = []
    for m in all_metrics:
        rows.append({
            "model": m["model"],
            "feature_set": m["feature_set"],
            "accuracy": float(m.get("accuracy", 0)),
            "f1": float(m.get("f1", 0)),
            "precision": float(m.get("precision", 0)),
            "recall": float(m.get("recall", 0)),
            "training_time_s": float(m["training_time_s"])
        })

    metrics_df = spark.createDataFrame(rows)
    out_path = f"{ML_METRICS_PATH}/metrics.parquet"
    metrics_df.coalesce(1).write.mode("overwrite").parquet(out_path)
    success(f"Saved to {out_path}")

    header("ML RESULTS SUMMARY")
    summary_rows = [
        (r["model"], r["feature_set"],
         f"{r['accuracy']:.4f}", f"{r['f1']:.4f}",
         f"{r['precision']:.4f}", f"{r['recall']:.4f}",
         f"{r['training_time_s']:.1f}s")
        for r in rows
    ]
    table(["Model", "Features", "Acc", "F1", "Prec", "Recall", "Time"],
          summary_rows)


# ════════════════════════════════════════════════════════════════
# Main — memory-safe sequential execution
# ════════════════════════════════════════════════════════════════

def main():
    header("STEP 4: MACHINE LEARNING WITH SPARK MLLIB",
           "Logistic Regression + Random Forest  ·  Full vs Reduced features")

    t_start = time.time()
    spark = get_spark_session("MLClassification")

    try:
        # 1. Load & optionally sample
        df = load_data(spark)
        df = filter_top_categories(df, USE_TOP_N_CATEGORIES)

        # 2. Label encoding (single groupBy — no N+1 queries)
        df, label_model = prepare_labels(df)

        # 3. Split
        train, val, test = split_data(df)
        # Free the full DF – splits are independent lazy views
        del df

        all_metrics = []

        # ── FULL FEATURE SET ──────────────────────────────────────
        header("FULL FEATURE SET (Numeric + TF-IDF)")
        train_f, val_f, test_f = assemble_full_features(train, val, test)

        m = train_and_evaluate(
            LogisticRegression,
            dict(featuresCol="features", labelCol="label",
                 maxIter=MAX_ITER_LR, family="multinomial",
                 elasticNetParam=0.0, regParam=0.01),
            "LogisticRegression", train_f, val_f, test_f, "full")
        all_metrics.append(m)

        m = train_and_evaluate(
            RandomForestClassifier,
            dict(featuresCol="features", labelCol="label",
                 numTrees=NUM_TREES_RF, maxDepth=MAX_DEPTH_RF, seed=RANDOM_SEED),
            "RandomForest", train_f, val_f, test_f, "full")
        all_metrics.append(m)

        # Free full-feature DataFrames before building reduced set
        del train_f, val_f, test_f
        spark.catalog.clearCache()

        # ── REDUCED FEATURE SET ───────────────────────────────────
        header("REDUCED FEATURE SET (TF-IDF only)")
        train_r, val_r, test_r = assemble_tfidf_only(train, val, test)

        m = train_and_evaluate(
            LogisticRegression,
            dict(featuresCol="features", labelCol="label",
                 maxIter=MAX_ITER_LR, family="multinomial",
                 elasticNetParam=0.0, regParam=0.01),
            "LogisticRegression", train_r, val_r, test_r, "reduced")
        all_metrics.append(m)

        m = train_and_evaluate(
            RandomForestClassifier,
            dict(featuresCol="features", labelCol="label",
                 numTrees=NUM_TREES_RF, maxDepth=MAX_DEPTH_RF, seed=RANDOM_SEED),
            "RandomForest", train_r, val_r, test_r, "reduced")
        all_metrics.append(m)

        del train_r, val_r, test_r

        # ── Comparison & save ─────────────────────────────────────
        compare_feature_sets(all_metrics)
        save_results(spark, all_metrics)

    finally:
        spark.stop()

    done_banner("STEP 4 — ML CLASSIFICATION", time.time() - t_start)


if __name__ == "__main__":
    main()
