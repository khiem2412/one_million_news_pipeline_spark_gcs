"""
Configuration for the News Big Data Pipeline.
Adjust GCS_BUCKET and paths based on your environment.
"""

import os

# ============================================================
# GCS Configuration
# ============================================================
GCS_BUCKET = os.environ.get("GCS_BUCKET", "bda501-ex3-news")
BASE_PATH = f"gs://{GCS_BUCKET}/news"

# ============================================================
# Data Paths
# ============================================================
RAW_DATA_PATH = os.path.join("/opt/spark-app/data", "articles_mapped.h5")
METADATA_PATH = f"{BASE_PATH}/metadata/news_metadata.parquet"
FEATURES_PATH = f"{BASE_PATH}/features/features.parquet"

# SQL Results
SQL_RESULTS_PATH = f"{BASE_PATH}/results/sql"
CATEGORY_DIST_PATH = f"{SQL_RESULTS_PATH}/category_distribution.parquet"
YEAR_DIST_PATH = f"{SQL_RESULTS_PATH}/year_distribution.parquet"
YEAR_CATEGORY_DIST_PATH = f"{SQL_RESULTS_PATH}/year_category_distribution.parquet"
FEATURE_STATS_PATH = f"{SQL_RESULTS_PATH}/feature_stats_by_category.parquet"

# ML Results
ML_RESULTS_PATH = f"{BASE_PATH}/results/ml"
ML_METRICS_PATH = f"{ML_RESULTS_PATH}/metrics"
ML_MODELS_PATH = f"{ML_RESULTS_PATH}/models"
ML_PREDICTIONS_PATH = f"{ML_RESULTS_PATH}/predictions"

# Bonus Results
BONUS_RESULTS_PATH = f"{BASE_PATH}/results/bonus"
TEMPORAL_DRIFT_PATH = f"{BONUS_RESULTS_PATH}/temporal_drift.parquet"
PERFORMANCE_PATH = f"{BONUS_RESULTS_PATH}/performance_report.parquet"

# ============================================================
# Spark Configuration
# ============================================================
SPARK_MASTER = os.environ.get("SPARK_MASTER", "spark://spark-master:7077")
APP_NAME = "NewsTextPipeline"

# ============================================================
# Feature Engineering Config
# ============================================================
TFIDF_NUM_FEATURES = 5000   # HashingTF number of features
TFIDF_MIN_DOC_FREQ = 5      # Minimum document frequency for IDF

# ============================================================
# ML Config
# ============================================================
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42
USE_TOP_N_CATEGORIES = 0  # 0 = use all 9 categories, 5 = top 5
MAX_ITER_LR = 30          # Logistic Regression max iterations
NUM_TREES_RF = 20         # Random Forest number of trees
MAX_DEPTH_RF = 5          # Random Forest max depth
ML_SAMPLE_FRACTION = 0.25 # Fraction of data for ML training (memory-safe)
