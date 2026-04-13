"""
Spark session utility for the News Pipeline.
"""

from pyspark.sql import SparkSession
from config import SPARK_MASTER, APP_NAME, GCS_BUCKET
import os


def get_spark_session(app_name_suffix=""):
    """Create and return a SparkSession with GCS configuration."""
    
    full_app_name = f"{APP_NAME}_{app_name_suffix}" if app_name_suffix else APP_NAME
    
    service_account_key = os.environ.get(
        "GOOGLE_APPLICATION_CREDENTIALS",
        "/opt/spark-app/config/gcs-key.json"
    )
    
    builder = (
        SparkSession.builder
        .appName(full_app_name)
        .master(SPARK_MASTER)
        .config("spark.driver.memory", "1500m")
        .config("spark.executor.memory", "2g")
        .config("spark.executor.cores", "2")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.showConsoleProgress", "true")
        .config("spark.network.timeout", "800s")
        .config("spark.executor.heartbeatInterval", "120s")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.default.parallelism", "4")
        .config("spark.hadoop.fs.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")
        .config("spark.hadoop.fs.AbstractFileSystem.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFS")
        .config("spark.hadoop.google.cloud.auth.service.account.enable", "true")
        .config("spark.hadoop.google.cloud.auth.service.account.json.keyfile", service_account_key)
    )
    
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    
    return spark
