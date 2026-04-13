"""
Step 1: Data Ingestion & Storage on GCS
========================================
Read HDF5 in memory-safe chunks -> clean -> write temp Parquet locally -> Spark reads & writes to GCS.
"""

import sys, os, gc, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StringType
from spark_utils import get_spark_session
from config import RAW_DATA_PATH, METADATA_PATH, GCS_BUCKET
from display_utils import header, section, kv, kvs, table, success, info, progress, done_banner

CHUNK_SIZE = 10_000
NEEDED_COLS = ["text", "pub_date", "section_name", "mapped_section"]
LOCAL_TEMP = "/opt/spark-app/data/_temp_ingestion"


def clean_chunk(chunk, id_offset):
    """Clean a single pandas chunk -- decode bytes, rename, derive year/month."""
    for col in chunk.columns:
        if chunk[col].dtype == object:
            chunk[col] = chunk[col].apply(
                lambda x: x.decode("utf-8", errors="ignore").strip()
                if isinstance(x, bytes) else str(x).strip()
            )

    chunk = chunk.rename(columns={
        "text": "headline",
        "pub_date": "timestamp",
        "section_name": "section",
        "mapped_section": "category",
    })

    chunk = chunk.reset_index(drop=True)
    chunk["article_id"] = range(id_offset, id_offset + len(chunk))

    chunk = chunk[chunk["headline"].str.len() > 0]
    chunk = chunk[chunk["headline"] != "nan"]

    if "timestamp" in chunk.columns:
        if pd.api.types.is_numeric_dtype(chunk["timestamp"]):
            chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], unit="s", errors="coerce")
        else:
            chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk["year"]  = chunk["timestamp"].dt.year.astype("Int64")
        chunk["month"] = chunk["timestamp"].dt.month.astype("Int64")

    # Convert timestamp to string to avoid Parquet nanosecond issues with Spark
    if "timestamp" in chunk.columns:
        chunk["timestamp"] = chunk["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    keep = ["article_id", "headline", "timestamp", "year", "month", "section", "category"]
    chunk = chunk[[c for c in keep if c in chunk.columns]]
    return chunk


def main():
    t_start = time.time()

    header("STEP 1: DATA INGESTION & STORAGE ON GCS",
           f"Source: {RAW_DATA_PATH}")

    spark = get_spark_session("Ingestion")

    try:
        # ── 1. Read HDF5 in chunks → local Parquet ───────────────
        section("Phase 1 — Reading HDF5 & Writing Local Parquet Chunks")

        if os.path.exists(LOCAL_TEMP):
            shutil.rmtree(LOCAL_TEMP)
        os.makedirs(LOCAL_TEMP, exist_ok=True)

        kvs([
            ("HDF5 file", RAW_DATA_PATH),
            ("Chunk size", f"{CHUNK_SIZE:,} rows"),
            ("Temp directory", LOCAL_TEMP),
        ])
        print()

        t0 = time.time()
        total_raw = 0
        total_cleaned = 0

        for i, raw in enumerate(pd.read_hdf(RAW_DATA_PATH, key="data",
                                             columns=NEEDED_COLS,
                                             chunksize=CHUNK_SIZE)):
            cleaned = clean_chunk(raw, id_offset=total_raw)
            total_raw += len(raw)
            total_cleaned += len(cleaned)

            out_path = os.path.join(LOCAL_TEMP, f"part_{i:04d}.parquet")
            cleaned.to_parquet(out_path, index=False, engine="pyarrow")

            del raw, cleaned
            gc.collect()

            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                info(f"{total_raw:,} rows read  ({elapsed:.0f}s elapsed)")

        elapsed = time.time() - t0
        print()
        kvs([
            ("Raw rows read", f"{total_raw:,}"),
            ("Cleaned rows", f"{total_cleaned:,}"),
            ("Parquet chunks", f"{i+1}"),
            ("Read time", f"{elapsed:.0f}s"),
        ])
        success("HDF5 → local Parquet complete")

        # ── 2. Spark reads local Parquet ─────────────────────────
        section("Phase 2 — Loading into Apache Spark")
        sdf = spark.read.parquet(f"file://{LOCAL_TEMP}")

        sdf = (
            sdf
            .withColumn("article_id", F.col("article_id").cast(LongType()))
            .withColumn("headline",   F.col("headline").cast(StringType()))
            .withColumn("timestamp",  F.to_timestamp("timestamp"))
            .withColumn("category",   F.col("category").cast(StringType()))
            .withColumn("section",    F.col("section").cast(StringType()))
            .withColumn("year",       F.col("year").cast("int"))
            .withColumn("month",      F.col("month").cast("int"))
        )

        row_count = sdf.count()
        success(f"Spark loaded {row_count:,} rows from {i+1} Parquet files")

        # ── 3. Write partitioned Parquet to GCS ──────────────────
        section("Phase 3 — Writing Partitioned Parquet to GCS")
        kv("Destination", METADATA_PATH)
        kv("Partition column", "year")

        t0 = time.time()
        (
            sdf.repartition("year")
            .write.mode("overwrite")
            .partitionBy("year")
            .parquet(METADATA_PATH)
        )
        w_elapsed = time.time() - t0
        success(f"GCS write completed in {w_elapsed:.0f}s")

        # ── 4. Ingestion Report ──────────────────────────────────
        header("STEP 1 — INGESTION REPORT")

        kvs([
            ("Total articles", f"{row_count:,}"),
            ("GCS path", METADATA_PATH),
            ("GCS bucket", f"gs://{GCS_BUCKET}/"),
        ])

        # Category distribution
        section("Category Distribution")
        cat_rows = (sdf.groupBy("category").count()
                    .orderBy(F.desc("count")).collect())
        tbl_rows = []
        for r in cat_rows:
            pct = r["count"] / row_count * 100
            tbl_rows.append((r["category"], f"{r['count']:,}", f"{pct:.1f}%"))
        table(["Category", "Count", "Pct"], tbl_rows)

        # Year distribution
        section("Year Distribution")
        year_rows = (sdf.groupBy("year").count()
                     .orderBy("year").collect())
        tbl_rows = [(str(r["year"]), f"{r['count']:,}") for r in year_rows]
        table(["Year", "Articles"], tbl_rows)

        # Schema
        section("Schema")
        sdf.printSchema()

        section("Sample Data (5 rows)")
        sdf.show(5, truncate=50)

        # Cleanup local temp
        shutil.rmtree(LOCAL_TEMP, ignore_errors=True)

    finally:
        spark.stop()

    done_banner("STEP 1 — DATA INGESTION", time.time() - t_start)


if __name__ == "__main__":
    main()
