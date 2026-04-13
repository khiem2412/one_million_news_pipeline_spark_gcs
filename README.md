# One Million News - Big Data Text Pipeline with Spark

## Tổng quan

Pipeline end-to-end xử lý 1 triệu headlines tin tức NYT sử dụng Apache Spark trên Docker, dữ liệu lưu trữ và xử lý trên Google Cloud Storage (GCS).

## Kiến trúc

```
Data Ingestion → GCS Storage → Feature Engineering → Spark SQL Analysis → ML Classification
     (Step 1)                        (Step 2)            (Step 3)             (Step 4)
                                                                            + Bonus (Step 5)
```

## Cấu trúc Project

```
asm3/
├── docker-compose.yml          # Spark cluster (1 master + 2 workers)
├── run_pipeline.sh             # Script chạy toàn bộ pipeline
├── requirements.txt            # Python dependencies
├── GCS_SETUP_GUIDE.md          # Hướng dẫn thiết lập GCS
├── src/
│   ├── config.py               # Cấu hình chung (paths, params)
│   ├── spark_utils.py          # Spark session factory
│   ├── step1_ingestion.py      # Data ingestion & storage
│   ├── step2_feature_engineering.py  # Text feature engineering
│   ├── step3_sql_analysis.py   # Spark SQL analysis
│   ├── step4_ml_classification.py    # ML with Spark MLlib
│   └── step5_bonus.py          # Temporal drift, performance, viz
├── scripts/
│   └── install_deps.sh         # Install dependencies
├── data/                       # Đặt articles_mapped.h5 ở đây
├── config/                     # GCS service account key (gcs-key.json)
└── jars/                       # GCS connector JAR (tự tải khi chạy)
```

## Yêu cầu

- Docker & Docker Compose
- ~4GB RAM khả dụng
- Google Cloud account + GCS bucket đã thiết lập
- GCS service account key (`config/gcs-key.json`)
- Dataset: [One Million News](https://www.kaggle.com/datasets/pooyagh/one-million-news)

## Hướng dẫn chạy

### 1. Tải dataset

```bash
# Cách 1: Dùng Kaggle CLI
pip install kaggle
kaggle datasets download -d pooyagh/one-million-news -p ./data --unzip

# Cách 2: Tải thủ công từ Kaggle, đặt vào ./data/
mkdir -p data
# Copy articles_mapped.h5 vào data/
```

### 2. Thiết lập GCS

Xem chi tiết tại [GCS_SETUP_GUIDE.md](GCS_SETUP_GUIDE.md)

```bash
# Tóm tắt: tạo bucket, service account, tải key
# Đặt key vào config/gcs-key.json
# Cấu hình bucket name trong src/config.py hoặc:
export GCS_BUCKET="your-bucket-name"
```

### 3. Chạy full pipeline

```bash
./run_pipeline.sh
```

### 4. Tùy chọn chạy

```bash
# Chỉ chạy 1 step
./run_pipeline.sh --step 1

# Chạy từ step 3 trở đi
./run_pipeline.sh --from 3

# Bỏ qua bonus
./run_pipeline.sh --skip-bonus

# Bỏ qua cài dependencies
./run_pipeline.sh --skip-deps
```

### 5. Dừng cluster

```bash
docker compose down
```

## Xác minh kết quả trên GCS

```bash
gsutil ls -r gs://<bucket>/news/
gsutil du -sh gs://<bucket>/news/
```

## Output (trên GCS)

| Step | Output | Mô tả |
|------|--------|--------|
| 1 | `gs://<bucket>/news/metadata/news_metadata.parquet` | Metadata đã clean, partitioned by year |
| 2 | `gs://<bucket>/news/features/features.parquet` | Features: length, ratio, TF-IDF |
| 3 | `gs://<bucket>/news/results/sql/` | Category/year distribution, feature stats |
| 4 | `gs://<bucket>/news/results/ml/` | Model metrics, predictions |
| 5 | `gs://<bucket>/news/results/bonus/` | Temporal drift, performance, viz data |

## Spark Web UI

Sau khi khởi động cluster:
- **Master UI**: http://localhost:8080
- **Application UI**: http://localhost:4040
- **Worker 1**: http://localhost:8081
- **Worker 2**: http://localhost:8082
