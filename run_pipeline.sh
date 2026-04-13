#!/bin/bash
# ============================================================
# run_pipeline.sh — End-to-end News Big Data Text Pipeline
# All data on Google Cloud Storage (GCS)
#
# Usage:
#   ./run_pipeline.sh              # Full pipeline
#   ./run_pipeline.sh --step 2     # Only step 2
#   ./run_pipeline.sh --from 3     # From step 3 onwards
# ============================================================
set -e

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'

GCS_BUCKET="${GCS_BUCKET:-bda501-ex3-news}"
START_STEP=0
ONLY_STEP=0
SKIP_BONUS=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --step)   ONLY_STEP=$2; shift 2 ;;
        --from)   START_STEP=$2; shift 2 ;;
        --skip-bonus) SKIP_BONUS=true; shift ;;
        --help)
            echo "Usage: $0 [--step N] [--from N] [--skip-bonus]"
            exit 0 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

log_info()    { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[OK]${NC} $1"; }
log_error()   { echo -e "${RED}[ERR]${NC} $1"; }

should_run() {
    local n=$1
    [[ $ONLY_STEP -ne 0 && $ONLY_STEP -ne $n ]] && return 1
    [[ $START_STEP -ne 0 && $n -lt $START_STEP ]] && return 1
    return 0
}

run_spark() {
    local step_num=$1 step_name=$2 script=$3 drv_mem=$4 exe_mem=$5

    should_run "$step_num" || return 0

    echo ""
    echo -e "${GREEN}══════════════════════════════════════════════════════════${NC}"
    echo -e "${GREEN} STEP $step_num: $step_name${NC}"
    echo -e "${GREEN}══════════════════════════════════════════════════════════${NC}"

    local t0=$(date +%s)
    docker exec spark-master spark-submit \
        --master spark://spark-master:7077 \
        --deploy-mode client \
        --driver-memory "$drv_mem" \
        --executor-memory "$exe_mem" \
        --executor-cores 2 \
        --conf spark.sql.adaptive.enabled=true \
        --conf spark.sql.shuffle.partitions=8 \
        --conf spark.default.parallelism=4 \
        --conf spark.network.timeout=600s \
        --conf spark.executor.heartbeatInterval=120s \
        --conf spark.serializer=org.apache.spark.serializer.KryoSerializer \
        /opt/spark-app/src/"$script"

    local elapsed=$(( $(date +%s) - t0 ))
    log_success "Step $step_num done in ${elapsed}s"
}

# ============================================================
# Pre-flight
# ============================================================
echo ""
log_info "News Big Data Text Pipeline (GCS: gs://$GCS_BUCKET/news/)"
echo ""

docker info > /dev/null 2>&1 || { log_error "Docker not running"; exit 1; }
[[ -f "./config/gcs-key.json" ]]         || { log_error "Missing config/gcs-key.json"; exit 1; }
[[ -f "./data/articles_mapped.h5" ]]     || { log_error "Missing data/articles_mapped.h5"; exit 1; }

# ============================================================
# Start cluster
# ============================================================
log_info "Starting Spark cluster..."
docker compose up -d --build 2>&1 | tail -5

log_info "Waiting for master..."
for i in $(seq 1 30); do
    docker exec spark-master curl -sf http://localhost:8080 > /dev/null 2>&1 && break
    sleep 2
done
docker exec spark-master curl -sf http://localhost:8080 > /dev/null 2>&1 \
    && log_success "Spark master ready — http://localhost:8080" \
    || { log_error "Master not ready after 60s"; exit 1; }

# Wait for worker registration
sleep 5

# ============================================================
# Run pipeline
# ============================================================
PIPELINE_T0=$(date +%s)

# Step 1 — heavier driver (pandas HDF5 reading in-process)
run_spark 1 "DATA INGESTION & STORAGE ON GCS" step1_ingestion.py 2g 1500m

# Steps 2-4 — heavier executor (Spark ML/SQL on GCS data)
run_spark 2 "DISTRIBUTED TEXT FEATURE ENGINEERING" step2_feature_engineering.py 1g 2g
run_spark 3 "DATA ANALYSIS WITH SPARK SQL"         step3_sql_analysis.py         1g 2g
run_spark 4 "MACHINE LEARNING WITH SPARK MLLIB"    step4_ml_classification.py    1g 2g

# Step 5 — Bonus
if [[ "$SKIP_BONUS" != "true" ]]; then
    run_spark 5 "BONUS: TEMPORAL DRIFT & PERFORMANCE" step5_bonus.py 1g 2g
fi

# ============================================================
# Summary
# ============================================================
TOTAL=$(( $(date +%s) - PIPELINE_T0 ))
echo ""
echo -e "${GREEN}══════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN} PIPELINE COMPLETE — ${TOTAL}s total${NC}"
echo -e "${GREEN}══════════════════════════════════════════════════════════${NC}"
echo ""
echo "  gs://$GCS_BUCKET/news/metadata/    — Parquet metadata"
echo "  gs://$GCS_BUCKET/news/features/    — Feature table"
echo "  gs://$GCS_BUCKET/news/results/sql/ — SQL analysis"
echo "  gs://$GCS_BUCKET/news/results/ml/  — ML models & metrics"
echo "  gs://$GCS_BUCKET/news/results/bonus/ — Bonus analysis"
echo ""
echo "  Verify: gsutil ls -r gs://$GCS_BUCKET/news/"
echo "  Stop:   docker compose down"
echo ""
#!/bin/bash
