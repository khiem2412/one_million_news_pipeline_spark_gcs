#!/bin/bash
# ============================================================
# install_deps.sh
# Install Python dependencies inside Spark master container
# ============================================================
set -e

echo "=============================================="
echo "Installing Python dependencies..."
echo "=============================================="

# Install pip packages required for the pipeline
pip install --quiet --no-cache-dir \
    pandas \
    tables \
    h5py \
    pyarrow \
    numpy

echo "Dependencies installed successfully."
