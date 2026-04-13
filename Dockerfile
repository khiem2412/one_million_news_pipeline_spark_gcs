FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        openjdk-21-jre-headless \
        curl \
        procps \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
ENV PYSPARK_PYTHON=python3

# Install Python dependencies
RUN pip install --no-cache-dir \
    pyspark==3.5.1 \
    pandas \
    tables \
    h5py \
    pyarrow \
    numpy

# Copy GCS connector JAR into Spark jars directory
RUN SPARK_JARS=$(python3 -c "import pyspark; print(pyspark.__path__[0])")/jars && \
    echo "Downloading GCS connector to $SPARK_JARS" && \
    curl -sL -o $SPARK_JARS/gcs-connector-hadoop3-latest.jar \
      https://storage.googleapis.com/hadoop-lib/gcs/gcs-connector-hadoop3-latest.jar && \
    echo "GCS connector downloaded successfully"

ENV SPARK_HOME=/usr/local/lib/python3.11/site-packages/pyspark
ENV PATH=$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH

WORKDIR /opt/spark-app
