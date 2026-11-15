# docker/airflow/Dockerfile
#
# Extends the pinned Apache Airflow 3.2.2 image with StockX Python dependencies
# so DAG tasks can import src/ and config/ directly inside LocalExecutor.

FROM apache/airflow:3.2.2

USER airflow

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

