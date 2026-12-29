# Exploratory sandbox image. Provisioning needs network; execution never does.
FROM python:3.11-slim
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir 'numpy>=2.0,<3' 'transformers>=4.51,<5' 'safetensors>=0.4'
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HOME=/tmp
USER 65534:65534
