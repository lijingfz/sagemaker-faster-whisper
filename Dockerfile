FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# System deps: python, ffmpeg libs (for audio decode), tini
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-dev \
      ffmpeg \
      libsndfile1 \
      ca-certificates curl git \
      tini \
    && rm -rf /var/lib/apt/lists/*

# App dir
WORKDIR /opt/program

# Python deps
COPY requirements.txt /opt/program/requirements.txt
RUN python3 -m pip install --upgrade pip \
 && python3 -m pip install --no-cache-dir -r requirements.txt

# Default runtime env (你可以在 create_model 的 Environment 覆盖这些)
ENV MODEL_ID="Systran/faster-whisper-large-v3" \
    DEVICE="cuda" \
    COMPUTE_TYPE="float16" \
    HF_HOME="/opt/ml/model/hf_cache" \
    MODEL_CACHE_DIR="/opt/ml/model/model_cache" \
    MAX_CONCURRENT="1" \
    RETURN_SEGMENTS="true" \
    DEFAULT_VAD_FILTER="true"

# Pre-download model during build
RUN mkdir -p /opt/ml/model/hf_cache /opt/ml/model/model_cache && \
    python3 -c "from huggingface_hub import snapshot_download; import os; \
    snapshot_download( \
        repo_id='Systran/faster-whisper-large-v3', \
        cache_dir='/opt/ml/model/hf_cache', \
        local_dir='/opt/ml/model/model_cache/Systran__faster-whisper-large-v3' \
    )"

# Copy code
COPY app.py inference.py serve /opt/program/
#COPY app.py inference.py /opt/program/
RUN chmod +x /opt/program/serve
ENV PATH="/opt/program:${PATH}"

EXPOSE 8080

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["serve"]

