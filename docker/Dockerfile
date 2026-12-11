FROM nvcr.io/nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

LABEL org.opencontainers.image.title="Learn2Breath COPD post-CorrField candidate" \
      org.opencontainers.image.description="COPD-adapted UniGradICON, CorrField alpha 1.2, and locked supervised residual SVF"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip python-is-python3 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip
RUN python -m pip install torch==2.3.1 torchvision==0.18.1 \
      --index-url https://download.pytorch.org/whl/cu121
RUN python -m pip install -r /app/requirements.txt
RUN python -m pip install --no-deps monai==1.5.1

ENV MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/.cache

COPY infer_l2b_copd_fixed.py /app/infer_l2b_copd_fixed.py
COPY infer_l2b_copd_postcorr.py /app/infer_l2b.py
COPY postcorr_residual.py /app/postcorr_residual.py
COPY corrfield_anchor_svf.py /app/corrfield_anchor_svf.py
COPY weights/unigradicon_copd_step_000400.trch /app/weights/unigradicon_copd_step_000400.trch
COPY weights/postcorr_landmark_step_000025.trch /app/weights/postcorr_landmark_step_000025.trch
COPY weights/POSTCORR_LANDMARK_CHECKPOINT.sha256 /app/weights/POSTCORR_LANDMARK_CHECKPOINT.sha256
COPY third_party/Lung250M-4B/corrfield /app/third_party/Lung250M-4B/corrfield
COPY third_party/Lung250M-4B/LICENSE /app/third_party/Lung250M-4B/LICENSE

RUN mkdir -p /app/input /app/output && chmod 777 /app/output

ENTRYPOINT ["python", "-u", "/app/infer_l2b.py"]
