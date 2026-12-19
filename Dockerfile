FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/hf_cache \
    ATTN_BACKEND=flash-attn \
    SPCONV_ALGO=native

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential ninja-build \
    python3.10 python3.10-dev python3-pip \
    libgl1 libglib2.0-0 libegl1-mesa libgles2-mesa \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

RUN python -m pip install --upgrade pip setuptools wheel

# PyTorch 2.5.1 + CUDA 12.4
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# RunPod SDK + Cloudflare R2 (S3-compatible) + 3D post-processing
RUN pip install runpod boto3 requests pillow trimesh pygltflib rembg onnxruntime-gpu

# Clone Microsoft TRELLIS.2 (MIT License — 100% commercial-safe worldwide)
WORKDIR /app
RUN git clone --recurse-submodules https://github.com/microsoft/TRELLIS.2.git /app/TRELLIS.2
WORKDIR /app/TRELLIS.2

# Install TRELLIS.2 core dependencies & CUDA extensions
RUN pip install -r requirements.txt || true
RUN pip install huggingface_hub hf_transfer

COPY handler.py /app/handler.py

WORKDIR /app
CMD ["python", "-u", "/app/handler.py"]
