FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/hf_cache \
    ATTN_BACKEND=sdpa \
    SPCONV_ALGO=native

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential ninja-build \
    python3.10 python3.10-dev python3-pip \
    libgl1 libglib2.0-0 libegl1-mesa libgles2-mesa \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

RUN python -m pip install --upgrade pip setuptools wheel

# PyTorch + CUDA 12.8 (supports RTX PRO 6000 Blackwell + L40S + H100 + A6000)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# RunPod SDK + Cloudflare R2 + 3D post-processing + lossless debris filter (scipy, pygltflib)
RUN pip install runpod boto3 requests pillow numpy scipy trimesh pygltflib rembg onnxruntime-gpu huggingface_hub hf_transfer

# Clone Microsoft TRELLIS.2 (MIT License — 100% commercial-safe worldwide)
WORKDIR /app
RUN git clone --recurse-submodules https://github.com/microsoft/TRELLIS.2.git /app/TRELLIS.2
WORKDIR /app/TRELLIS.2

# Install TRELLIS.2 core Python dependencies
RUN pip install imageio imageio-ffmpeg easydict opencv-python-headless plyfile utils3d einops timm transformers diffusers accelerate safetensors kornia xatlas open3d || true

COPY handler.py /app/handler.py

WORKDIR /app
ENTRYPOINT []
CMD ["/usr/bin/python3", "-u", "/app/handler.py"]
