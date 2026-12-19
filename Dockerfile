FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ATTN_BACKEND=sdpa \
    SPCONV_ALGO=native

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential ninja-build \
    libgl1 libglib2.0-0 libegl1-mesa libgles2-mesa \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Core RunPod + 3D post-processing + lossless debris filter (scipy, pygltflib)
RUN pip install --no-cache-dir \
    runpod boto3 requests pillow numpy scipy trimesh pygltflib \
    rembg onnxruntime-gpu huggingface_hub hf_transfer \
    imageio imageio-ffmpeg easydict opencv-python-headless plyfile \
    einops timm transformers diffusers accelerate safetensors kornia xatlas

# Clone Microsoft TRELLIS.2 (MIT License — 100% commercial-safe worldwide)
RUN git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.2.git /app/TRELLIS.2

COPY handler.py /app/handler.py

CMD ["python", "-u", "handler.py"]
