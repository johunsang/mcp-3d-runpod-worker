FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="8.6;8.9" \
    MAX_JOBS=8 \
    ATTN_BACKEND=sdpa \
    SPCONV_ALGO=native

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential ninja-build \
    libjpeg-dev libgl1 libglib2.0-0 libegl1-mesa libgles2-mesa \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Core RunPod + TRELLIS.2 Python deps + lossless debris filter (scipy, pygltflib)
RUN pip install --no-cache-dir \
    runpod boto3 requests pillow numpy scipy trimesh pygltflib \
    rembg onnxruntime-gpu huggingface_hub hf_transfer \
    imageio imageio-ffmpeg tqdm easydict opencv-python-headless plyfile \
    einops timm transformers diffusers accelerate safetensors kornia \
    xatlas lpips zstandard pandas \
    git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

# Clone Microsoft TRELLIS.2 (MIT License — 100% commercial-safe worldwide)
RUN git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.2.git /app/TRELLIS.2

# Compile official TRELLIS.2 CUDA extensions for Ampere/Ada (8.6;8.9 = RTX 4090 / A5000 / L40S / A6000)
RUN mkdir -p /tmp/ext \
    && git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/ext/nvdiffrast \
    && pip install --no-cache-dir --no-build-isolation /tmp/ext/nvdiffrast \
    && git clone --depth 1 -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/ext/nvdiffrec \
    && pip install --no-cache-dir --no-build-isolation /tmp/ext/nvdiffrec \
    && git clone --depth 1 --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/ext/CuMesh \
    && pip install --no-cache-dir --no-build-isolation /tmp/ext/CuMesh \
    && git clone --depth 1 --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/ext/FlexGEMM \
    && pip install --no-cache-dir --no-build-isolation /tmp/ext/FlexGEMM \
    && pip install --no-cache-dir --no-build-isolation /app/TRELLIS.2/o-voxel \
    && rm -rf /tmp/ext

# Verify all TRELLIS.2 imports succeed at build time
RUN python -c "import sys; sys.path.insert(0,'/app/TRELLIS.2'); import torch, o_voxel, cumesh, flex_gemm, nvdiffrast; from trellis2.pipelines import Trellis2ImageTo3DPipeline; print('[build] TRELLIS.2 + all CUDA extensions OK')"

COPY handler.py /app/handler.py

CMD ["python", "-u", "handler.py"]
