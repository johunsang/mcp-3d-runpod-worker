FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="8.6+PTX" \
    MAX_JOBS=2 \
    ATTN_BACKEND=sdpa \
    SPCONV_ALGO=native

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential cmake ninja-build libeigen3-dev \
    libjpeg-dev libgl1 libglib2.0-0 libegl1-mesa libgles2-mesa \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install official TRELLIS.2 PyTorch 2.6.0+cu124 (includes triton 3.2.0 required by FlexGEMM)
# and lock it via constraints file so downstream pip packages cannot upgrade torch to cu132
RUN pip install --no-cache-dir \
    torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124 \
    && pip freeze | grep -iE '^(torch|torchvision|torchaudio|nvidia-|triton)==' > /tmp/torch-constraints.txt \
    && cat /tmp/torch-constraints.txt

# Core RunPod + TRELLIS.2 Python deps + lossless debris filter (scipy, pygltflib)
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    -c /tmp/torch-constraints.txt \
    runpod boto3 requests pillow numpy scipy trimesh pygltflib \
    rembg onnxruntime-gpu huggingface_hub hf_transfer \
    imageio imageio-ffmpeg tqdm easydict opencv-python-headless plyfile \
    einops timm "transformers>=4.46,<5" diffusers accelerate safetensors "kornia<0.8.1" \
    xatlas lpips zstandard pandas \
    git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8 \
    && python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); assert torch.version.cuda == '12.4'"

# Clone Microsoft TRELLIS.2 (MIT License — 100% commercial-safe worldwide)
RUN git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.2.git /app/TRELLIS.2

# Compile official TRELLIS.2 CUDA extensions (--no-deps prevents o-voxel from recompiling CuMesh twice)
RUN git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast \
    && pip install --no-cache-dir --no-build-isolation --no-deps /tmp/nvdiffrast \
    && rm -rf /tmp/nvdiffrast

RUN git clone --depth 1 -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/nvdiffrec \
    && pip install --no-cache-dir --no-build-isolation --no-deps /tmp/nvdiffrec \
    && rm -rf /tmp/nvdiffrec

RUN git clone --depth 1 --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/CuMesh \
    && pip install --no-cache-dir --no-build-isolation --no-deps /tmp/CuMesh \
    && rm -rf /tmp/CuMesh

RUN git clone --depth 1 --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/FlexGEMM \
    && pip install --no-cache-dir --no-build-isolation --no-deps /tmp/FlexGEMM \
    && rm -rf /tmp/FlexGEMM

RUN pip install --no-cache-dir --no-build-isolation --no-deps /app/TRELLIS.2/o-voxel

# Verify all TRELLIS.2 imports succeed at build time
RUN python -c "import sys; sys.path.insert(0,'/app/TRELLIS.2'); import torch, o_voxel, cumesh, flex_gemm, nvdiffrast; from trellis2.pipelines import Trellis2ImageTo3DPipeline; print('[build] TRELLIS.2 + all CUDA extensions OK')"

COPY handler.py /app/handler.py

CMD ["python", "-u", "handler.py"]
