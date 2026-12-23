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

# Freeze base PyTorch 2.4.1+cu124 & CUDA 12.4 libs so downstream pip packages cannot upgrade torch to cu132
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio|nvidia-|triton)==' > /tmp/torch-constraints.txt \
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

# Upgrade triton to 3.2.0 (--no-deps) for FlexGEMM Autotuner 14-arg compatibility
RUN pip install --no-cache-dir --no-deps triton==3.2.0

# Install official pre-built flash-attn wheel matching base PyTorch 2.4 + CUDA 12 + Python 3.11 (2x faster inference)
RUN ABI=$(python3 -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") \
    && echo "[build] Installing flash_attn for cxx11abi=${ABI}" \
    && pip install --no-cache-dir --no-deps \
       "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.4cxx11abi${ABI}-cp311-cp311-linux_x86_64.whl" \
    && python3 -c "import flash_attn; print('[build] flash_attn OK:', flash_attn.__version__)"

ENV ATTN_BACKEND=flash_attn \
    SPARSE_ATTN_BACKEND=flash_attn

# Verify all TRELLIS.2 packages & compiled CUDA extensions are installed (CPU-safe check; triton driver activates on GPU)
RUN python -c "import sys, importlib.util; sys.path.insert(0,'/app/TRELLIS.2'); mods=['torch','triton','o_voxel','cumesh','flex_gemm','nvdiffrast','nvdiffrec_render','trellis2']; missing=[m for m in mods if importlib.util.find_spec(m) is None]; assert not missing, f'Missing: {missing}'; print('[build] All TRELLIS.2 + CUDA extensions verified:', mods)"

# Bake the three small helper models (~1.8GB) so they are never downloaded per worker.
# The 16GB microsoft/TRELLIS.2-4B comes from RunPod's cached model (endpoint setting "Model"),
# and handler.py falls back to Hugging Face when that cache is missing.
ENV HF_HOME=/app/hf
RUN python3 -c "from huggingface_hub import hf_hub_download as d; [d('microsoft/TRELLIS-image-large', 'ckpts/ss_dec_conv3d_16l8_fp16'+e) for e in ('.json','.safetensors')]; from transformers import DINOv3ViTModel, AutoModelForImageSegmentation as A; DINOv3ViTModel.from_pretrained('camenduru/dinov3-vitl16-pretrain-lvd1689m', revision='3c276edd87d6f6e569ff0c4400e086807d0f3881'); r='ee8863f3d5a45cee9a24359528309b5b8b8ced06'; A.from_pretrained('ZhengPeng7/BiRefNet', trust_remote_code=True, revision=r, code_revision=r); print('[build] helper models OK')"

# GPU kernel tuning measured on our own workers (handler.py {"diag": true}). Without it every
# fresh worker spends 65-80 paid seconds re-measuring. It affects speed only, not results.
ENV FLEX_GEMM_AUTOTUNE_CACHE_PATH=/app/autotune_cache.json
COPY autotune_cache.json /app/autotune_cache.json

COPY handler.py /app/handler.py

# Verify runtime python & handler imports at build time (fast cached layer)
RUN which python3 && python3 --version && python3 -c "import runpod, boto3, requests, torch, trimesh, scipy, pygltflib; print('[build] handler deps OK')"

# Clear NVIDIA entrypoint so RunPod runs python3 directly as PID 1 (prevents entrypoint exit code 127)
ENTRYPOINT []
CMD ["/usr/bin/python3", "-u", "/app/handler.py"]
