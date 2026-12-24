"""
High-Speed RunPod Serverless Worker for Microsoft TRELLIS.2 (MIT License)
Optimizations:
- Preloads TRELLIS.2 pipeline on container startup (pairs with RunPod FlashBoot + Network Volume)
- TF32 + cuDNN benchmark enabled for H100/L40S/4090
- Fast mode default (60k faces, 1024px PBR, ~10-18s on H100/L40S, ~3-5MB .glb)
- HD mode option (200k faces, 2048px PBR)
- Uploads directly to Cloudflare R2 (0 egress fee)
"""
import gc
import importlib
import io
import json
import os
import re
import sys
import time
import tempfile
import threading
from contextlib import contextmanager

# Must be set before torch loads. Without it large shapes failed with gigabytes reserved but split up.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import boto3
import numpy as np
import requests
import runpod
import torch
import trimesh
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def remove_floating_debris(glb_path: str, min_ratio: float = 0.03) -> None:
    """Losslessly remove tiny disconnected floating mesh fragments ('찌꺼기') in-place while preserving 100% of PBR UVs/textures."""
    try:
        from pygltflib import GLTF2
        gltf = GLTF2().load(glb_path)
        blob = bytearray(gltf.binary_blob())
        changed = False
        for mesh in gltf.meshes:
            for prim in mesh.primitives:
                if prim.indices is None or prim.attributes.POSITION is None:
                    continue
                pos_acc = gltf.accessors[prim.attributes.POSITION]
                pos_bv = gltf.bufferViews[pos_acc.bufferView]
                pos_off = (pos_bv.byteOffset or 0) + (pos_acc.byteOffset or 0)
                verts = np.frombuffer(blob, dtype=np.float32, count=pos_acc.count * 3, offset=pos_off).reshape(-1, 3)

                idx_acc = gltf.accessors[prim.indices]
                idx_bv = gltf.bufferViews[idx_acc.bufferView]
                idx_off = (idx_bv.byteOffset or 0) + (idx_acc.byteOffset or 0)
                dt = np.uint32 if idx_acc.componentType == 5125 else np.uint16
                indices = np.frombuffer(blob, dtype=dt, count=idx_acc.count, offset=idx_off).reshape(-1, 3)
                if len(indices) < 1000:
                    continue

                quant = np.round(verts * 10000).astype(np.int64)
                _, inv = np.unique(quant, axis=0, return_inverse=True)
                f = inv[indices]
                edges = np.vstack([
                    np.stack([f[:, 0], f[:, 1]], axis=1),
                    np.stack([f[:, 1], f[:, 2]], axis=1),
                    np.stack([f[:, 2], f[:, 0]], axis=1),
                ])
                n_u = int(inv.max()) + 1
                adj = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_u, n_u))
                _, labels = connected_components(adj, directed=False)
                face_comp = labels[f[:, 0]]
                counts = np.bincount(face_comp)
                min_faces = max(300, int(len(indices) * min_ratio))
                keep = np.isin(face_comp, np.where(counts >= min_faces)[0])
                if keep.any() and (~keep).sum() > 0:
                    new_idx = indices[keep].astype(dt).reshape(-1)
                    new_bytes = new_idx.tobytes()
                    blob[idx_off : idx_off + len(new_bytes)] = new_bytes
                    idx_acc.count = int(len(new_idx))
                    changed = True
        if changed:
            gltf.set_binary_blob(bytes(blob))
            gltf.save(glb_path)
    except Exception as e:
        print(f"Debris cleanup skipped: {e}")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

sys.path.insert(0, "/app/TRELLIS.2")

_BOOT_T = time.time()
_PIPELINE = None
_S3_CLIENT = None

# Revisions baked into the image (see Dockerfile). Pinned because BiRefNet runs remote code.
DINO_REPO = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
DINO_REV = "3c276edd87d6f6e569ff0c4400e086807d0f3881"
BIREFNET_REPO = "ZhengPeng7/BiRefNet"
BIREFNET_REV = "ee8863f3d5a45cee9a24359528309b5b8b8ced06"
HF_CACHE_ROOT = "/runpod-volume/huggingface-cache/hub"

# One GPU, one user at a time: the boot warm-up and real jobs take turns on this lock.
_GPU_LOCK = threading.RLock()
_JOBS_WAITING = 0
_WARM = {"state": "booting", "load_sec": None, "first_pass_sec": None, "model_source": None, "error": None}
_TIMINGS = {}
_STAGE = {"name": None}

# Working sizes, largest first. A shape that does not fit in GPU memory is redone at the next size.
# One that is too big even for the smallest is refused before the expensive steps.
SIZES = (1024, 768)
_SIZE = {"limit": SIZES[0], "used": None, "tokens": None, "max_tokens": 0}
# Shapes with more tokens than this start at a slightly smaller size instead of failing first.
# Measured on an RTX 4090 (23.5 GiB). 2K: 21,800 always fit, 25,498 and 25,663 ran out in the mesh
# step (one shape of 26,063 did fit). 1K skips the remesh and fits 32,360.
# 0 in the environment means no limit.
TOKENS_PER_GB = {True: 25000 / 23.5, False: 35000 / 23.5}  # keyed by remesh
MAX_SHAPE_TOKENS = os.environ.get("MAX_SHAPE_TOKENS")
# RunPod kills a job at 600s without saying where it was. Give up before that, and say so.
JOB_LIMIT_SEC = 480
ROWS = 1 << 20


def _timed(name, fn):
    def wrapper(*args, **kwargs):
        t = time.time()
        outer, _STAGE["name"] = _STAGE["name"], name
        try:
            result = fn(*args, **kwargs)
            _STAGE["name"] = outer  # left as is on an error, so the failing step can be reported
            return result
        finally:
            _TIMINGS[name] = round(_TIMINGS.get(name, 0) + time.time() - t, 2)
    return wrapper


def resolve_model_path(model_id: str) -> str:
    """Use the RunPod cached model when it is complete, otherwise download from Hugging Face."""
    root = os.path.join(HF_CACHE_ROOT, "models--" + model_id.replace("/", "--"))
    snapshots = os.path.join(root, "snapshots")
    try:
        candidates = []
        ref = os.path.join(root, "refs", "main")
        if os.path.exists(ref):
            with open(ref) as f:
                candidates.append(f.read().strip())
        if os.path.isdir(snapshots):
            candidates += sorted(os.listdir(snapshots))
        for rev in candidates:
            path = os.path.join(snapshots, rev)
            cfg = os.path.join(path, "pipeline.json")
            if not rev or not os.path.exists(cfg):
                continue
            with open(cfg) as f:
                files = [v for v in json.load(f)["args"]["models"].values() if v.startswith("ckpts/")]
            if all(os.path.exists(os.path.join(path, v + ext)) for v in files for ext in (".json", ".safetensors")):
                return path
    except Exception as e:
        print(f"[MESH100] cached model check failed: {e}", flush=True)
    return model_id


class NearestSizeCache(dict):
    """FlexGEMM re-runs its speed tuning for each new object size, and one kernel keys on the exact
    voxel count, so it re-tuned on every job. Tuning only affects speed, never the result, so reuse
    the answer measured at the nearest size (at most two powers of two away)."""

    @staticmethod
    def _split(key):
        m = re.match(r"\((?:2\^)?(\d+), (.*)", key)
        if not m:
            return None
        size, rest = int(m.group(1)), m.group(2)
        exact = re.match(r"(\d{5,}), (.*)", rest)
        return (size, int(exact.group(1)), exact.group(2)) if exact else (size, 0, rest)

    def _nearest(self, key):
        want = self._split(key)
        if want is None:
            return None
        best = None
        for other in self.keys():
            have = self._split(other)
            if have is None or have[2] != want[2] or bool(have[1]) != bool(want[1]):
                continue
            step = abs(have[0] - want[0])
            if step <= 2 and (best is None or (step, abs(have[1] - want[1])) < best[0]):
                best = ((step, abs(have[1] - want[1])), other)
        return best and best[1]

    def __contains__(self, key):
        return dict.__contains__(self, key) or self._nearest(key) is not None

    def __missing__(self, key):
        near = self._nearest(key)
        if near is None:
            raise KeyError(key)
        return dict.__getitem__(self, near)


def reuse_kernel_tuning():
    """The results shipped in the image are loaded by flex_gemm on import (Dockerfile sets the path)."""
    try:
        import flex_gemm
        from flex_gemm.utils import autotuner
        count = 0

        def wrap(module_name):
            nonlocal count
            for attr in vars(importlib.import_module(module_name)).values():
                if isinstance(attr, (autotuner.PersistentCacheAutoTuner, autotuner.TritonPersistentCacheAutotuner)):
                    if not isinstance(attr.cache, NearestSizeCache):
                        attr.cache = NearestSizeCache(attr.cache)
                        count += len(attr.cache)
        autotuner.walk_package("flex_gemm", wrap)
        _WARM["tuned_kernels"] = count
    except Exception as e:
        print(f"[MESH100] kernel tuning reuse skipped: {e}", flush=True)


_RANDOM_INITS = ("uniform_", "normal_", "trunc_normal_", "xavier_uniform_", "xavier_normal_",
                 "kaiming_uniform_", "kaiming_normal_")


@contextmanager
def skip_random_init():
    """Weights are overwritten by the checkpoint, so filling billions of them with random
    numbers first only burns paid GPU time."""
    saved = {n: getattr(torch.nn.init, n) for n in _RANDOM_INITS}
    try:
        for n in _RANDOM_INITS:
            setattr(torch.nn.init, n, lambda tensor, *args, **kwargs: tensor)
        yield
    finally:
        for n, fn in saved.items():
            setattr(torch.nn.init, n, fn)


def fast_model_loader(trellis_models):
    """trellis2.models.from_pretrained without the random init. A checkpoint that does not cover
    every parameter goes through the original loader, because its extra weights need that init."""
    original = trellis_models.from_pretrained

    def load(path, **kwargs):
        from safetensors.torch import load_file
        t = time.time()
        if not (os.path.exists(path + ".json") and os.path.exists(path + ".safetensors")):
            parts = path.split("/")
            # Same rule as the original: "<org>/<repo>/<file>"; raises for a missing local path.
            from huggingface_hub import hf_hub_download
            repo, name = "/".join(parts[:2]), "/".join(parts[2:])
            files = [hf_hub_download(repo, name + ext) for ext in (".json", ".safetensors")]
        else:
            files = [path + ".json", path + ".safetensors"]
        with open(files[0]) as f:
            config = json.load(f)
        with skip_random_init():
            model = getattr(trellis_models, config["name"])(**config["args"], **kwargs)
        built = time.time()
        missing = model.load_state_dict(load_file(files[1]), strict=False).missing_keys
        params = {n for n, _ in model.named_parameters()}
        if params & set(missing):
            print(f"[MESH100] {path}: incomplete checkpoint, using the original loader", flush=True)
            return original(path, **kwargs)
        _WARM.setdefault("models", {})[path.split("/")[-1]] = [round(built - t, 1), round(time.time() - built, 1)]
        return model
    return load


class TooComplex(RuntimeError):
    pass


def lighter_decoder():
    """Same numbers, less memory: do the decoder's full-precision steps a block of rows at a time."""
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from trellis2.modules.norm import LayerNorm32
    norm_forward = LayerNorm32.forward

    def by_rows(self, x):
        if torch.is_grad_enabled() or x.dim() != 2 or x.shape[0] <= ROWS:
            return norm_forward(self, x)
        out = torch.empty_like(x)
        for i in range(0, x.shape[0], ROWS):
            out[i:i + ROWS] = norm_forward(self, x[i:i + ROWS])
        return out
    LayerNorm32.forward = by_rows

    decoder_forward = SparseUnetVaeDecoder.forward

    def decode(self, x, guide_subs=None, return_subs=False):
        if self.training or torch.is_grad_enabled():
            return decoder_forward(self, x, guide_subs=guide_subs, return_subs=return_subs)
        assert guide_subs is None or not self.pred_subdiv
        assert not return_subs or self.pred_subdiv
        h = self.from_latent(x).type(self.dtype)
        subs = []
        for i, blocks in enumerate(self.blocks):
            for j, block in enumerate(blocks):
                if i == len(self.blocks) - 1 or j < len(blocks) - 1:
                    h = block(h)
                elif self.pred_subdiv:
                    h, sub = block(h)
                    subs.append(sub)
                else:
                    h = block(h, subdiv=guide_subs[i] if guide_subs is not None else None)
        last = self.output_layer
        out = torch.cat([
            torch.nn.functional.linear(
                torch.nn.functional.layer_norm(f.type(x.dtype), f.shape[-1:]), last.weight, last.bias)
            for f in h.feats.split(ROWS)
        ])
        h = h.replace(out)
        return (h, subs) if return_subs else h
    SparseUnetVaeDecoder.forward = decode


def sample_shape_cascade(self, lr_cond, cond, flow_model_lr, flow_model, lr_resolution, resolution, coords,
                         sampler_params={}, max_num_tokens=49152):
    """TRELLIS.2's own cascade, except that the final size can go below 1024 (see SIZES)."""
    from trellis2.modules.sparse import SparseTensor
    params = {**self.shape_slat_sampler_params, **sampler_params}
    std = torch.tensor(self.shape_slat_normalization["std"])[None].to(self.device)
    mean = torch.tensor(self.shape_slat_normalization["mean"])[None].to(self.device)

    def sample(model, model_cond, at):
        noise = SparseTensor(feats=torch.randn(at.shape[0], model.in_channels).to(self.device), coords=at)
        if self.low_vram:
            model.to(self.device)
        slat = self.shape_slat_sampler.sample(
            model, noise, **model_cond, **params, verbose=True, tqdm_desc="Sampling shape SLat").samples
        if self.low_vram:
            model.cpu()
        return slat * std + mean

    slat = sample(flow_model_lr, lr_cond, coords)
    decoder = self.models["shape_slat_decoder"]
    if self.low_vram:
        decoder.to(self.device)
        decoder.low_vram = True
    fine = decoder.upsample(slat, upsample_times=4)
    if self.low_vram:
        decoder.cpu()
        decoder.low_vram = False

    size = min(resolution, _SIZE["limit"])
    while True:
        at = torch.cat([
            fine[:, :1],
            ((fine[:, 1:] + 0.5) / lr_resolution * (size // 16)).int(),
        ], dim=1).unique(dim=0)
        if not _SIZE["max_tokens"] or at.shape[0] <= _SIZE["max_tokens"]:
            break
        if size <= SIZES[-1]:
            _SIZE.update(used=size, tokens=at.shape[0])
            raise TooComplex("too many shape tokens")
        size -= 128
    _SIZE.update(used=size, tokens=at.shape[0])
    print(f"[MESH100] shape tokens={at.shape[0]} size={size}", flush=True)
    return sample(flow_model, cond, at), size


def then_free_cache(fn):
    # The mesh library allocates outside torch, so hand torch's unused memory back to the GPU.
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        torch.cuda.empty_cache()
        return result
    return wrapper


def get_pipeline():
    global _PIPELINE
    with _GPU_LOCK:
        if _PIPELINE is not None:
            return _PIPELINE
        t = time.time()
        from transformers import AutoModelForImageSegmentation
        try:
            from transformers import DINOv3ViTModel
            _orig_dino = DINOv3ViTModel.from_pretrained.__func__

            @classmethod
            def _patched_dino(cls, name, *args, **kwargs):
                if name == "facebook/dinov3-vitl16-pretrain-lvd1689m" and not os.environ.get("HF_TOKEN"):
                    name = DINO_REPO
                    kwargs.setdefault("revision", DINO_REV)
                return _orig_dino(cls, name, *args, **kwargs)
            DINOv3ViTModel.from_pretrained = _patched_dino
        except Exception as e:
            print(f"[MESH100] DINOv3 patch note: {e}", flush=True)

        _orig_seg = AutoModelForImageSegmentation.from_pretrained.__func__

        @classmethod
        def _patched_seg(cls, name, *args, **kwargs):
            if name in ("briaai/RMBG-2.0", BIREFNET_REPO):
                name = BIREFNET_REPO
                kwargs.setdefault("revision", BIREFNET_REV)
                kwargs.setdefault("code_revision", BIREFNET_REV)
            return _orig_seg(cls, name, *args, **kwargs)
        AutoModelForImageSegmentation.from_pretrained = _patched_seg

        from trellis2 import models as trellis_models
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        reuse_kernel_tuning()
        lighter_decoder()
        _WARM["import_sec"] = round(time.time() - t, 2)

        # The 1024 cascade never uses this 2.6GB model.
        Trellis2ImageTo3DPipeline.model_names_to_load = [
            n for n in Trellis2ImageTo3DPipeline.model_names_to_load if n != "tex_slat_flow_model_512"
        ]
        model_id = os.environ.get("TRELLIS_MODEL_ID", "microsoft/TRELLIS.2-4B")
        path = resolve_model_path(model_id)
        _WARM["model_source"] = "runpod-cache" if path != model_id else "huggingface"
        original_loader = trellis_models.from_pretrained
        trellis_models.from_pretrained = fast_model_loader(trellis_models)
        try:
            pipe = Trellis2ImageTo3DPipeline.from_pretrained(path)
        finally:
            trellis_models.from_pretrained = original_loader
        # low_vram moves every model on and off the GPU at each step. Together they use about 22GB
        # and the mesh step needs more on top: a 24GB card ran out, so only 40GB+ keeps them there.
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        pipe.low_vram = vram_gb < 40 or os.environ.get("LOW_VRAM") == "1"
        t_gpu = time.time()
        pipe.cuda()
        _WARM["to_gpu_sec"] = round(time.time() - t_gpu, 2)
        pipe.sample_shape_slat_cascade = sample_shape_cascade.__get__(pipe)
        pipe.decode_tex_slat = then_free_cache(pipe.decode_tex_slat)
        for name in ("preprocess_image", "sample_sparse_structure", "sample_shape_slat",
                     "sample_shape_slat_cascade", "sample_tex_slat", "decode_shape_slat",
                     "decode_tex_slat", "decode_latent"):
            setattr(pipe, name, _timed(name, getattr(pipe, name)))
        _PIPELINE = pipe
        _WARM["load_sec"] = round(time.time() - t, 2)
        print(f"[MESH100] model ready in {_WARM['load_sec']}s from {_WARM['model_source']}", flush=True)
        return _PIPELINE


def make_mesh(pipe, images: list, seed: int):
    if len(images) == 1:
        return pipe.run(images[0], seed=seed)[0]
    return run_pipeline_multiview(pipe, images, seed=seed)


def is_out_of_memory(e: Exception) -> bool:
    # CuMesh and nvdiffrast allocate outside torch and raise a plain RuntimeError.
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


TOO_COMPLEX = ("이 이미지는 모양이 너무 복잡해 만들 수 없습니다. 같은 이미지로 다시 시도해도 결과는 같습니다. "
               "더 단순한 이미지를 사용해 주세요. (This image is too complex to build. Please use a simpler one.)")


class OutOfGpuMemory(RuntimeError):
    pass


def gpu_free_gb():
    return round(torch.cuda.mem_get_info()[0] / 1e9, 1)


def recover_gpu(pipe) -> bool:
    """Free everything after running out of memory. False means this process cannot be trusted any more."""
    pipe.low_vram = True
    for _ in range(3):
        # A failed allocation outside torch is reported again by the next torch call. Absorb it here.
        try:
            for m in [*pipe.models.values(), pipe.image_cond_model, pipe.rembg_model]:
                if m is not None:
                    m.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            torch.zeros(1, device="cuda").add_(1).item()
            free, total = torch.cuda.mem_get_info()
            return total - free < 3e9
        except Exception as e:
            print(f"[MESH100] clearing GPU error: {str(e)[:120]}", flush=True)
    return False


def max_tokens(remesh: bool) -> int:
    if MAX_SHAPE_TOKENS:
        return int(MAX_SHAPE_TOKENS)
    return int(torch.cuda.get_device_properties(0).total_memory / 2**30 * TOKENS_PER_GB[remesh])


def make_glb(pipe, images: list, seed: int, decimation_target: int, texture_size: int, remesh: bool,
             timings: dict, attempts: list):
    """Image to GLB. If the GPU runs out of memory, redo it at the next smaller size: the same size
    would only fail again. Each failed try is added to attempts."""
    started = time.time()
    _SIZE["max_tokens"] = max_tokens(remesh)
    for size in SIZES:
        if attempts and size >= attempts[-1]["size"]:
            continue
        _SIZE.update(limit=size, used=None, tokens=None)
        try:
            t = time.time()
            with torch.inference_mode():
                mesh_out = make_mesh(pipe, images, seed)
            timings["generate"] = round(time.time() - t, 2)
            torch.cuda.empty_cache()
            t = time.time()
            _STAGE["name"] = "to_glb"
            glb = mesh_to_glb(mesh_out, decimation_target, texture_size, remesh)
            timings["to_glb"] = round(time.time() - t, 2)
            return glb
        except Exception as e:
            if not is_out_of_memory(e):
                raise
            attempts.append({"size": _SIZE["used"] or size, "tokens": _SIZE["tokens"], "stage": _STAGE["name"],
                             "sec": round(time.time() - t, 1), "error": str(e)[:200]})
        print(f"[MESH100] out of GPU memory: {attempts[-1]}", flush=True)
        _WARM["oom_fallback"] = _WARM.get("oom_fallback", 0) + 1
        mesh_out = None
        _STAGE["name"] = None
        # Stop early enough to report the failure before RunPod's 600s limit.
        if not recover_gpu(pipe) or time.time() - started > 400:
            break
    raise OutOfGpuMemory(TOO_COMPLEX)


def warm_up():
    """Runs in the background from boot: load the model, then one throwaway pass so the
    first-use GPU kernel setup is done before a customer job. A waiting job always goes first."""
    try:
        with _GPU_LOCK:
            _WARM["state"] = "loading"
            pipe = get_pipeline()
            _WARM["state"] = "loaded"
        with _GPU_LOCK:
            if _JOBS_WAITING:
                return
            t = time.time()
            sample_dir = "/app/TRELLIS.2/assets/example_image"
            sample = Image.open(os.path.join(sample_dir, sorted(os.listdir(sample_dir))[0])).convert("RGBA")
            flat = Image.new("RGBA", sample.size, (255, 255, 255, 255))
            flat.alpha_composite(sample)
            with torch.inference_mode():
                mesh_to_glb(pipe.run(flat, seed=1)[0], 80000, 1024, False)
            torch.cuda.empty_cache()
            _WARM["first_pass_sec"] = round(time.time() - t, 2)
            _WARM["state"] = "ready"
            print(f"[MESH100] first pass done in {_WARM['first_pass_sec']}s", flush=True)
    except Exception as e:
        # Never fatal: the job path loads the model itself when needed.
        _WARM["state"] = "error"
        _WARM["error"] = str(e)[:300]
        print(f"[MESH100] warm-up failed: {e}", flush=True)


def worker_info() -> dict:
    return {
        **_WARM,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "uptime_sec": round(time.time() - _BOOT_T, 1),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else None,
    }


def get_s3():
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = boto3.client(
            "s3",
            endpoint_url=os.environ["R2_ENDPOINT_URL"],
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )
    return _S3_CLIENT


def upload_to_r2(local_path: str, key: str, content_type: str) -> str:
    # Preferred: upload directly through our Cloudflare Worker R2 endpoint (zero S3 keys needed)
    upload_base = os.environ.get("UPLOAD_BASE_URL", "").rstrip("/")
    upload_secret = os.environ.get("UPLOAD_SECRET", "")
    if upload_base and upload_secret:
        with open(local_path, "rb") as f:
            r = requests.put(
                f"{upload_base}/internal/upload/{key}",
                data=f,
                headers={"X-Upload-Secret": upload_secret, "Content-Type": content_type},
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["url"]

    # Fallback: direct S3-compatible R2 upload
    bucket = os.environ["R2_BUCKET_NAME"]
    get_s3().upload_file(local_path, bucket, key, ExtraArgs={"ContentType": content_type})
    public_base = os.environ["R2_PUBLIC_BASE_URL"].rstrip("/")
    return f"{public_base}/{key}"


MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_DIM = 4096
INFER_MAX_SIDE = 2048
Image.MAX_IMAGE_PIXELS = 16_777_216


def _validate_and_normalize_image(raw_bytes: bytes) -> Image.Image:
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds 5MB limit")
    img = Image.open(io.BytesIO(raw_bytes))
    w, h = img.size
    if w < 64 or h < 64:
        raise ValueError(f"Image too small ({w}x{h}); minimum 64x64")
    if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM or (w * h) > Image.MAX_IMAGE_PIXELS:
        raise ValueError(f"Image exceeds max dimensions ({w}x{h}); maximum 4096x4096 (16MP)")
    img = img.convert("RGBA")
    if max(w, h) > INFER_MAX_SIDE:
        img.thumbnail((INFER_MAX_SIDE, INFER_MAX_SIDE), Image.Resampling.LANCZOS)
    return img


def load_image(image_url: str) -> Image.Image:
    if image_url.startswith("data:"):
        import base64
        if len(image_url) > 7_100_000:
            raise ValueError("Base64 image exceeds 5MB limit")
        _, b64 = image_url.split(",", 1)
        raw = base64.b64decode(b64)
        return _validate_and_normalize_image(raw)
    with requests.get(image_url, timeout=15, stream=True) as resp:
        resp.raise_for_status()
        cl = int(resp.headers.get("Content-Length") or 0)
        if cl > MAX_IMAGE_BYTES:
            raise ValueError("Remote image exceeds 5MB limit")
        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > MAX_IMAGE_BYTES:
                raise ValueError("Remote image stream exceeds 5MB limit")
    return _validate_and_normalize_image(bytes(buf))


@contextmanager
def inject_sampler_multi_image(pipe, sampler_name: str, num_images: int):
    sampler = getattr(pipe, sampler_name)
    old_fn = sampler._inference_model
    counter = {"value": 0}

    def _new_inference_model(self_sampler, model, x_t, t, cond, **kwargs):
        idx = counter["value"] % num_images
        counter["value"] += 1
        return old_fn(model, x_t, t, cond=cond[idx : idx + 1], **kwargs)

    sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))
    try:
        yield
    finally:
        sampler._inference_model = old_fn


def run_pipeline_multiview(pipe, images: list, seed: int = 42):
    pre_imgs = [pipe.preprocess_image(im) for im in images]
    n = len(pre_imgs)
    torch.manual_seed(seed)

    c512 = torch.cat([pipe.get_cond([im], 512)["cond"] for im in pre_imgs], dim=0)
    cond_512 = {"cond": c512, "neg_cond": torch.zeros_like(c512[:1])}
    pipeline_type = pipe.default_pipeline_type
    cond_1024 = None
    if pipeline_type != "512":
        c1024 = torch.cat([pipe.get_cond([im], 1024)["cond"] for im in pre_imgs], dim=0)
        cond_1024 = {"cond": c1024, "neg_cond": torch.zeros_like(c1024[:1])}

    ss_res = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}[pipeline_type]
    with inject_sampler_multi_image(pipe, "sparse_structure_sampler", n):
        coords = pipe.sample_sparse_structure(cond_512, ss_res, num_samples=1)

    if pipeline_type == "512":
        with inject_sampler_multi_image(pipe, "shape_slat_sampler", n):
            shape_slat = pipe.sample_shape_slat(
                cond_512, pipe.models["shape_slat_flow_model_512"], coords
            )
        tex_cond, tex_model, res = cond_512, pipe.models["tex_slat_flow_model_512"], 512
    elif pipeline_type == "1024":
        with inject_sampler_multi_image(pipe, "shape_slat_sampler", n):
            shape_slat = pipe.sample_shape_slat(
                cond_1024, pipe.models["shape_slat_flow_model_1024"], coords
            )
        tex_cond, tex_model, res = cond_1024, pipe.models["tex_slat_flow_model_1024"], 1024
    else:
        target_res = 1024 if pipeline_type == "1024_cascade" else 1536
        with inject_sampler_multi_image(pipe, "shape_slat_sampler", n):
            shape_slat, res = pipe.sample_shape_slat_cascade(
                cond_512,
                cond_1024,
                pipe.models["shape_slat_flow_model_512"],
                pipe.models["shape_slat_flow_model_1024"],
                512,
                target_res,
                coords,
            )
        tex_cond, tex_model = cond_1024, pipe.models["tex_slat_flow_model_1024"]

    with inject_sampler_multi_image(pipe, "tex_slat_sampler", n):
        tex_slat = pipe.sample_tex_slat(tex_cond, tex_model, shape_slat)

    torch.cuda.empty_cache()
    return pipe.decode_latent(shape_slat, tex_slat, res)[0]


def mesh_to_glb(mesh_out, decimation_target: int, texture_size: int, remesh: bool):
    import o_voxel
    return o_voxel.postprocess.to_glb(
        vertices=mesh_out.vertices,
        faces=mesh_out.faces,
        attr_volume=mesh_out.attrs,
        coords=mesh_out.coords,
        attr_layout=mesh_out.layout,
        voxel_size=mesh_out.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=remesh,
    )


def handler(job):
    global _JOBS_WAITING
    inp = job.get("input", {})
    if inp.get("warmup"):
        # Booting this worker already started warm_up(); return at once so the queue stays free.
        return {"warmup": True, "worker": worker_info()}
    if inp.get("diag"):
        # GPU kernel tuning results measured on this worker, to bake into the image.
        with _GPU_LOCK:
            path = os.environ.get("FLEX_GEMM_AUTOTUNE_CACHE_PATH") or os.path.expanduser("~/.flex_gemm/autotune_cache.json")
            tuned = None
            if os.path.exists(path):
                with open(path) as f:
                    tuned = json.load(f)
            return {"worker": worker_info(), "autotune": tuned}
    _JOBS_WAITING += 1
    attempts, done = [], {}

    def work():
        try:
            done["result"] = generate(job, inp, attempts)
        except BaseException as e:
            done["error"] = e
    try:
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join(JOB_LIMIT_SEC)
        if thread.is_alive():
            now = {"stage": _STAGE["name"], "size": _SIZE["used"], "tokens": _SIZE["tokens"], "timings": dict(_TIMINGS)}
            print(f"[MESH100] job limit reached: {now} {attempts}", flush=True)
            return {"error": "생성 시간이 너무 오래 걸려 중단했습니다. 더 단순한 이미지로 다시 시도해 주세요. "
                    + json.dumps([*attempts, now]), "refresh_worker": True}
        if isinstance(done.get("error"), TooComplex):
            now = {"refused": True, "size": _SIZE["used"], "tokens": _SIZE["tokens"], "timings": dict(_TIMINGS)}
            print(f"[MESH100] refused, too complex: {now}", flush=True)
            return {"error": f"{TOO_COMPLEX} {json.dumps([*attempts, now])}"}
        if isinstance(done.get("error"), OutOfGpuMemory):
            # A fresh worker, so that the next job does not inherit a full GPU.
            return {"error": str(done["error"]) + " " + json.dumps(attempts), "refresh_worker": True}
        if "error" in done:
            raise done["error"]
        return done["result"]
    finally:
        _JOBS_WAITING -= 1


def generate(job, inp, attempts):
    t0 = time.time()
    urls = []
    if inp.get("image_url"):
        urls.append(inp["image_url"])
    if inp.get("back_image_url"):
        urls.append(inp["back_image_url"])
    extra = inp.get("image_urls")
    if isinstance(extra, list):
        for u in extra:
            if isinstance(u, str) and u.strip() and u not in urls:
                urls.append(u)
    urls = urls[:4]
    if not urls:
        return {"error": "Missing required field: image_url"}

    job_id = inp.get("job_id") or job.get("id", f"job-{int(t0)}")
    formats = inp.get("formats", ["glb", "stl"])
    texture_size = int(inp.get("texture_size", 1024))
    default_faces = 40000 if texture_size <= 512 else (80000 if texture_size <= 1024 else 200000)
    decimation_target = int(inp.get("decimation_target", default_faces))
    use_remesh = texture_size >= 2048
    seed = int(inp.get("seed", 42))

    images = [load_image(u) for u in urls]
    print(f"[MESH100] job={job_id} views={len(images)} tex={texture_size} faces={decimation_target} remesh={use_remesh}", flush=True)

    with _GPU_LOCK:
        pipe = get_pipeline()
        timings = {"wait_model": round(time.time() - t0, 2)}
        _TIMINGS.clear()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        free_at_start = gpu_free_gb()
        _STAGE["name"] = None
        glb = make_glb(pipe, images, seed, decimation_target, texture_size, use_remesh, timings, attempts)
        timings.update(_TIMINGS)
        worker = {**worker_info(), "low_vram": getattr(pipe, "low_vram", None), "free_gb_at_start": free_at_start,
                  "shape_size": _SIZE["used"], "shape_tokens": _SIZE["tokens"], "attempts": attempts}

    t_save = time.time()
    results = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        glb_path = os.path.join(tmpdir, f"{job_id}.glb")
        glb.export(glb_path)
        remove_floating_debris(glb_path)

        if "glb" in formats:
            results["glb_url"] = upload_to_r2(glb_path, f"outputs/{job_id}.glb", "model/gltf-binary")

        if "stl" in formats:
            stl_path = os.path.join(tmpdir, f"{job_id}.stl")
            tri = trimesh.load(glb_path, force="mesh")
            tri.export(stl_path)
            results["stl_url"] = upload_to_r2(stl_path, f"outputs/{job_id}.stl", "model/stl")

    timings["save_upload"] = round(time.time() - t_save, 2)
    print(f"[MESH100] job={job_id} timings={timings}", flush=True)
    return {
        "job_id": job_id,
        "timings": timings,
        "worker": worker,
        "elapsed_sec": round(time.time() - t0, 2),
        "texture_size": texture_size,
        "decimation_target": decimation_target,
        "view_count": len(images),
        **results,
    }


if __name__ == "__main__":
    # Register with the queue in <1s; the model loads in the background at the same time.
    print("[MESH100] Worker booting and registering with RunPod queue...", flush=True)
    threading.Thread(target=warm_up, daemon=True).start()
    runpod.serverless.start({"handler": handler})
