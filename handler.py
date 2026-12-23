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


def _timed(name, fn):
    def wrapper(*args, **kwargs):
        t = time.time()
        try:
            return fn(*args, **kwargs)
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
        for name in ("preprocess_image", "sample_sparse_structure", "sample_shape_slat",
                     "sample_shape_slat_cascade", "sample_tex_slat", "decode_latent"):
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


def make_glb(pipe, images: list, seed: int, decimation_target: int, texture_size: int, remesh: bool, timings: dict):
    """Image to GLB. If the GPU runs out of memory at any step, free everything and retry once
    with models kept off the GPU between steps."""
    for attempt in (1, 2):
        try:
            t = time.time()
            with torch.inference_mode():
                mesh_out = make_mesh(pipe, images, seed)
            timings["generate"] = round(time.time() - t, 2)
            # The mesh step allocates outside torch, so give torch's unused memory back first.
            torch.cuda.empty_cache()
            t = time.time()
            glb = mesh_to_glb(mesh_out, decimation_target, texture_size, remesh)
            timings["to_glb"] = round(time.time() - t, 2)
            return glb
        except Exception as e:
            if attempt == 2 or not is_out_of_memory(e):
                raise
        print("[MESH100] out of GPU memory, retrying in low-memory mode", flush=True)
        _WARM["oom_fallback"] = _WARM.get("oom_fallback", 0) + 1
        mesh_out = None
        pipe.low_vram = True
        for m in [*pipe.models.values(), pipe.image_cond_model, pipe.rembg_model]:
            if m is not None:
                m.cpu()
        gc.collect()
        torch.cuda.empty_cache()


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
    try:
        return generate(job, inp)
    finally:
        _JOBS_WAITING -= 1


def generate(job, inp):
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
        glb = make_glb(pipe, images, seed, decimation_target, texture_size, use_remesh, timings)
        timings.update(_TIMINGS)
        worker = {**worker_info(), "low_vram": getattr(pipe, "low_vram", None)}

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
