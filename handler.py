"""
High-Speed RunPod Serverless Worker for Microsoft TRELLIS.2 (MIT License)
Optimizations:
- Preloads TRELLIS.2 pipeline on container startup (pairs with RunPod FlashBoot + Network Volume)
- TF32 + cuDNN benchmark enabled for H100/L40S/4090
- Fast mode default (60k faces, 1024px PBR, ~10-18s on H100/L40S, ~3-5MB .glb)
- HD mode option (200k faces, 2048px PBR)
- Uploads directly to Cloudflare R2 (0 egress fee)
"""
import io
import os
import sys
import time
import tempfile
import boto3
import requests
import runpod
import torch
import trimesh
from PIL import Image

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

sys.path.insert(0, "/app/TRELLIS.2")

_PIPELINE = None
_S3_CLIENT = None


def get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        from trellis2.pipelines import Trellis2ImageTo3DPipeline

        model_id = os.environ.get("TRELLIS_MODEL_ID", "microsoft/TRELLIS.2-4B")
        _PIPELINE = Trellis2ImageTo3DPipeline.from_pretrained(model_id)
        _PIPELINE.cuda()
    return _PIPELINE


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


def load_image(image_url: str) -> Image.Image:
    if image_url.startswith("data:"):
        import base64
        _, b64 = image_url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")
    resp = requests.get(image_url, timeout=20)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGBA")


def handler(job):
    t0 = time.time()
    inp = job.get("input", {})
    image_url = inp.get("image_url")
    if not image_url:
        return {"error": "Missing required field: image_url"}

    job_id = inp.get("job_id") or job.get("id", f"job-{int(t0)}")
    formats = inp.get("formats", ["glb", "stl"])
    texture_size = int(inp.get("texture_size", 1024))
    default_faces = 40000 if texture_size <= 512 else (80000 if texture_size <= 1024 else 200000)
    decimation_target = int(inp.get("decimation_target", default_faces))
    use_remesh = texture_size >= 2048
    seed = int(inp.get("seed", 42))

    image = load_image(image_url)

    pipe = get_pipeline()
    with torch.inference_mode():
        mesh_out = pipe.run(image, seed=seed)[0]

    results = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        glb_path = os.path.join(tmpdir, f"{job_id}.glb")
        import o_voxel
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh_out.vertices,
            faces=mesh_out.faces,
            attr_volume=mesh_out.attrs,
            coords=mesh_out.coords,
            attr_layout=mesh_out.layout,
            voxel_size=mesh_out.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=use_remesh,
        )
        glb.export(glb_path)

        if "glb" in formats:
            results["glb_url"] = upload_to_r2(glb_path, f"outputs/{job_id}.glb", "model/gltf-binary")

        if "stl" in formats:
            stl_path = os.path.join(tmpdir, f"{job_id}.stl")
            tri = trimesh.load(glb_path, force="mesh")
            tri.export(stl_path)
            results["stl_url"] = upload_to_r2(stl_path, f"outputs/{job_id}.stl", "model/stl")

    return {
        "job_id": job_id,
        "elapsed_sec": round(time.time() - t0, 2),
        "texture_size": texture_size,
        "decimation_target": decimation_target,
        **results,
    }


# Pre-warm model at container startup for instant FlashBoot handling
if os.environ.get("PRELOAD_MODEL", "1") == "1":
    try:
        get_pipeline()
    except Exception as e:
        print(f"Preload skipped (will lazy-load on first request): {e}")

runpod.serverless.start({"handler": handler})
