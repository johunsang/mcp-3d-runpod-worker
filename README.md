# RunPod Serverless TRELLIS.2 Worker (MIT License)

Pay-per-second serverless GPU worker for the **₩100 Image-to-3D + MCP** service.

## Why TRELLIS.2?
- **MIT License**: 100% commercial-safe worldwide (including South Korea, EU, UK).
- **All-in-one PBR**: Generates 3D mesh + full-color PBR textures (Base Color, Roughness, Metallic) in a single ~20–30s pass.
- **Unit Cost**: ~\$0.01–0.02 (~₩15–25) per 3D model on RunPod Serverless RTX 4090 / L40S.

## Required RunPod Environment Variables
- `R2_ENDPOINT_URL`: `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_BUCKET_NAME`
- `R2_PUBLIC_BASE_URL`: e.g. `https://cdn.yourdomain.com`
- `TRELLIS_MODEL_ID`: `microsoft/TRELLIS.2-4B` (default)

## Deploy
1. Build & push Docker image:
   ```bash
   docker build --platform linux/amd64 -t <your-dockerhub>/trellis2-runpod:v1 .
   docker push <your-dockerhub>/trellis2-runpod:v1
   ```
2. Create a RunPod Serverless Endpoint with **RTX 4090 (24GB)** or **L40S (48GB)**, attach a Network Volume at `/runpod-volume` (for instant HuggingFace cache warm starts), and set `Active Workers = 0` (scale-to-zero = ₩0 idle cost).
