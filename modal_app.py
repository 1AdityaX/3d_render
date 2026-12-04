"""Room scan -> walkable 3D tour, on Modal.

    modal run modal_app.py --input room.mp4      process one video or scan zip; results land in outputs/<name>/
    modal run modal_app.py --input room.mp4 --artifixer      the same, then NVIDIA ArtiFixer3D (research use only)
    modal deploy modal_app.py                    put the HTTP API online for the Android app

The pipeline itself is the `roomsplat` package; this file describes the machine it runs on, the storage and the API.
Needs a Modal secret named "room-splat" holding API_KEY (the app's key) and, for the commercially usable VGGT
weights, HF_TOKEN:   modal secret create room-splat API_KEY=<long random text> HF_TOKEN=<token>
"""
import hmac
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import modal

MAPANYTHING_COMMIT = "3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"   # facebookresearch/map-anything, 7 Aug 2026
VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"     # facebookresearch/vggt, 18 May 2026
GSPLAT_COMMIT = "512d366b67073d77ca099ede742683c165dfc23b"   # nerfstudio-project/gsplat main, 19 Sep 2026
GPU = os.environ.get("ROOM_SPLAT_GPU", "L4")                 # the GPU jobs run on; read when you run or deploy

# gsplat is compiled once, while the image is built. The switches leave out the parts this pipeline never uses
# (2D splatting, the 3DGUT camera models, a second renderer, image types other than colour and colour + depth), and
# the architecture list covers the GPUs Modal rents: T4 (7.5), A100 (8.0), A10G (8.6), L4 and L40S (8.9).
# CC and CXX: the Python that Modal adds was built with clang, and PyTorch would look for clang to compile with.
GSPLAT_BUILD = {"BUILD_3DGUT": "0", "BUILD_2DGS": "0", "BUILD_EXPERIMENTAL": "0", "NUM_CHANNELS": "3,4",
                "MAX_JOBS": "8", "TORCH_CUDA_ARCH_LIST": "7.5 8.0 8.6 8.9", "CC": "gcc", "CXX": "g++"}

image = (
    # CUDA 13: the pinned gsplat uses cuda::ceil_div, which CUDA 12.6's headers do not have.
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "build-essential", "ffmpeg", "libvulkan1")
    .pip_install("torch==2.14.1", "torchvision", "torchaudio", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install(
        "numpy", "opencv-python-headless", "Pillow", "matplotlib", "scikit-learn", "scikit-image", "tqdm", "einops",
        "safetensors", "huggingface_hub", "trimesh==5.2.2", "pycolmap==4.2.1", "fastapi[standard]",
        "nodejs-wheel>=22,<25",                              # node and npm, for splat-transform
        "setuptools", "wheel", "ninja", "jaxtyping", "rich", "nvtx",
    )
    # MapAnything without its own dependency list, which pins an older OpenCV; what it needs to run is named here.
    .pip_install("uniception==0.1.7", "hydra-core", "natsort", "orjson", "pillow-heif", "python-box", "requests")
    .run_commands(
        f"pip install --no-deps git+https://github.com/facebookresearch/map-anything.git@{MAPANYTHING_COMMIT}",
        "python -c \"import torch; assert torch.__version__.startswith('2.14.1'), torch.__version__; "
        "from mapanything.models import MapAnything\"",
    )
    # VGGT is used from its folder: its package file pins numpy<2 and would downgrade numpy if pip-installed.
    .run_commands(f"git clone -q https://github.com/facebookresearch/vggt /opt/vggt && git -C /opt/vggt checkout -q {VGGT_COMMIT}")
    .env({"PYTHONPATH": "/opt/vggt"})
    # --no-build-isolation: otherwise pip fetches a second PyTorch just for the build and compiles against that one.
    .run_commands(
        f"pip install --no-deps --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@{GSPLAT_COMMIT}",
        env=GSPLAT_BUILD, gpu="L4",
    )
    .run_commands(
        # --prefix: npm from the nodejs-wheel package would otherwise install into a folder that is not on PATH
        "npm install -g --prefix /usr/local --loglevel=error --no-fund --no-audit @playcanvas/splat-transform@3.12.0",
        # Modal mounts NVIDIA's Vulkan driver but not the file that tells Vulkan where it is; splat-transform
        # compresses on the GPU through Vulkan.
        "mkdir -p /etc/vulkan/icd.d && echo '{\"file_format_version\": \"1.0.1\", \"ICD\": "
        "{\"library_path\": \"libEGL_nvidia.so.0\", \"api_version\": \"1.4.303\"}}' > /etc/vulkan/icd.d/nvidia_icd.json",
    )
    .add_local_python_source("roomsplat")
)
api_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]")

# NVIDIA's own ArtiFixer environment (PyTorch, 3DGRUT, diffusers), with the ArtiFixer source added at a fixed commit.
ARTIFIXER_COMMIT = "58063e77ea9d19b5b2b0faf4ec41d8b8d7cdb5f0"    # nv-tlabs/ArtiFixer, 22 Oct 2026
artifixer_image = (
    modal.Image.from_registry(
        "ghcr.io/nv-tlabs/artifixer@sha256:9c5aa877cbc2ff1be3c06d58296768b88d7ee5ac3ee5b244afc729a1f79a5d23")
    .entrypoint([])
    .apt_install("git", "ffmpeg")
    .run_commands(
        "git clone -q --recurse-submodules https://github.com/nv-tlabs/ArtiFixer.git /workspace/artifixer"
        f" && git -C /workspace/artifixer checkout -q {ARTIFIXER_COMMIT}"
        " && git -C /workspace/artifixer submodule update -q --init --recursive")
)

app = modal.App("room-splat")
secret = modal.Secret.from_name("room-splat", required_keys=["API_KEY"])
# One volume holds everything that must outlive a container: scans/<id>/chunks/* (the upload),
# scans/<id>/out/* (the results) and models/ (the VGGT weights, about 5 GB, downloaded by the first job).
data = modal.Volume.from_name("room-splat-data", create_if_missing=True)
# scan id -> its record, as GET /scans/{id} returns it. Written by the API until the job starts, then by the job.
status = modal.Dict.from_name("room-splat-status", create_if_missing=True)

CHUNK_BYTES = 8 * 1024 * 1024
SCAN_ID = re.compile(r"^[A-Za-z0-9_-]{8,32}$")


def new_record(scan_id, name):
    return {"id": scan_id, "name": name, "status": "uploading", "stage": None, "progress": 0.0, "message": "Uploading",
            "error": None, "warnings": [], "files": {}, "metrics": {}, "created": time.time()}


# ---------------------------------------------------------------- the GPU job

@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=3600, volumes={"/data": data}, secrets=[secret])
def process_scan(scan_id: str, source: str | None = None, settings: dict | None = None):
    """Build the tour for one scan and store the results on the volume.
    source: a file under scans/<id>/ on the volume, or None for a scan uploaded in chunks through the API."""
    from roomsplat.job import Settings
    from roomsplat.pipeline import process

    record = status.get(scan_id) or new_record(scan_id, scan_id)

    def update(**changes):
        record.update(changes)
        status[scan_id] = record

    def on_progress(stage, fraction, message):
        update(status="running", stage=stage, progress=fraction, message=message)

    folder = Path("/data/scans") / scan_id
    started = time.time()
    try:
        update(status="running", stage="frames", progress=0.0, message="Starting", error=None)
        if source is None:                                   # put the uploaded chunks back together
            source_path = Path("/tmp/scan.zip")
            with open(source_path, "wb") as whole:
                for chunk in sorted((folder / "chunks").iterdir(), key=lambda p: int(p.name)):
                    with open(chunk, "rb") as part:
                        shutil.copyfileobj(part, whole)
        else:
            source_path = Path("/tmp") / Path(source).name
            shutil.copy(folder / source, source_path)
        report = process(source_path, "/tmp/out", "/tmp/work", Settings(**(settings or {})), on_progress,
                         model_cache="/data/models")
        shutil.rmtree(folder / "out", ignore_errors=True)
        shutil.copytree("/tmp/out", folder / "out")
        data.commit()
        room = report.get("room_size_m")
        metrics = {
            "frames_used": report.get("frames_used"), "gaussians": report.get("gaussians_exported"),
            "test_psnr": report.get("test_psnr"), "test_ssim": report.get("test_ssim"),
            "room_size": f"{room[0]} m x {room[1]} m" if room else None, "tour_mb": report.get("html_mb"),
            "minutes": round((time.time() - started) / 60, 1),
        }
        update(status="done", stage=None, progress=1.0, message="Your 3D tour is ready", files=report["files"],
               sizes={name: (folder / "out" / name).stat().st_size for name in report["files"].values()},
               metrics={k: v for k, v in metrics.items() if v is not None}, warnings=report["warnings"])
        return report
    except RuntimeError as e:                                # the pipeline's own messages are written for the user
        traceback.print_exc()
        update(status="failed", message="This scan could not be turned into a room", error=str(e).splitlines()[0][:500])
    except Exception as e:
        traceback.print_exc()
        update(status="failed", message="Something went wrong on the server",
               error=f"Something went wrong on the server ({type(e).__name__}). Try again.")
    data.commit()                                            # keeps the VGGT weights if they were downloaded
    return None


# ---------------------------------------------------------------- NVIDIA ArtiFixer (research and evaluation only)
#
# ArtiFixer is a video diffusion model that repaints renders of a Gaussian reconstruction along a camera path, using
# the real photos as references. ArtiFixer3D then trains a new reconstruction on the real photos plus the repainted
# views. Its weights are under the NVIDIA OneWay Noncommercial licence: fine for coursework and evaluation, not for
# a product. That is why it is a separate command and not part of the API.

@app.function(image=artifixer_image, gpu="L40S", cpu=8, memory=65536, timeout=4 * 3600, volumes={"/data": data},
              secrets=[secret])
def artifix_scan(scan_id: str):
    """Run NVIDIA's ArtiFixer3D pipeline on a scan processed with export_colmap, and save its reconstruction as
    scans/<id>/out/room_artifixer.ply. Each stage keeps its files on the volume, so a rerun picks up where a
    failed one stopped."""
    import numpy as np
    import torch

    scene = f"/data/scans/{scan_id}/out/colmap"
    work = Path(f"/data/scans/{scan_id}/artifixer")
    root = work / "prep" / scan_id                          # ArtiFixer names the scene after this folder
    env = dict(os.environ, HF_HOME="/data/models/artifixer-hf", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

    def stage(name, *command):
        print(f"===== {name}", flush=True)
        subprocess.run(command, cwd="/workspace/artifixer", env=env, check=True)
        data.commit()

    # 1. Their own base reconstruction (3DGRUT, 10,000 steps), renders along the tour path, scale and caption.
    stage("prepare", "python", "-m", "data_processing.prepare_colmap_artifixer_inputs",
          "--colmap_dir", scene, "--output_root", str(root), "--trajectory_path", f"{scene}/trajectory.json",
          "--captioning_model_id", "Qwen/Qwen3-VL-4B-Instruct", "--prompt_format", "wan_t5_embedding",
          "--dataset_fps", "30",
          "--metric_scale", "1.0")     # the scene is already in metres; their own estimate needs COLMAP feature tracks
    # 2. The smallest released model repaints the renders along the path.
    stage("download", "hf", "download", "nvidia/ArtiFixer", "artifixer-1.3b.pt", "--local-dir", "/data/models/artifixer")
    stage("repaint", "python", "-m", "model_eval.run_inference", "--evalset", "reconstructed_colmap",
          "--checkpoint", "/data/models/artifixer/artifixer-1.3b.pt", "--model_id", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
          "--save_dir", str(work / "repainted"), "--render_name", "tour", "--split_path", str(root / "split.json"),
          "--render_trajectory", "trajectory", "--inference_pipeline", "kv_cache", "--num_inference_steps", "4",
          "--frames_per_block", "7", "--local_attn_size", "21", "--sink_size", "7",
          "--camera_pose_alignment", "mean", "--seed", "42")
    frames = next((work / "repainted").glob("**/frames/batch_0000/pred"))
    # 3. A new reconstruction (30,000 steps) from the real photos plus the repainted views.
    stage("distil", "python", "-m", "data_processing.run_artifixer3d", "--scene_root", str(root),
          "--artifixer_frames_dir", str(frames), "--phases", "distill")

    # 4. Save it in the standard 3DGS PLY layout. (3DGRUT's own PLY export needs a GPL package the image leaves out.)
    checkpoint = torch.load(max((root / "artifixer3d").glob("**/ckpt_*.pt")), map_location="cpu", weights_only=False)
    n = len(checkpoint["positions"])
    rest = checkpoint["features_specular"].reshape(n, -1, 3).permute(0, 2, 1).reshape(n, -1)    # all R, then G, then B
    table = torch.cat([checkpoint["positions"], checkpoint["features_albedo"], rest, checkpoint["density"],
                       checkpoint["scale"], checkpoint["rotation"]], dim=1).detach().float().numpy().astype("<f4")
    names = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(rest.shape[1])] +
             ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    table = table[np.isfinite(table).all(axis=1)]
    with open(f"/data/scans/{scan_id}/out/room_artifixer.ply", "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(table)}\n" +
                 "".join(f"property float {name}\n" for name in names) + "end_header\n").encode("ascii"))
        f.write(table.tobytes())
    shutil.copytree(frames, f"/data/scans/{scan_id}/out/artifixer_frames", dirs_exist_ok=True)
    data.commit()
    return len(table)


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=3600, volumes={"/data": data})
def finish_artifixer(scan_id: str):
    """Web files and a side-by-side picture for the ArtiFixer3D reconstruction that artifix_scan saved."""
    from roomsplat import artifixer

    numbers = artifixer.finish(Path(f"/data/scans/{scan_id}/out"), Path("/tmp/artifixer"))
    data.commit()
    return numbers


# ---------------------------------------------------------------- the HTTP API (what the Android app talks to)

@app.function(image=api_image, secrets=[secret], scaledown_window=300)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def api():
    from fastapi import Depends, FastAPI, Header, HTTPException, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field

    def check_key(authorization: str = Header("")):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {os.environ['API_KEY']}".encode()):
            raise HTTPException(401, "Wrong API key")

    def record_for(scan_id: str):
        record = status.get(scan_id) if SCAN_ID.match(scan_id) else None
        if record is None:
            raise HTTPException(404, "No such scan")
        return record

    def chunk_sizes(scan_id):
        try:
            return {int(Path(e.path).name): e.size for e in data.listdir(f"scans/{scan_id}/chunks")}
        except FileNotFoundError:
            return {}

    class NewScan(BaseModel):
        name: str = Field(min_length=1, max_length=80)
        frames: int = Field(ge=0)
        bytes: int = Field(gt=0, le=4 * 1024**3)

    class Start(BaseModel):
        chunks: int = Field(gt=0)

    web = FastAPI(title="Room Scan", dependencies=[Depends(check_key)])

    @web.post("/scans")
    def create(body: NewScan):
        scan_id = secrets.token_urlsafe(9)
        status[scan_id] = dict(new_record(scan_id, body.name), frames=body.frames, bytes=body.bytes)
        return {"id": scan_id, "chunk_bytes": CHUNK_BYTES}

    @web.put("/scans/{scan_id}/chunks/{index}")
    async def put_chunk(scan_id: str, index: int, request: Request):
        record = record_for(scan_id)
        if record["status"] != "uploading":
            raise HTTPException(409, "This scan has already been started")
        if not 0 <= index <= record["bytes"] // CHUNK_BYTES:
            raise HTTPException(400, "Chunk index out of range")
        body = await request.body()
        if not 0 < len(body) <= CHUNK_BYTES:
            raise HTTPException(400, f"A chunk must be 1 to {CHUNK_BYTES} bytes")
        async with data.batch_upload(force=True) as batch:        # force: sending a chunk again replaces it
            batch.put_file(io.BytesIO(body), f"/scans/{scan_id}/chunks/{index}")
        return {"index": index}

    @web.post("/scans/{scan_id}/start")
    def start(scan_id: str, body: Start):
        record = record_for(scan_id)
        if record["status"] != "uploading":
            return {"status": record["status"]}
        sizes = chunk_sizes(scan_id)
        if sorted(sizes) != list(range(body.chunks)) or sum(sizes.values()) != record["bytes"]:
            raise HTTPException(409, "The upload is incomplete: some chunks are missing or the wrong size")
        call = process_scan.spawn(scan_id)
        status[scan_id] = dict(record, status="queued", message="Waiting for a free GPU", call_id=call.object_id)
        return {"status": "queued"}

    @web.get("/scans/{scan_id}")
    def get(scan_id: str):
        record = record_for(scan_id)
        if record["status"] in ("queued", "running"):
            try:                                                  # has the job's container died without saying so?
                modal.FunctionCall.from_id(record["call_id"]).get(timeout=0)
            except TimeoutError:
                pass                                              # still working
            except Exception:
                record = dict(record, status="failed", message="The server stopped while building this room",
                              error="The server stopped while building this room. Try again.")
                status[scan_id] = record
            else:
                record = record_for(scan_id)                      # it finished between our two looks
        chunks = sorted(chunk_sizes(scan_id)) if record["status"] == "uploading" else []
        return {**{k: record[k] for k in ("id", "name", "status", "stage", "progress", "message", "error", "warnings",
                                          "files", "metrics")}, "chunks": chunks}

    @web.get("/scans/{scan_id}/files/{name}")
    def download(scan_id: str, name: str):
        record = record_for(scan_id)
        if name not in record.get("sizes", {}):
            raise HTTPException(404, "No such file")
        return StreamingResponse(data.read_file(f"scans/{scan_id}/out/{name}"),
                                 media_type="text/html" if name.endswith(".html") else "application/octet-stream",
                                 headers={"Content-Length": str(record["sizes"][name])})

    @web.delete("/scans/{scan_id}")
    def delete(scan_id: str):
        record = record_for(scan_id)
        if record.get("call_id") and record["status"] in ("queued", "running"):
            modal.FunctionCall.from_id(record["call_id"]).cancel()
        try:
            data.remove_file(f"scans/{scan_id}", recursive=True)
        except FileNotFoundError:
            pass
        status.pop(scan_id)
        return {}

    return web


# ---------------------------------------------------------------- from the command line

@app.local_entrypoint()
def main(input: str, name: str = "", settings: str = "{}", artifixer: bool = False):
    """Process one video or scan zip and download the results to outputs/<name>/.
    settings: JSON overriding roomsplat.job.Settings, such as '{"train_steps": 7000}'.
    artifixer: also run NVIDIA ArtiFixer3D (research and evaluation use only; takes about an hour more)."""
    source = Path(input)
    scan_id = re.sub(r"[^A-Za-z0-9_-]", "_", name or source.stem).ljust(8, "_")[:32]
    with data.batch_upload(force=True) as batch:
        batch.put_file(source, f"/scans/{scan_id}/{source.name}")
    report = process_scan.remote(scan_id, source.name, dict(json.loads(settings), export_colmap=artifixer))
    if report is None:
        raise SystemExit(f"Failed: {status[scan_id]['error']}")
    if artifixer:
        artifix_scan.remote(scan_id)
        print("ArtiFixer3D:", finish_artifixer.remote(scan_id))
    out = Path("outputs") / scan_id
    out.mkdir(parents=True, exist_ok=True)
    for entry in data.listdir(f"scans/{scan_id}/out"):
        if entry.type == modal.volume.FileEntryType.FILE:                # not the colmap/ hand-off folder
            with open(out / Path(entry.path).name, "wb") as f:
                for block in data.read_file(entry.path):
                    f.write(block)
    print(f"Results in {out}/. Open {out}/tour.html in a browser.")
    for line in report["warnings"]:
        print("WARNING:", line)
