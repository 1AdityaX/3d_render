"""Stage 2: a multi-view model (MapAnything or VGGT) looks at all frames at once and returns, for each, where the
camera was and a depth map."""
import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .frames import MIN_FRAMES
from .job import DEVICE

MODEL_SIZE = 518     # both models work at this resolution (long side); sizes must be multiples of 14
NONCOMMERCIAL_WEIGHTS = "facebook/VGGT-1B"


@dataclass
class Estimate:
    paths: list            # the frames the model used (all of them unless GPU memory ran short)
    used: np.ndarray       # their positions in the list that was passed in
    batch: torch.Tensor    # [S,3,h,w] the frames as the model saw them, 0..1, on the CPU
    geom: dict             # how a frame maps into the model's (possibly padded) picture
    w2c: np.ndarray        # [S,3,4] world-to-camera, OpenCV axes
    intrinsic: np.ndarray  # [S,3,3] the model's own estimate per frame, at the model's resolution
    depth: np.ndarray      # [S,h,w] 0 where the model gives no depth
    depth_conf: np.ndarray # [S,h,w] higher is surer; the scale differs between the two models
    metric: bool           # depth and camera positions are in metres (MapAnything), not in an arbitrary unit (VGGT)


# ---------------------------------------------------------------- loading the model

def _load_weights_from_files(repo, token, cache_dir):
    """Fallback when from_pretrained does not work: download the checkpoint file and load it by hand."""
    from huggingface_hub import hf_hub_download, list_repo_files
    from vggt.models.vggt import VGGT
    files = list_repo_files(repo, token=token)
    wanted = [f for f in ("model.safetensors", "model.pt") if f in files] or \
             [f for f in files if f.endswith((".safetensors", ".pt", ".pth"))]
    if not wanted:
        raise FileNotFoundError(f"No checkpoint file found in {repo}: {files}")
    path = hf_hub_download(repo, wanted[0], token=token, cache_dir=cache_dir)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    model = VGGT()
    model.load_state_dict(state)
    return model


def load_vggt(job, cache_dir=None):
    """Returns (model, repo it came from). The commercially usable weights are gated, so they need HF_TOKEN in the
    environment; without access the original research-only weights are used, and the report names them."""
    from vggt.models.vggt import VGGT
    token = os.environ.get("HF_TOKEN") or None
    repos = [job.s.vggt_weights]
    if job.s.allow_noncommercial_fallback and job.s.vggt_weights != NONCOMMERCIAL_WEIGHTS:
        repos.append(NONCOMMERCIAL_WEIGHTS)
    errors = []
    for repo in repos:
        for loader in (lambda r: VGGT.from_pretrained(r, token=token, cache_dir=cache_dir),
                       lambda r: _load_weights_from_files(r, token, cache_dir)):
            try:
                model = loader(repo)
                if repo == NONCOMMERCIAL_WEIGHTS:      # a note for whoever runs the server, not for the person scanning
                    print("NOTE: using the original VGGT-1B weights, which are licensed for non-commercial use only. "
                          "Before any public or paid use, get access to facebook/VGGT-1B-Commercial and set HF_TOKEN.", flush=True)
                return model, repo
            except Exception as e:
                errors.append(f"{repo}: {type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError("Could not load VGGT weights.\n" + "\n".join(errors))


# ---------------------------------------------------------------- running the model

def model_inputs(paths, pad_portrait):
    """Resize frames to the models' working size: long side 518, short side the nearest multiple of 14.
    pad_portrait: VGGT wants portrait frames padded to a white square; MapAnything takes them as they are.
    Returns the batch [S,3,h,w] in 0..1 and the numbers needed to map results back to the original frame size."""
    W, H = Image.open(paths[0]).size
    if W >= H:
        new_w, new_h = MODEL_SIZE, max(14, round(H * MODEL_SIZE / W / 14) * 14)
        model_w, model_h = new_w, new_h
    else:
        new_h, new_w = MODEL_SIZE, max(14, round(W * MODEL_SIZE / H / 14) * 14)
        model_w, model_h = (MODEL_SIZE, MODEL_SIZE) if pad_portrait else (new_w, new_h)
    pad_left, pad_top = (model_w - new_w) // 2, (model_h - new_h) // 2
    batch = torch.ones(len(paths), 3, model_h, model_w)
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB").resize((new_w, new_h), Image.Resampling.BICUBIC)
        arr = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        batch[i, :, pad_top:pad_top + new_h, pad_left:pad_left + new_w] = arr
    geom = dict(W=W, H=H, new_w=new_w, new_h=new_h, pad_left=pad_left, pad_top=pad_top)
    return batch, geom


def run_vggt(model, batch):
    """One forward pass. Returns world-to-camera matrices [S,3,4], intrinsics [S,3,3] (at VGGT resolution),
    depth [S,h,w] and depth confidence [S,h,w], all as numpy arrays."""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    # bfloat16 needs a newer GPU than the T4, which uses float16
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    images = batch.to(DEVICE)
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        pred = model(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"].float(), images.shape[-2:])
    return (extrinsic[0].float().cpu().numpy(), intrinsic[0].float().cpu().numpy(),
            pred["depth"][0, ..., 0].float().cpu().numpy(), pred["depth_conf"][0].float().cpu().numpy())


def frames_that_fit(height, width, gpu_gb):
    """Roughly how many frames VGGT can take in one pass on this GPU. Read off VGGT's code: about 6 GB is fixed
    (mostly the weights) and each frame costs about 0.06 MB per 14x14-pixel patch. A fifth is held back, and
    run_vggt_within_memory() retries with fewer frames if memory runs out anyway."""
    patches = (height // 14) * (width // 14)
    return max(MIN_FRAMES, int(0.8 * (gpu_gb - 6.0) * 1024 / (0.0614 * patches)))


def run_mapanything(model, batch, K=None, multiview_confidence=False):
    """One forward pass of MapAnything. K [3,3]: the camera's calibration at the batch's size, if known; the model
    then only has to work out depth and pose. Returns the same four arrays as run_vggt(), in metres. Depth is 0 and
    confidence 0 where the model masks a pixel: sky-like regions it cannot place, and the rim of every object, where
    a depth map smears foreground into background."""
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT
    norm = IMAGE_NORMALIZATION_DICT[model.encoder.data_norm_type]
    images = (batch - norm.mean.view(1, 3, 1, 1)) / norm.std.view(1, 3, 1, 1)
    views = [{"img": image[None], "data_norm_type": [model.encoder.data_norm_type]} for image in images]
    if K is not None:
        for view in views:
            view["intrinsics"] = torch.from_numpy(K).float()[None]
    predictions = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16",
                              apply_mask=True, mask_edges=True, use_multiview_confidence=multiview_confidence)

    def stack(key):
        return torch.cat([p[key] for p in predictions]).float().cpu().numpy()

    mask = stack("mask")[..., 0] > 0
    w2c = np.linalg.inv(stack("camera_poses").astype(np.float64))[:, :3]         # the model returns camera-to-world
    return (w2c, stack("intrinsics"), np.where(mask, stack("depth_z")[..., 0], 0.0).astype(np.float32),
            np.where(mask, stack("conf"), 0.0).astype(np.float32))


def run_within_memory(forward, frames, limit, name):
    """Run forward(positions) on as many frames as fit in GPU memory, thinning them evenly along the footage when
    they do not. Returns the positions of the frames that were used, and forward()'s output for them."""
    keep = np.arange(frames)
    while True:
        if len(keep) > limit:
            keep = keep[np.linspace(0, len(keep) - 1, limit).round().astype(int)]
        try:
            return keep, forward(keep)
        except torch.cuda.OutOfMemoryError:
            limit = int(len(keep) * 0.8)
        torch.cuda.empty_cache()             # outside the except block, so the failed pass is really released
        if limit < MIN_FRAMES:
            raise RuntimeError(f"{name} ran out of GPU memory even with {len(keep)} frames.")
        print(f"{name} ran out of GPU memory with {len(keep)} frames; trying {limit}.", flush=True)


def check_output(job, result):
    """Stop early with a clear message if the model returned nonsense, and say so when it is unsure of what it saw.
    Returns the model's median confidence inside the picture. For VGGT, 1 is the lowest value it can give and its
    own COLMAP export only keeps points it scores 5 or more."""
    if not all(np.isfinite(a).all() for a in (result.w2c, result.intrinsic, result.depth)):
        raise RuntimeError("The pose model returned invalid numbers; its weights may not have loaded correctly.")
    g = result.geom
    t, l = g["pad_top"], g["pad_left"]
    inside = result.depth[:, t:t + g["new_h"], l:l + g["new_w"]] > 0
    if inside.mean() < 0.2:
        raise RuntimeError("The photos could not be turned into a room: too little of them shows anything solid. "
                           "Scan again with furniture, corners or the floor in view.")
    confidence = float(np.median(result.depth_conf[:, t:t + g["new_h"], l:l + g["new_w"]][inside]))
    if not result.metric and confidence < 2.0:
        job.warn(f"VGGT could barely make out the shape of this room (confidence {confidence:.1f}, where 1 is its "
                 "lowest). Expect a poor result. The usual causes: turning on the spot when you should walk round the "
                 "room, a blank wall or ceiling filling the picture, blur, or a small, heavily compressed video.")
    return confidence


def intrinsics_for_frames(intrinsic, geom):
    """One shared camera matrix at the original frame size, from VGGT's per-frame estimates. One recording is one
    lens, so the median focal length over all frames is steadier than each frame's own estimate."""
    sx, sy = geom["W"] / geom["new_w"], geom["H"] / geom["new_h"]
    fx = float(np.median(intrinsic[:, 0, 0])) * sx
    fy = float(np.median(intrinsic[:, 1, 1])) * sy
    cx = (float(np.median(intrinsic[:, 0, 2])) - geom["pad_left"]) * sx
    cy = (float(np.median(intrinsic[:, 1, 2])) - geom["pad_top"]) * sy
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


# ---------------------------------------------------------------- the stage

def estimate_poses(job, frames, cache_dir=None):
    """frames: Frames from stage 1. Returns Estimate."""
    s, paths = job.s, frames.paths
    if s.pose_model not in ("mapanything", "vggt"):
        raise ValueError(f"Unknown pose_model {s.pose_model!r}")
    batch, geom = model_inputs(paths, pad_portrait=s.pose_model == "vggt")
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

    with job.timer("pose_model_load"):
        if s.pose_model == "vggt":
            model, repo = load_vggt(job, cache_dir)
            model.point_head = None      # not needed here; skipping these heads saves memory and time
            model.track_head = None
            limit = frames_that_fit(batch.shape[-2], batch.shape[-1], gpu_gb)

            def forward(keep):
                return run_vggt(model, batch[keep])
        else:
            from mapanything.models import MapAnything
            repo = s.mapanything_weights
            model = MapAnything.from_pretrained(repo, cache_dir=cache_dir)
            K = None
            if frames.capture and s.mapanything_calibration:          # the phone's calibration, at the batch's size
                K = np.diag([geom["new_w"] / geom["W"], geom["new_h"] / geom["H"], 1.0]) @ frames.capture["K"]
            limit = len(paths)

            def forward(keep):
                return run_mapanything(model, batch[keep], K, s.mapanything_multiview_confidence)
        model = model.eval().to(DEVICE)
        job.report.update(pose_model=s.pose_model, pose_model_weights=repo)
        print("Loaded", repo, flush=True)

    torch.cuda.reset_peak_memory_stats()
    with job.timer("pose_model_inference"):
        print(f"Running {s.pose_model} on {min(len(batch), limit)} frames at {batch.shape[-1]}x{batch.shape[-2]}", flush=True)
        used, (w2c, intrinsic, depth, depth_conf) = run_within_memory(forward, len(batch), limit, s.pose_model)
    job.report["pose_model_peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    model = forward = None               # free the GPU for training
    torch.cuda.empty_cache()

    if len(used) < len(paths):
        print(f"GPU memory limits this scan to {len(used)} of the {len(paths)} chosen frames.", flush=True)
    result = Estimate([paths[i] for i in used], used, batch[used], geom, w2c, intrinsic, depth, depth_conf,
                      metric=s.pose_model == "mapanything")
    job.report["pose_model_confidence"] = round(check_output(job, result), 2)
    focal_spread = float(np.std(intrinsic[:, 0, 0]) / np.median(intrinsic[:, 0, 0]))
    job.report["focal_spread"] = round(focal_spread, 3)
    if focal_spread > 0.05:
        job.warn(f"The focal length estimate varies by {focal_spread:.0%} between frames. Avoid zooming while filming.")
    print(f"{len(result.paths)} cameras placed (confidence {job.report['pose_model_confidence']}).", flush=True)
    return result
