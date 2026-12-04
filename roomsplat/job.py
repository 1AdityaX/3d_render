"""Settings for one room, and the bookkeeping every stage shares: folders, the report, timings, warnings, progress."""
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import torch

DEVICE = "cuda"


@dataclass
class Settings:
    # Frames
    max_frames: int = 200            # most frames to use. Fewer are used when the camera moved little or GPU memory is short
    extract_fps: int = 10            # frames per second pulled from a video before the best are picked
    train_long_side: int = 960       # long side of the training images, in pixels

    # Camera poses
    refine_poses: bool = True        # sharpen VGGT's camera poses with COLMAP bundle adjustment

    # Splat training
    train_steps: int = 15000
    max_gaussians: int = 1_000_000   # also the budget web viewers suggest for phones
    init_points: int = 200_000       # points taken from VGGT to start training from
    test_every: int = 8              # every 8th frame is held out to measure quality (0 = train on everything)
    optimize_poses: bool = True      # let training nudge the camera poses a little further
    exposure_comp: bool = True       # learn a colour correction per frame, for auto-exposure and white balance
    prune_opacity: float = 0.05      # web files only: drop Gaussians fainter than this

    # Noise clean-up
    crop_margin_m: float | None = 0.5    # web files only: drop Gaussians further than this outside the room (None = off)
    needle_weight: float = 0.1           # penalty on needle-shaped Gaussians, which show up as streaks (0 = off)
    needle_max_ratio: float = 5          # a needle: longest axis over 5x the middle axis
    depth_weight: float = 0.1            # pull the splat's depth towards VGGT's depth maps, against floaters (0 = off)
    antialiased: bool = True             # blur filter that stops fine or distant detail from shimmering

    # 3D model
    mesh_voxel_m: float | None = 0.02    # detail of the room mesh in metres (None = no mesh)

    export_colmap: bool = False          # also save the scene in COLMAP layout, for NVIDIA ArtiFixer (see modal_app.py)

    # The model that estimates camera poses and depth from the frames
    pose_model: str = "mapanything"                      # "mapanything" or "vggt"
    mapanything_weights: str = "facebook/map-anything-apache"    # Apache 2.0; "facebook/map-anything" is non-commercial
    mapanything_calibration: bool = True                 # tell MapAnything the phone's lens calibration, when a scan has it
    mapanything_multiview_confidence: bool = False       # score depth by agreement between views, not by the model's own guess
    vggt_weights: str = "facebook/VGGT-1B-Commercial"    # gated: needs an approved Hugging Face account and HF_TOKEN
    allow_noncommercial_fallback: bool = True            # if access fails, use facebook/VGGT-1B (research use only)

    # Scale when the input carries no real-world measurements (a plain video): the phone's assumed height above the floor
    assumed_camera_height_m: float = 1.4

    seed: int = 0


# Share of the whole job's time each stage takes, roughly; turns a stage's own progress into overall progress.
STAGES = {"frames": (0.00, 0.04), "poses": (0.04, 0.10), "refine": (0.10, 0.22), "train": (0.22, 0.90),
          "export": (0.90, 0.95), "mesh": (0.95, 1.00)}


class Job:
    def __init__(self, settings, work, out, on_progress=None):
        self.s = settings
        self.work, self.out = Path(work), Path(out)
        self.work.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.report, self.timings, self.warnings = {}, {}, []
        self._on_progress = on_progress

    def warn(self, message):
        self.warnings.append(message)
        print("WARNING:", message, flush=True)

    def progress(self, stage, fraction, message):
        """fraction: 0..1 within the stage. message: one plain line a user can read."""
        start, end = STAGES[stage]
        if self._on_progress:
            self._on_progress(stage, round(start + (end - start) * min(max(fraction, 0.0), 1.0), 3), message)

    def timer(self, name):
        return _Timer(self, name)


class _Timer:
    """with job.timer('name'): ...  stores wall-clock seconds in job.timings['name']."""

    def __init__(self, job, name):
        self.job, self.name = job, name

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.job.timings[self.name] = round(time.time() - self.t0, 1)
        print(f"[{self.name}] {self.job.timings[self.name]} s", flush=True)
        return False


def run(cmd, check=True, env=None, timeout=None):
    """Run a command given as a list. On failure, raise an error that includes the end of its output."""
    shown = " ".join(str(c) for c in cmd)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        if check:
            raise RuntimeError(f"Command took longer than {timeout} s: {shown}") from None
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout} s")
    if p.returncode != 0 and check:
        tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-3000:]
        raise RuntimeError(f"Command failed (exit {p.returncode}): {shown}\n{tail}")
    return p
