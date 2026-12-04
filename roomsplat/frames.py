"""Stage 1: turn the input (a video, a folder of photos, or a scan zip from the Android app) into training frames."""
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageOps

from .job import run

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".3gp"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_FRAMES = 20           # below this, reconstruction is not attempted
MIN_SECONDS = 15


@dataclass
class Frames:
    paths: list                 # the chosen frames, in filming order, all the same size
    width: int
    height: int
    capture: dict | None        # what the phone measured for these frames (see read_capture), or None


# ---------------------------------------------------------------- reading the input

def unpack_scan(zip_path, out):
    """The Android app exports a zip of photos (images/) plus transforms.json. Unpack it and return the folder
    holding the photos."""
    shutil.rmtree(out, ignore_errors=True)
    shutil.unpack_archive(zip_path, out, format="zip")       # by name, so .ZIP works too
    folders = []
    for folder, subfolders, files in os.walk(out):
        subfolders[:] = [d for d in subfolders if d != "__MACOSX"]        # macOS adds __MACOSX/._name.jpg copies
        folders += [Path(folder) for f in files if Path(f).suffix.lower() in IMAGE_EXT and not f.startswith(".")]
    if not folders:
        raise RuntimeError("The scan holds no photos. Export it again from the app.")
    return max(set(folders), key=folders.count)


def read_capture(photo_dir):
    """The app's transforms.json, found next to the photo folder: the camera calibration, and for every photo the
    phone's pose (camera to world, OpenGL camera axes, metres, world +Y up).
    Returns {"K": [3,3] for photos of "size" (w, h), "c2w": {file name: [4,4]}, "positions": bool}, or None if there
    is no usable file. "positions" is False for scans through a lens ARCore cannot use (the ultra-wide): the motion
    sensors then give only each photo's rotation, and the positions are zero. ARCore's positions can jump by metres
    when its tracking slips, so nothing downstream trusts a single pose."""
    for path in (photo_dir / "transforms.json", photo_dir.parent / "transforms.json"):
        if path.exists():
            try:
                t = json.loads(path.read_text())
                K = np.array([[t["fl_x"], 0, t["cx"]], [0, t["fl_y"], t["cy"]], [0, 0, 1]], dtype=np.float64)
                c2w = {Path(f["file_path"]).name: np.array(f["transform_matrix"], dtype=np.float64) for f in t["frames"]}
                if all(m.shape == (4, 4) and np.isfinite(m).all() for m in c2w.values()) and np.isfinite(K).all():
                    return {"K": K, "size": (int(t["w"]), int(t["h"])), "c2w": c2w,
                            "positions": bool(t.get("positions", True))}
            except (ValueError, KeyError, TypeError):
                pass
    return None


def video_seconds(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return frames / fps if fps > 0 else 0.0


def extract_video_frames(video, out_dir, fps, long_side):
    """Write frames as JPEGs, resized so the long side is at most long_side. ffmpeg applies phone rotation for us."""
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    L = int(long_side)
    scale = f"scale=w='if(gte(iw,ih),min(iw,{L}),-2)':h='if(gte(iw,ih),-2,min(ih,{L}))'"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
         "-vf", f"fps={fps},{scale}", "-q:v", "2", str(out_dir / "%05d.jpg")])
    return sorted(out_dir.glob("*.jpg"))


def copy_photo_folder(folder, out_dir, long_side):
    """A folder of overlapping photos taken in order. They are read in name order, with numbers in the names read
    as numbers, so photo_2 comes before photo_10. Returns the resized copies and each one's original file name."""
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    photos = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT and not p.name.startswith(".")),
                    key=lambda p: [int(t) if t.isdecimal() else t.lower() for t in re.split(r"(\d+)", p.name)])
    for i, p in enumerate(photos):
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        s = min(1.0, long_side / max(img.size))
        if s < 1.0:
            img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
        img.save(out_dir / f"{i + 1:05d}.jpg", quality=95)
    return sorted(out_dir.glob("*.jpg")), [p.name for p in photos]


# ---------------------------------------------------------------- choosing frames

def image_motion(a, b):
    """How far the picture moved between two grey frames, as a fraction of the frame diagonal: the median optical
    flow of tracked corners. NaN when too few corners can be tracked (a blank wall or ceiling)."""
    corners = cv2.goodFeaturesToTrack(a, maxCorners=300, qualityLevel=0.01, minDistance=8)
    if corners is None or len(corners) < 20:
        return float("nan")
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None, winSize=(21, 21), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < 20:
        return float("nan")
    return float(np.median(np.linalg.norm((moved - corners)[ok], axis=-1)) / np.hypot(*a.shape))


def score_frames(paths, is_video):
    """Read every frame once, in grey at a fixed small size. Returns each frame's sharpness (variance of the
    Laplacian) and exposure numbers, and how far the picture moved since the frame before it (NaN for the first
    frame, and for photos, which the phone has already spaced out)."""
    stats, motion, previous = [], [], None
    for p in paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        s = 480.0 / max(h, w)
        g = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        stats.append({
            "sharpness": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "brightness": float(g.mean()),
            "blown_share": float((g > 245).mean()),
        })
        motion.append(image_motion(previous, g) if is_video and previous is not None else float("nan"))
        previous = g
    return stats, np.array(motion)


def pick_frames(sharpness, motion, max_frames, min_step=0.04):
    """Spread the frames evenly along the camera's movement, not along time, and take the sharpest frame in each
    stretch. A pause then costs no frames and a fast move leaves no gap. sharpness and motion hold one value per
    frame; motion[i] is the movement from frame i-1 to frame i. A step that could not be measured gets the speed
    of the measured steps around it; if none could be measured, the frames are spread evenly in time.
    min_step: frames closer together than this (4% of the picture's diagonal) show nothing new, so a video in
    which the camera moved little gives fewer than max_frames."""
    steps = np.arange(len(motion))
    known = np.isfinite(motion) & (steps > 0)
    motion = np.interp(steps, steps[known], motion[known]) if known.any() else np.ones(len(motion))
    travelled = np.cumsum(motion) - motion[0]
    n = int(np.clip(travelled[-1] / min_step, 1, max_frames))
    slot = np.minimum((travelled / max(travelled[-1], 1e-9) * n).astype(int), n - 1)
    picked = []
    for s in range(n):
        ids = np.flatnonzero(slot == s)                  # the frames in this stretch; a fast move can leave one empty
        if len(ids):
            picked.append(int(ids[np.argmax(sharpness[ids])]))
    return picked


def check_frames(job, stats, picked, seconds):
    """Cheap input checks. Warns in plain language about problems and returns two numbers for the report; raises
    only when there is too little to work with."""
    sharp = np.array([s["sharpness"] for s in stats])
    chosen = [stats[i] for i in picked]
    if len(picked) < MIN_FRAMES:
        raise RuntimeError(f"Only {len(picked)} usable photos; a room needs at least {MIN_FRAMES}. Scan again: one slow "
                           "loop all the way round the room, stepping sideways along the walls, 60 to 120 seconds.")
    if 0 < seconds < MIN_SECONDS:
        job.warn(f"The clip is only {seconds:.0f} s long. 60 to 120 s gives much better coverage of the room.")
    soft_share = float((sharp < 0.3 * np.percentile(sharp, 90)).mean())
    if soft_share > 0.4:
        job.warn(f"{soft_share:.0%} of the footage is blurry or shows blank surfaces. Walk more slowly, turn on the "
                 "lights, and keep furniture or the floor in view.")
    if np.mean([c["brightness"] < 50 for c in chosen]) > 0.3:
        job.warn("Many frames are dark. Turn on the lights or open the curtains.")
    if np.mean([c["blown_share"] > 0.2 for c in chosen]) > 0.3:
        job.warn("Many frames have large washed-out areas, usually a bright window. Close the curtains or film when "
                 "it is less bright.")
    return {"blurry_or_blank_share": round(soft_share, 3),
            "median_sharpness": round(float(np.median([c["sharpness"] for c in chosen])), 1)}


def contact_sheet(paths, out_path):
    """Up to 24 of the chosen frames on one picture, to see at a glance what the models were given."""
    show = paths[:: max(1, len(paths) // 24)][:24]
    cols = 6
    rows = math.ceil(len(show) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 1.5))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, p in zip(np.atleast_1d(axes).ravel(), show):
        ax.imshow(Image.open(p))
        ax.set_title(p.stem[-4:], fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- the stage

def prepare_frames(job, source):
    """source: a video file, a photo folder, or a scan zip. Returns Frames."""
    s = job.s
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Input does not exist: {source}")
    if source.suffix.lower() == ".zip":
        source = unpack_scan(source, job.work / "scan")
    raw_dir = job.work / "raw_frames"
    capture, names, seconds = None, None, 0.0
    if source.is_dir():
        raw, names = copy_photo_folder(source, raw_dir, s.train_long_side)
        capture = read_capture(source)
    elif source.suffix.lower() in VIDEO_EXT:
        seconds = video_seconds(source)
        raw = extract_video_frames(source, raw_dir, s.extract_fps, s.train_long_side)
    else:
        raise RuntimeError(f"{source.name} is not a video, a photo folder or a scan zip.")
    if not raw:
        raise RuntimeError("No frames could be read from the input. A video must be a file ffmpeg can open; photos "
                           "must be .jpg, .png, .webp or .bmp files.")

    stats, motion = score_frames(raw, is_video=names is None)
    picked = pick_frames(np.array([st["sharpness"] for st in stats]), motion, s.max_frames)
    frame_report = check_frames(job, stats, picked, seconds)

    image_dir = job.work / "images"
    shutil.rmtree(image_dir, ignore_errors=True)
    image_dir.mkdir(parents=True)
    paths = []
    for k, i in enumerate(picked):
        paths.append(image_dir / f"frame_{k:04d}.jpg")
        shutil.copy(raw[i], paths[-1])

    sizes = {Image.open(p).size for p in paths}
    if len(sizes) > 1:
        raise RuntimeError(f"Frames have different sizes {sizes}. Use one video, or photos from one camera in one orientation.")
    width, height = sizes.pop()
    if height > width:
        job.warn("The footage is in portrait. Landscape covers more of the room per frame.")

    if capture is not None:
        # Keep the phone's measurements for the chosen frames only, with the calibration scaled to the resized frames.
        chosen = [names[i] for i in picked]
        if all(n in capture["c2w"] for n in chosen):
            scale = np.diag([width / capture["size"][0], height / capture["size"][1], 1.0])
            capture = {"K": scale @ capture["K"], "c2w": np.stack([capture["c2w"][n] for n in chosen]),
                       "positions": capture["positions"]}
        else:
            job.warn("The scan's camera data does not match its photos, so it is not used.")
            capture = None

    job.report.update(input=source.name, input_kind="photos" if names is not None else "video",
                      video_seconds=round(seconds, 1), frames_extracted=len(raw), frames_used=len(paths),
                      frame_size=[width, height], phone_camera_data=capture is not None, **frame_report)
    print(f"{len(raw)} frames read, {len(paths)} kept, size {width}x{height}", flush=True)
    contact_sheet(paths, job.out / "frames.jpg")
    return Frames(paths, width, height, capture)
