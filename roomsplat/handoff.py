"""Hand the scene to tools that take a COLMAP reconstruction (NVIDIA ArtiFixer): the frames, their cameras and the
starting points in COLMAP's binary layout, plus a camera path through the room for such a tool to render."""
import json
import shutil
import struct

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from .job import DEVICE

PATH_STEP_M = 0.08        # the path moves at most this far between two of its frames ...
PATH_STEP_DEG = 4.0       # ... and turns at most this much
PATH_MAX_FRAMES = 600


def write_colmap(sparse_dir, K, width, height, w2c, names, points, colors):
    """Write cameras.bin, images.bin and points3D.bin in COLMAP's binary format (one shared PINHOLE camera)."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    with open(sparse_dir / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, 1, int(width), int(height)))          # camera id 1, model 1 = PINHOLE
        f.write(struct.pack("<4d", K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    quats = Rotation.from_matrix(w2c[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]    # COLMAP stores (w, x, y, z)
    with open(sparse_dir / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(names)))
        for i, name in enumerate(names):
            f.write(struct.pack("<i", i + 1))
            f.write(struct.pack("<4d", *quats[i]))
            f.write(struct.pack("<3d", *w2c[i, :3, 3]))
            f.write(struct.pack("<i", 1))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))                                      # no 2D keypoints
    record = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track_len", "<u8")])
    data = np.zeros(len(points), dtype=record)
    data["id"] = np.arange(1, len(points) + 1)
    data["xyz"], data["rgb"] = points, colors
    with open(sparse_dir / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        f.write(data.tobytes())


def tour_path(c2w, sway_m=0.3, bob_m=0.12, look_deg=20.0):
    """A smooth camera path for views nobody photographed: it follows the photos in the order they were taken, but
    sways sideways, bobs up and down and looks left and right of where the phone pointed. These are the views a
    visitor gets when moving about in the tour. c2w [S,4,4]: the photos' cameras (OpenCV axes).
    Returns [N,4,4] camera-to-world matrices (OpenCV axes)."""
    centers, rotations = c2w[:, :3, 3], Rotation.from_matrix(c2w[:, :3, :3])
    turn = np.degrees((rotations[:-1].inv() * rotations[1:]).magnitude())
    move = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    cost = np.maximum(move / PATH_STEP_M, turn / PATH_STEP_DEG).clip(min=0.25)     # frames each stretch needs
    cost *= min(1.0, PATH_MAX_FRAMES / cost.sum())
    along = np.concatenate([[0.0], np.cumsum(cost)])                               # each photo's place on the path
    t = np.linspace(0.0, along[-1], int(np.ceil(along[-1])) + 1)
    position = np.stack([np.interp(t, along, centers[:, a]) for a in range(3)], axis=1)
    rotation = Slerp(along, rotations)(t)

    phase = 2 * np.pi * t / 90.0                                                   # one sway every 90 frames
    R = rotation.as_matrix()                                                       # columns: right, down, forward
    position = position + sway_m * np.sin(phase)[:, None] * R[:, :, 0] + bob_m * np.sin(0.6 * phase)[:, None] * R[:, :, 1]
    look = np.radians(look_deg) * np.sin(0.8 * phase + 1.0)                        # about the camera's down axis
    rotation = rotation * Rotation.from_rotvec(look[:, None] * np.array([0.0, 1.0, 0.0]))
    path = np.tile(np.eye(4), (len(t), 1, 1))
    path[:, :3, :3], path[:, :3, 3] = rotation.as_matrix(), position
    return path


def export_colmap(job, scene, trained):
    """Writes colmap/ into the output folder: images/, sparse/0/*.bin and trajectory.json (transforms-style: shared
    intrinsics and one OpenGL camera-to-world matrix per frame, in the same world as the COLMAP model)."""
    folder = job.out / "colmap"
    (folder / "images").mkdir(parents=True)
    for p in scene.paths:
        shutil.copy(p, folder / "images" / p.name)
    c2w = trained.c2w
    if trained.pose_adjust is not None:                  # the cameras where training left them
        with torch.no_grad():
            c2w = trained.pose_adjust(c2w, torch.arange(len(c2w), device=DEVICE))
    c2w = c2w.double().cpu().numpy()
    write_colmap(folder / "sparse" / "0", scene.K, scene.width, scene.height, np.linalg.inv(c2w)[:, :3],
                 [p.name for p in scene.paths], scene.points, scene.colors)
    to_opengl = np.diag([1.0, -1.0, -1.0, 1.0])
    K = scene.K
    (folder / "trajectory.json").write_text(json.dumps({
        "camera_model": "OPENCV", "w": scene.width, "h": scene.height,
        "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
        "frames": [{"transform_matrix": (m @ to_opengl).tolist()} for m in tour_path(c2w)],
    }))
