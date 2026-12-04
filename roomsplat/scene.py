"""Stage 3: sharpen VGGT's poses with bundle adjustment, then turn everything into one upright, metric scene."""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from vggt.utils.geometry import unproject_depth_map_to_point_map

from .job import run
from .poses import intrinsics_for_frames

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FLOOR_PERCENTILE = 97     # the floor is taken as the height below which 97% of the points lie (+Y points down)


@dataclass
class Scene:
    """The room as training sees it: metres, gravity along +Y (the COLMAP / 3DGS convention), walls along X and Z."""
    paths: list
    refined: np.ndarray      # [S] bool: bundle adjustment confirmed this camera; False = it still has VGGT's pose
    width: int
    height: int
    K: np.ndarray            # [3,3] shared pinhole camera for width x height frames
    w2c: np.ndarray          # [S,3,4] world-to-camera, OpenCV axes
    centers: np.ndarray      # [S,3] camera positions
    points: np.ndarray       # [N,3] starting point cloud
    colors: np.ndarray       # [N,3] uint8
    depth: np.ndarray        # [S,h,w] VGGT's depth maps in metres, at VGGT's resolution
    depth_conf: np.ndarray   # [S,h,w]
    geom: dict               # how a frame maps into VGGT's (padded) picture
    viewer_start: dict       # where the web viewer opens


# ---------------------------------------------------------------- pose refinement

def refine_poses_in_own_process(image_dir, names, K, w2c, width, height, work_dir):
    """Run refine_poses.py in a separate Python process and read its result back.
    Returns what refine_poses() returns."""
    work_dir.mkdir(parents=True, exist_ok=True)
    np.savez(work_dir / "job.npz", image_dir=str(image_dir), names=np.array(names), K=K, w2c=w2c, width=width, height=height)
    run([sys.executable, str(Path(__file__).with_name("refine_poses.py")), str(work_dir)], timeout=1800)
    result = np.load(work_dir / "result.npz")
    stats = dict(json.loads(str(result["stats"])), refined=result["refined"])
    return result["w2c"], result["K"], stats, (result["sparse_frame"], result["sparse_xy"], result["sparse_depth"])


def depth_scale_per_frame(depth, sparse, geom, min_points=20):
    """VGGT's depth maps are each a little too large or too small, by a different amount per frame (up to 12% on
    a test room). For every frame, compare bundle adjustment's depth at the SIFT points with VGGT's depth at the
    same pixels, and return the factor that makes VGGT's agree (the median ratio). Frames with too few points
    get the median factor of the others."""
    frame, xy, ba_depth = sparse
    # pixel in the full frame -> pixel in VGGT's (padded) depth map
    col = np.clip((xy[:, 0] * geom["new_w"] / geom["W"] + geom["pad_left"]).astype(int), 0, depth.shape[2] - 1)
    row = np.clip((xy[:, 1] * geom["new_h"] / geom["H"] + geom["pad_top"]).astype(int), 0, depth.shape[1] - 1)
    vggt_depth = depth[frame, row, col]
    ok = (ba_depth > 0) & (vggt_depth > 0)
    scale = np.full(len(depth), np.nan)
    for n in range(len(depth)):
        here = ok & (frame == n)
        if here.sum() >= min_points:
            scale[n] = np.median(ba_depth[here] / vggt_depth[here])
    return np.where(np.isfinite(scale), scale, np.nanmedian(scale) if np.isfinite(scale).any() else 1.0).astype(np.float32)


# ---------------------------------------------------------------- what the phone measured (scans from the app)

def gravity_from_phone(w2c, phone_c2w, max_spread_deg=10.0):
    """Which way is down in VGGT's world, from the phone's own sense of gravity.
    ARCore's world has +Y up, so each of its poses says where "down" is in that photo's camera axes; VGGT's pose for
    the same photo carries that direction into VGGT's world. Only the phone's tilt is used, which comes from its
    motion sensors and stays right even when ARCore's position tracking slips.
    Returns (unit vector, spread in degrees), or (None, spread) when the photos disagree by more than max_spread_deg."""
    down_cam = -phone_c2w[:, 1, :3] * np.array([1.0, -1.0, -1.0])       # OpenGL camera axes -> OpenCV (y down, z forward)
    down = np.einsum("nji,nj->ni", w2c[:, :, :3], down_cam)             # camera -> world is the transpose of w2c's rotation
    mean = down.mean(0) / np.linalg.norm(down.mean(0))
    angle = np.degrees(np.arccos(np.clip(down @ mean, -1, 1)))
    close = angle <= max(2 * np.median(angle), 3.0)                     # leave out the photos that disagree most
    mean = down[close].mean(0) / np.linalg.norm(down[close].mean(0))
    spread = float(np.median(np.degrees(np.arccos(np.clip(down @ mean, -1, 1)))))
    return (mean if spread <= max_spread_deg else None), spread


def metres_from_phone(w2c, phone_c2w, max_gap=5, max_relative_spread=0.5):
    """How many metres one unit of VGGT's world is, from the distances the phone says it moved.
    Compares, for photos up to max_gap apart, the distance between them in ARCore's world with the distance in
    VGGT's. ARCore's position can jump by metres when its tracking slips, so pairs with a jump in between are left
    out and the median ratio is taken.
    Returns (metres per unit, relative spread), or (None, spread) when too few pairs agree."""
    ours = -np.einsum("nji,nj->ni", w2c[:, :, :3], w2c[:, :, 3])
    theirs = phone_c2w[:, :3, 3]
    step = np.linalg.norm(np.diff(theirs, axis=0), axis=1)
    smooth = step < 1.0                                                 # nobody steps a metre between two photos
    ratios = []
    for gap in range(1, max_gap + 1):
        no_jump = np.array([smooth[i:i + gap].all() for i in range(len(theirs) - gap)], dtype=bool)
        d_theirs = np.linalg.norm(theirs[gap:] - theirs[:-gap], axis=1)
        d_ours = np.linalg.norm(ours[gap:] - ours[:-gap], axis=1)
        ok = no_jump & (d_theirs > 0.1) & (d_ours > 1e-9)               # under 10 cm, tracking noise dominates
        ratios.append(d_theirs[ok] / d_ours[ok])
    ratios = np.concatenate(ratios)
    if len(ratios) < 20:
        return None, float("inf")
    low, median, high = np.percentile(ratios, [25, 50, 75])
    spread = float((high - low) / median)
    return (float(median) if spread <= max_relative_spread else None), spread


# ---------------------------------------------------------------- scene geometry (plain numpy)

def intrinsics_at_vggt_size(K, geom, frames):
    """The shared camera matrix at the size of VGGT's (padded) depth maps, repeated once per frame, which is the
    form VGGT's unprojection function takes."""
    sx, sy = geom["new_w"] / geom["W"], geom["new_h"] / geom["H"]
    small = np.array([[K[0, 0] * sx, 0, K[0, 2] * sx + geom["pad_left"]],
                      [0, K[1, 1] * sy, K[1, 2] * sy + geom["pad_top"]], [0, 0, 1]])
    return np.tile(small, (frames, 1, 1))


def build_point_cloud(batch, geom, extrinsic, K, depth, conf, max_points, seed=0):
    """Lift each confident depth pixel to a 3D point with its colour. K is the shared camera at frame size."""
    world = unproject_depth_map_to_point_map(depth[..., None], extrinsic,
                                             intrinsics_at_vggt_size(K, geom, len(depth)))  # [S,h,w,3]
    rgb = (batch.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)                     # [S,h,w,3]
    t, l = geom["pad_top"], geom["pad_left"]
    inside = np.zeros(depth.shape, dtype=bool)                                           # ignore white padding
    inside[:, t:t + geom["new_h"], l:l + geom["new_w"]] = True
    valid = inside & np.isfinite(depth) & (depth > 0) & np.isfinite(world).all(-1)
    threshold = np.percentile(conf[valid], 50)                                           # keep the more confident half
    keep = valid & (conf >= threshold)
    pts, cols = world[keep], rgb[keep]
    if len(pts) > max_points:
        idx = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]
    return pts.astype(np.float64), cols


def rotation_between(a, b):
    """Rotation matrix that turns unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:                         # opposite directions: half-turn about any perpendicular axis
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 0, 1.0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def yaw_to_square_up(xz, seed=0):
    """Rotation about the vertical (Y) axis that makes the room's footprint as small a rectangle as possible,
    which lines the walls up with the X and Z axes. Tries every whole degree from 0 to 89."""
    if len(xz) > 20000:
        xz = xz[np.random.default_rng(seed).choice(len(xz), 20000, replace=False)]
    best_area, best_angle = np.inf, 0.0
    for degrees in range(90):
        a = np.deg2rad(degrees)
        x = np.cos(a) * xz[:, 0] - np.sin(a) * xz[:, 1]
        z = np.sin(a) * xz[:, 0] + np.cos(a) * xz[:, 1]
        area = np.ptp(np.percentile(x, [2, 98])) * np.ptp(np.percentile(z, [2, 98]))
        if area < best_area:
            best_area, best_angle = area, a
    c, s = np.cos(best_angle), np.sin(best_angle)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def align_scene(w2c, points, camera_height_m, down=None, scale=None):
    """Turn, centre and scale the scene: gravity along +Y, origin at the middle of the camera path, units of metres.
    down: the direction of gravity in the current world, if the phone measured it; otherwise the average of the
    frames' "image down" directions is used, which assumes the phone was held level on average.
    scale: (metres per unit of the current world, where that number comes from), if known; otherwise the cameras
    are assumed to be camera_height_m above the floor.
    New world X' = s * A @ (X - c0). Cameras are updated so every frame still sees exactly the same picture."""
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    centers = -np.einsum("sji,sj->si", R, t)                 # camera positions in the world
    if down is None:
        down = R[:, 1, :].mean(0)
    A = rotation_between(down, np.array([0.0, 1.0, 0.0]))
    c0 = centers.mean(0)
    A = yaw_to_square_up(((points - c0) @ A.T)[:, [0, 2]]) @ A   # then spin about the vertical so walls follow X and Z
    pts = (points - c0) @ A.T
    cen = (centers - c0) @ A.T

    floor_y = np.percentile(pts[:, 1], FLOOR_PERCENTILE)     # lowest dense layer of points = the floor
    height = floor_y - np.median(cen[:, 1])
    radius = np.linalg.norm(cen - cen.mean(0), axis=1).max()
    if scale is not None:
        s, how = scale
    elif height > 0.05 * max(radius, 1e-9):
        s, how = camera_height_m / height, "an assumed camera height above the floor"
    else:
        s, how = 1.5 / max(radius, 1e-9), "the size of the camera path (floor not found)"
    pts, cen = pts * s, cen * s

    R_new = R @ A.T
    t_new = -np.einsum("sij,sj->si", R_new, cen)
    w2c_new = np.concatenate([R_new, t_new[:, :, None]], axis=2)
    return w2c_new, pts, cen, float(s), how


def check_camera_path(job, centers, points, poses_verified=False):
    """Sanity checks on the recovered camera path. These are rules of thumb, not calibrated thresholds.
    poses_verified: bundle adjustment has confirmed the poses, so uneven steps are real movement, not errors."""
    info = {}
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    radius = np.linalg.norm(centers - centers.mean(0), axis=1).max()
    lo, hi = np.percentile(points, [2, 98], axis=0)
    room = hi - lo
    info["room_size_m"] = [round(float(v), 2) for v in (room[0], room[2], room[1])]      # width, depth, height
    info["camera_path_radius_m"] = round(float(radius), 2)
    info["pose_jumps"] = int((steps > 6 * max(np.median(steps), 1e-9)).sum())
    info["loop_gap_m"] = round(float(np.linalg.norm(centers[0] - centers[-1])), 2)
    scene_radius = 0.5 * float(np.linalg.norm(room[[0, 2]]))
    if radius < 0.15 * scene_radius:
        job.warn("The camera barely moved compared with the size of the room. It looks like you turned on the spot. "
                 "Side-step along the walls instead; turning in place cannot be reconstructed well.")
    if info["pose_jumps"] > 0.1 * len(steps) and not poses_verified:
        job.warn(f"The camera path has {info['pose_jumps']} sudden jumps. Some poses are probably wrong. "
                 "Blank walls, mirrors or blur are the usual causes.")
    return info


# ---------------------------------------------------------------- coverage: was enough of the room filmed?

def points_per_frame(depth, conf, w2c, K, geom, stride=4):
    """Confident 3D points seen by each frame, in the aligned world. Returns a list with one [n,3] array per frame."""
    world = unproject_depth_map_to_point_map(depth[..., None], w2c,
                                             intrinsics_at_vggt_size(K, geom, len(depth)))  # [S,h,w,3]
    t, l = geom["pad_top"], geom["pad_left"]
    world = world[:, t:t + geom["new_h"]:stride, l:l + geom["new_w"]:stride]
    c = conf[:, t:t + geom["new_h"]:stride, l:l + geom["new_w"]:stride]
    keep = (c >= np.percentile(c, 50)) & np.isfinite(world).all(-1)
    return [world[s][keep[s]] for s in range(len(world))]


def coverage_counts(frame_points, cell=0.1):
    """Looking down on the room, count how many different frames saw something in each cell x cell metre patch."""
    everything = np.concatenate([p[:, [0, 2]] for p in frame_points if len(p)])
    lo = np.percentile(everything, 1, axis=0) - 0.2
    hi = np.percentile(everything, 99, axis=0) + 0.2
    nx, nz = (np.ceil((hi - lo) / cell).astype(int) + 1).tolist()
    counts = np.zeros((nz, nx), dtype=np.int32)
    for p in frame_points:
        ij = np.floor((p[:, [0, 2]] - lo) / cell).astype(int)
        ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < nz)]
        seen = np.unique(ij, axis=0)
        counts[seen[:, 1], seen[:, 0]] += 1
    return counts, lo, lo + cell * np.array([nx, nz])        # the corners the grid really spans


def coverage_report(job, counts, min_views=3):
    """Share of the filmed area that fewer than min_views frames saw. A surface needs to appear in at least
    three frames taken from different positions before its depth can be pinned down."""
    seen = counts > 0
    weak = seen & (counts < min_views)
    info = {"coverage_weak_share": round(float(weak.sum() / max(seen.sum(), 1)), 3),
            "coverage_median_views": int(np.median(counts[seen])) if seen.any() else 0}
    if info["coverage_weak_share"] > 0.25:
        job.warn(f"{info['coverage_weak_share']:.0%} of the room was seen in fewer than {min_views} frames. "
                 "Those areas will come out blurry or with holes. Scan them again from more positions.")
    return info


def plot_coverage(counts, lo, hi, centers, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    shown = np.where(counts > 0, counts, np.nan)
    im = ax.imshow(shown, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="viridis",
                   vmin=0, vmax=max(3, np.nanpercentile(shown, 95)))
    ax.plot(centers[:, 0], centers[:, 2], "-", color="red", lw=1.5, label="camera path")
    ax.plot(centers[0, 0], centers[0, 2], "o", color="lime", ms=9, mec="black", label="start")
    ax.set_aspect("equal")
    ax.set_title("Coverage from above: how many frames saw each spot\n(dark = seen in few frames, white = never seen)")
    ax.set_xlabel("metres")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="frames")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_scene(centers, points, colors, path):
    idx = np.random.default_rng(0).choice(len(points), min(len(points), 30000), replace=False)
    p, c = points[idx], colors[idx] / 255.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (i, j, title, flip) in zip(axes, [(0, 2, "From above (the path you walked)", False),
                                              (0, 1, "From the side (floor at the bottom)", True)]):
        ax.scatter(p[:, i], p[:, j], c=c, s=0.3)
        ax.plot(centers[:, i], centers[:, j], "-", color="red", lw=1.5)
        ax.plot(centers[0, i], centers[0, j], "o", color="lime", ms=9, mec="black", label="start")
        ax.plot(centers[-1, i], centers[-1, j], "s", color="yellow", ms=8, mec="black", label="end")
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("metres")
        if flip:
            ax.invert_yaxis()                 # +Y is down in this convention
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def viewer_start_camera(w2c, centers, index=0):
    """Where the web viewer should open: at a real camera position from the scan, looking the way it looked.
    The viewer's axes are this world's turned half a turn about Z, so x and y change sign."""
    position = centers[index]
    forward = w2c[index, 2, :3]                              # the camera's viewing direction in the world
    target = position + forward
    flip = np.array([-1.0, -1.0, 1.0])
    return {"position": [round(float(v), 4) for v in position * flip],
            "target": [round(float(v), 4) for v in target * flip]}


# ---------------------------------------------------------------- the stage

def build_scene(job, frames, v):
    """frames: Frames from stage 1. v: Estimate from stage 2. Returns Scene."""
    s, report = job.s, job.report
    paths, batch, w2c, depth, depth_conf, geom = v.paths, v.batch, v.w2c.astype(np.float64), v.depth, v.depth_conf, v.geom
    phone = frames.capture["c2w"][v.used] if frames.capture else None
    refined = np.zeros(len(paths), dtype=bool)
    if frames.capture:
        K, report["focal_source"] = frames.capture["K"], "the phone's calibration"
    else:
        K, report["focal_source"] = intrinsics_for_frames(v.intrinsic, geom), "the pose model's estimate"

    report["pose_refinement"] = "off"
    if s.refine_poses:
        job.progress("refine", 0.0, "Matching details between photos to pin down where each was taken")
        print(f"Refining {len(paths)} camera poses on the CPU (30 minutes at most).", flush=True)
        try:
            with job.timer("refine_poses"):
                refined_w2c, refined_K, ba, sparse = refine_poses_in_own_process(
                    paths[0].parent, [p.name for p in paths], K, w2c, frames.width, frames.height, job.work / "colmap")
        except Exception as e:
            # The last line of the error names the cause (lines starting with "@" are a crash's stack trace).
            lines = [l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("@")]
            ba = {"rejected": "it stopped: " + (lines[-1][:300] if lines else type(e).__name__)}
        if ba["rejected"]:
            report["pose_refinement"] = "not used: " + ba["rejected"]
            job.warn(f"The camera poses could not be refined ({ba['rejected']}), so VGGT's poses are used as they "
                     "are and the room will look softer.")
        else:
            refined = ba["refined"]
            report.update(pose_refinement="used", ba_points=ba["points"], ba_camera_groups=len(ba["groups"]),
                          ba_reprojection_px=[round(ba["reproj_error_start"], 2), round(ba["reproj_error_final"], 2)],
                          frames_not_matched=int((~refined).sum()))
            print(f"Bundle adjustment refined {refined.sum()} of {len(refined)} cameras from {ba['points']:,} points: "
                  f"reprojection error {ba['reproj_error_start']:.1f} -> {ba['reproj_error_final']:.2f} px, "
                  f"focal length {K[0, 0]:.0f} -> {refined_K[0, 0]:.0f} px.", flush=True)
            if not refined.all():
                # A photo SIFT cannot tie to any other keeps VGGT's pose. On a real room scan, leaving such photos
                # out lost whole walls, while keeping them cost the matched views nothing (31.1 against 30.0 dB on
                # held-out photos) and their own views still rendered at 26 dB.
                job.warn(f"{(~refined).sum()} of {len(refined)} photos could not be matched to any other (a blank "
                         "wall or ceiling, blur, or a fast move), so those parts of the room may look softer.")
            if len(ba["groups"]) > 1:
                job.warn(f"The photos fell into {len(ba['groups'])} groups that could not be matched to each other, "
                         "so the groups may not line up exactly. Moving more slowly past plain surfaces keeps them together.")
            depth = depth * depth_scale_per_frame(depth, sparse, geom)[:, None, None]
            w2c, K = refined_w2c, refined_K

    fov = float(np.degrees(2 * np.arctan(frames.width / 2 / K[0, 0])))
    if not 15 < fov < 150:
        raise RuntimeError(f"The estimated horizontal field of view is {fov:.0f} degrees, which is not a phone camera. "
                           "The photos may be unusable (very dark, blurred, or a blank wall throughout).")

    down, scale = None, None
    if phone is not None:
        down, spread = gravity_from_phone(w2c, phone)
        report["gravity_spread_deg"] = round(spread, 2)
        # a scan through the ultra-wide lens has only the phone's rotations, so no distances to measure size from
        tracked = frames.capture["positions"]
        metres, spread = metres_from_phone(w2c, phone) if tracked else (None, float("inf"))
        report["scale_spread"] = round(spread, 3) if np.isfinite(spread) else None
        if metres is not None:
            scale = (metres, "the phone's motion tracking")
        elif not v.metric and tracked:
            job.warn("The phone's motion tracking was too unsteady to measure the room's size from, so the size is "
                     "estimated from an assumed camera height instead.")
    if scale is None and v.metric:
        scale = (1.0, "the pose model's estimate of real-world size")
    report["up_source"] = "the phone's gravity sensor" if down is not None else "the average tilt of the photos"

    raw_points, colors = build_point_cloud(batch, geom, w2c, K, depth, depth_conf, min(s.init_points, s.max_gaussians), s.seed)
    w2c, points, centers, scale, scale_source = align_scene(w2c, raw_points, s.assumed_camera_height_m, down, scale)
    depth = depth * scale
    path_info = check_camera_path(job, centers, points, poses_verified=report["pose_refinement"] == "used")
    coverage, cov_lo, cov_hi = coverage_counts(points_per_frame(depth, depth_conf, w2c, K, geom))
    path_info.update(coverage_report(job, coverage))

    report.update(frames_used=len(paths), init_points=len(points), focal_px=round(float(K[0, 0]), 1),
                  horizontal_fov_deg=round(fov, 1), scale_source=scale_source, **path_info)
    width, room_depth, height = path_info["room_size_m"]
    print(f"{len(paths)} cameras, {len(points):,} starting points. Scale set from {scale_source}. "
          f"Room about {width} m x {room_depth} m, {height} m high.", flush=True)
    plot_scene(centers, points, colors, job.out / "camera_path.jpg")
    plot_coverage(coverage, cov_lo, cov_hi, centers, job.out / "coverage.jpg")
    return Scene(paths, refined, frames.width, frames.height, K, w2c, centers, points, colors, depth, depth_conf, geom,
                 viewer_start_camera(w2c, centers))
