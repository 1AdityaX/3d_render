"""Stage 5: save the splat (.ply), then compress it with splat-transform into a .sog file and a single-file viewer."""
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .job import run

GPU_ARGS = []                        # splat-transform's default: compress on the GPU through WebGPU/Vulkan
CPU_ARGS = ["-g", "cpu"]

VIEWER_DEFAULTS = {          # the SuperSplat viewer's standard settings; only the camera is changed below
    "version": 2, "tonemapping": "linear", "highPrecisionRendering": False, "background": {"color": [0, 0, 0]},
    "postEffectSettings": {
        "sharpness": {"enabled": False, "amount": 0}, "bloom": {"enabled": False, "intensity": 0.1, "blurLevel": 2},
        "grading": {"enabled": False, "brightness": 1, "contrast": 1, "saturation": 1, "tint": [1, 1, 1]},
        "vignette": {"enabled": False, "intensity": 0.5, "inner": 0.3, "outer": 0.75, "curvature": 1},
        "fringing": {"enabled": False, "intensity": 0.5}},
    "animTracks": [], "annotations": [], "startMode": "default",
}


def write_splat_ply(splats, path, min_opacity=0.0, box=None, antialiased=False):
    """Save Gaussians in the standard 3DGS PLY layout: position, colour (spherical harmonics), opacity, scale, rotation.
    Values are stored raw (opacity before sigmoid, scale as log), which is what every 3DGS tool expects.
    min_opacity > 0 leaves out Gaussians that are almost transparent.
    box = (lowest corner, highest corner) leaves out Gaussians whose centre is outside it.
    antialiased=True adds the header line "SplatRenderMode: mip", which tells splat-transform and the PlayCanvas
    viewer that the splat was trained with the antialiasing filter (the same line Brush writes)."""
    with torch.no_grad():
        means = splats["means"].detach().float().cpu().numpy()
        sh0 = splats["sh0"].detach().float().cpu().numpy().reshape(len(means), -1)                      # [N,3]
        shN = splats["shN"].detach().float().cpu().permute(0, 2, 1).reshape(len(means), -1).numpy()     # all R, then G, then B
        opacities = splats["opacities"].detach().float().cpu().numpy()[:, None]
        scales = splats["scales"].detach().float().cpu().numpy()
        quats = F.normalize(splats["quats"].detach().float(), dim=-1).cpu().numpy()                     # (w, x, y, z)
    table = np.concatenate([means, sh0, shN, opacities, scales, quats], axis=1).astype("<f4")
    table = table[np.isfinite(table).all(axis=1)]                                                       # drop broken rows
    if min_opacity > 0:
        column = 3 + sh0.shape[1] + shN.shape[1]                                                        # the opacity column
        table = table[1.0 / (1.0 + np.exp(-table[:, column].astype(np.float64))) >= min_opacity]
    if box is not None:
        table = table[inside_box(table[:, :3], *box)]
    names = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(sh0.shape[1])] + [f"f_rest_{i}" for i in range(shN.shape[1])] +
             ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    header = "ply\nformat binary_little_endian 1.0\n" + ("comment SplatRenderMode: mip\n" if antialiased else "") + \
             f"element vertex {len(table)}\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(table.tobytes())
    return len(table)


def room_box(points, centers, margin):
    """The room's extent plus a margin, as (lowest corner, highest corner). The extent is the starting point cloud
    with the outer 1% on each side ignored (a few VGGT points are wild), widened to include every camera position."""
    lo = np.minimum(np.percentile(points, 1, axis=0), centers.min(axis=0)) - margin
    hi = np.maximum(np.percentile(points, 99, axis=0), centers.max(axis=0)) + margin
    return lo, hi


def inside_box(xyz, lo, hi):
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)


def file_mb(path):
    return round(Path(path).stat().st_size / 1024**2, 2)


def write_viewer_settings(path, start, fov=75):
    """Settings file that makes the viewer open inside the room, at a camera position from the scan.
    Without it the viewer opens outside the room looking in through the walls."""
    settings = dict(VIEWER_DEFAULTS, cameras=[{"initial": {"position": start["position"], "target": start["target"], "fov": fov}}])
    with open(path, "w") as f:
        json.dump(settings, f)
    return path


def compress_splat(ply, outputs, viewer_settings):
    """Write each output (.sog, .html) from the PLY with splat-transform. Tries the GPU first; where the machine has
    no Vulkan driver it compresses on the CPU, which gives the same files more slowly.
    Returns which of the two was used."""
    exe = shutil.which("splat-transform")
    if not exe:
        raise RuntimeError("splat-transform is not installed (npm install -g @playcanvas/splat-transform)")

    def convert(out, mode, check=True):
        extra = ["--viewer-settings", str(viewer_settings)] if str(out).endswith(".html") else []
        return run([exe, "-w", "-q", *mode, *extra, str(ply), "--filter-nan", str(out)], check=check, timeout=1800)

    first = outputs[0]
    mode, used = GPU_ARGS, "GPU"
    if convert(first, GPU_ARGS, check=False).returncode != 0 or not Path(first).exists():
        mode, used = CPU_ARGS, "CPU"
        convert(first, CPU_ARGS)
    for out in outputs[1:]:
        convert(out, mode)
    return used


# ---------------------------------------------------------------- the stage

def export(job, scene, trained):
    """Writes room.ply (the full master copy), room.sog and tour.html into the output folder."""
    s, report = job.s, job.report
    ply, sog, html = job.out / "room.ply", job.out / "room.sog", job.out / "tour.html"
    web_ply = job.work / "room_web.ply"      # pruned copy that the web files are made from

    # Stray Gaussians far outside the room. Measured on every run, so runs with and without the crop can be
    # compared; only removed from the web files when crop_margin_m is set.
    box = room_box(scene.points, scene.centers, s.crop_margin_m if s.crop_margin_m is not None else 0.5)
    outside = ~inside_box(trained.splats["means"].detach().cpu().numpy(), *box)
    report["outside_room_share"] = round(float(outside.mean()), 4)

    with job.timer("export_ply"):
        kept = write_splat_ply(trained.splats, ply, antialiased=s.antialiased)
        web_kept = write_splat_ply(trained.splats, web_ply, min_opacity=s.prune_opacity, antialiased=s.antialiased,
                                   box=box if s.crop_margin_m is not None else None)
    report.update(gaussians_exported=kept, gaussians_in_web_files=web_kept, ply_mb=file_mb(ply))
    print(f"Saved room.ply: {kept:,} Gaussians, {report['ply_mb']} MB. Web files use {web_kept:,}.", flush=True)

    with job.timer("compress"):
        settings = write_viewer_settings(job.work / "viewer_settings.json", scene.viewer_start)
        report["compression"] = compress_splat(web_ply, [sog, html], settings)
    report.update(sog_mb=file_mb(sog), html_mb=file_mb(html), viewer_start=scene.viewer_start)
    print(f"Saved room.sog ({report['sog_mb']} MB) and tour.html ({report['html_mb']} MB), compressed on the "
          f"{report['compression']}.", flush=True)
