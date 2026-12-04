"""The whole job: one room's video or scan in, a walkable 3D tour and a room mesh out."""
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from .job import Job, Settings

# What the output folder holds when everything worked, by role.
FILES = {"tour": "tour.html", "splat": "room.sog", "mesh": "room.glb", "plan": "floorplan.jpg", "metrics": "metrics.json"}


def process(source, out_dir, work_dir, settings=None, on_progress=None, model_cache=None):
    """source: a video file, a folder of photos, or a scan zip from the Android app.
    out_dir receives the results (see FILES, plus room.ply and a few diagnostic pictures); work_dir is scratch space.
    on_progress(stage, fraction of the whole job, message) is called as the job advances.
    model_cache: folder where the pose model's weights are kept between jobs.
    Returns the report that is also saved as metrics.json. Raises RuntimeError with a message for the person who
    made the scan when the input cannot be turned into a room."""
    if not torch.cuda.is_available():
        raise RuntimeError("This pipeline needs an NVIDIA GPU.")
    from . import export, frames, handoff, mesh, poses, scene, train      # imported here: they load VGGT and gsplat

    s = settings or Settings()
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    job = Job(s, work_dir, out_dir, on_progress)
    random.seed(s.seed)
    np.random.seed(s.seed)
    torch.manual_seed(s.seed)
    job.report.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__)

    job.progress("frames", 0.0, "Reading the photos")
    with job.timer("frames"):
        chosen = frames.prepare_frames(job, Path(source))
    job.progress("poses", 0.0, "Working out where each photo was taken")
    estimate = poses.estimate_poses(job, chosen, model_cache)
    room = scene.build_scene(job, chosen, estimate)
    del estimate
    job.progress("train", 0.0, "Building the 3D room")
    trained = train.train(job, room)
    job.progress("export", 0.0, "Packing the tour for the web")
    try:
        export.export(job, room, trained)
    except Exception as e:
        job.warn(f"The tour could not be compressed ({str(e)[:400]}). room.ply is still usable: open it at https://superspl.at/editor.")
    if s.mesh_voxel_m:
        job.progress("mesh", 0.0, "Making the 3D model and floor plan")
        try:
            mesh.build_mesh(job, room, trained)
        except Exception as e:
            job.warn(f"The room mesh could not be made ({type(e).__name__}: {str(e)[:300]}). The tour is not affected.")

    if s.export_colmap:
        try:
            handoff.export_colmap(job, room, trained)
        except Exception as e:
            job.warn(f"The COLMAP copy of the scene could not be written ({type(e).__name__}: {str(e)[:300]}).")

    report = job.report
    report["settings"] = vars(s)
    report["seconds"] = dict(job.timings)
    report["gpu_seconds"] = round(sum(job.timings.get(k, 0) for k in ("pose_model_inference", "train", "evaluate", "mesh")), 1)
    report["warnings"] = list(job.warnings)
    (job.out / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    report["files"] = {role: name for role, name in FILES.items() if (job.out / name).exists()}
    job.progress("mesh", 1.0, "Done")
    return report
