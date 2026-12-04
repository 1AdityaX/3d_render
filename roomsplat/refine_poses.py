"""Stage 3 (its own process): refine VGGT's camera poses with COLMAP bundle adjustment on SIFT matches.
Written for pycolmap 4.2.1.

Run as a script, so that COLMAP's libraries are never loaded next to PyTorch's (on some machines the two clash):
    python refine_poses.py <work_dir>      reads <work_dir>/job.npz, writes <work_dir>/result.npz"""
import json
import sys
from pathlib import Path

import numpy as np
import pycolmap

MIN_SHARED_POINTS = 100   # two frames must share this many triangulated SIFT points to count as tied together
MIN_REFINED_SHARE = 0.5   # if fewer than half the cameras end up refined, keep VGGT's poses for all of them
PRIOR_SIGMA = 0.02        # VGGT's camera positions are trusted to about 2% of the camera path's size
MAX_FOCAL_CHANGE = 0.2    # a focal length that moves by more than 20% means the solve went wrong


def refine_poses(image_dir, names, K, w2c, width, height, work_dir):
    """image_dir/names: the N frames, in the order they were filmed. K [3,3]: the shared pinhole camera for
    width x height frames. w2c [N,3,4]: VGGT's world-to-camera matrices (OpenCV axes).
    Returns (w2c_refined [N,3,4], K_refined [3,3], stats, sparse), in VGGT's world: same origin, axes and scale.

    SIFT decides how the cameras of a tied group sit relative to each other; VGGT still decides where each group
    sits in the room. stats["refined"] marks the cameras SIFT could tie to another; the others keep their
    VGGT pose. sparse = (frame [M], xy [M,2], depth [M]): every sighting of a SIFT point, as the frame that saw
    it, the pixel it was seen at, and its depth along that camera's viewing direction. If the refinement is
    rejected, the inputs come back unchanged, sparse is empty and stats["rejected"] says why."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"
    db_path.unlink(missing_ok=True)            # COLMAP adds to an existing database, so always start from none
    pycolmap.logging.logtostderr = True        # otherwise pycolmap also writes log files into the temp folder
    pycolmap.logging.minloglevel = 2           # errors only
    N = len(names)
    centers = -np.einsum("nji,nj->ni", w2c[:, :, :3], w2c[:, :, 3])
    path_size = np.linalg.norm(centers[:, None] - centers[None], axis=-1).max()     # largest camera-to-camera distance

    # 1. SIFT features. The camera starts from VGGT's intrinsics; without camera_params COLMAP would guess from EXIF.
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.estimate_affine_shape = True       # these three find more matches on plain walls,
    extraction.sift.domain_size_pooling = True         # at about 1.6x the extraction time
    extraction.sift.peak_threshold = 0.0033            # half of COLMAP's default: keeps fainter keypoints
    extraction.sift.max_num_features = 4096            # a soft limit (COLMAP keeps whole scale levels, so a frame can
                                                       # keep about twice this). Matching time grows with the square
                                                       # of the count; a plain room has about 1,000 per frame
    pycolmap.extract_features(db_path, image_dir, image_names=list(names), camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)

    # 2. Match only pairs that can overlap: the next 10 frames in time, plus the 10 nearest cameras by VGGT pose
    #    that look the same way (within 45 degrees). COLMAP verifies each pair's matches geometrically.
    forward = w2c[:, 2, :3]                                                  # viewing direction of each camera
    pairs = set()
    for i in range(N):
        pairs.update((i, j) for j in range(i + 1, min(i + 11, N)))
        distance = np.linalg.norm(centers - centers[i], axis=1)
        distance[forward @ forward[i] < np.cos(np.radians(45))] = np.inf
        distance[i] = np.inf
        pairs.update((min(i, j), max(i, j)) for j in np.argsort(distance)[:10] if np.isfinite(distance[j]))
    (work_dir / "pairs.txt").write_text("".join(f"{names[i]} {names[j]}\n" for i, j in sorted(pairs)))
    matching = pycolmap.FeatureMatchingOptions()
    matching.guided_matching = True                    # second matching pass along the epipolar lines: more inliers
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = work_dir / "pairs.txt"
    verification = pycolmap.TwoViewGeometryOptions()
    verification.ransac.random_seed = 0                # the geometric check draws random samples: fix them, so that
    pycolmap.match_image_pairs(db_path, matching_options=matching, pairing_options=pairing,      # two runs agree
                               verification_options=verification, device=pycolmap.Device.cpu)

    # 3. A reconstruction holding the camera and every frame at its VGGT pose. Image ids are read back by name:
    #    COLMAP numbers images in the order its extraction threads finish, not in the order of names.
    db = pycolmap.Database.open(db_path)
    camera = db.read_all_cameras()[0]
    if (camera.width, camera.height) != (width, height):
        raise ValueError(f"K is for {width}x{height} frames but the files are {camera.width}x{camera.height}")
    image_ids = [db.read_image_with_name(name).image_id for name in names]
    db.close()
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(camera)
    for name, image_id, pose in zip(names, image_ids, w2c):
        rec.add_image_with_trivial_frame(pycolmap.Image(name=name, camera_id=camera.camera_id, image_id=image_id),
                                         pycolmap.Rigid3d(pose))

    # 4. Four rounds of: triangulate points with the cameras held still, then bundle adjustment.
    #    The first round accepts matches up to 32 px off, because VGGT's poses are several pixels out and COLMAP's
    #    usual 4 px limit would throw most matches away. The limit halves each round; the last is COLMAP's default.
    #    BA refines every pose and the focal length (principal point fixed) with a robust loss whose width follows
    #    the limit. Each camera centre is also softly tied to VGGT's, which stops the solution drifting away.
    ba = pycolmap.BundleAdjustmentOptions()
    ba.refine_focal_length, ba.refine_principal_point = True, False
    ba.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    priors = [pycolmap.PosePrior(corr_data_id=rec.image(image_id).data_id, position=center,
                                 position_covariance=np.eye(3) * (PRIOR_SIGMA * path_size) ** 2,
                                 coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN)
              for image_id, center in zip(image_ids, centers)]
    usable, error_start = False, None
    for max_error in (32, 16, 8, 4):
        options = pycolmap.IncrementalPipelineOptions()
        options.mapper.filter_max_reproj_error = max_error                     # pixels
        options.triangulation.merge_max_reproj_error = max_error
        options.triangulation.complete_max_reproj_error = max_error
        options.triangulation.create_max_angle_error = max_error / 2           # degrees
        options.triangulation.continue_max_angle_error = max_error / 2
        pycolmap.triangulate_points(rec, db_path, image_dir, work_dir / "sparse", clear_points=True, options=options)
        if rec.num_points3D() == 0:            # nothing matched; BA with no points would also leave rec shifted
            usable = False
            break
        if error_start is None:
            error_start = rec.compute_mean_reprojection_error()
        pycolmap.ObservationManager(rec).filter_observations_with_negative_depth()
        config = pycolmap.BundleAdjustmentConfig()
        for image_id in image_ids:
            config.add_image(image_id)
        ba.ceres.loss_function_scale = max_error / 4                           # pixels
        adjuster = pycolmap.create_pose_prior_bundle_adjuster(ba, pycolmap.PosePriorBundleAdjustmentOptions(),
                                                              config, priors, rec)
        usable = adjuster.solve().is_solution_usable()
    pycolmap.ObservationManager(rec).filter_all_points3D(4.0, 1.5)     # COLMAP's limits: 4 px, 1.5 degree angle
    rec.update_point_3d_errors()

    # 5. Read the result back: BA's cameras, and for each frame the SIFT points it saw with their depth.
    ba_w2c = np.stack([rec.image(image_id).cam_from_world().matrix() for image_id in image_ids])
    ba_centers = -np.einsum("nji,nj->ni", ba_w2c[:, :, :3], ba_w2c[:, :, 3])
    seen, frame, xy, depth = [], [], [], []
    for n, (image_id, pose) in enumerate(zip(image_ids, ba_w2c)):
        observed = rec.image(image_id).get_observation_points2D()
        seen.append({p.point3D_id for p in observed})
        frame += [n] * len(observed)
        xy += [p.xy for p in observed]
        depth += [pose[2, :3] @ rec.point3D(p.point3D_id).xyz + pose[2, 3] for p in observed]
    sparse = (np.array(frame, dtype=int), np.array(xy).reshape(-1, 2), np.array(depth))

    # 6. Group the frames that are tied together, directly or through other frames, by enough shared points.
    #    With fewer than about 100 shared points, BA's answer for a pair of frames changed with the poses it
    #    started from, so such a pair does not count as tied. A frame tied to no other frame is in no group.
    shared = np.array([[len(a & b) for b in seen] for a in seen])              # points shared by every pair of frames
    group = np.arange(N)
    for _ in range(N):         # each frame takes the lowest group number among the frames it is tied to, until settled
        group = np.minimum(group, np.where(shared >= MIN_SHARED_POINTS, group[None, :], N).min(axis=1))
    groups = [np.flatnonzero(group == g) for g in np.unique(group) if (group == g).sum() > 1]
    refined = np.zeros(N, dtype=bool)
    for members in groups:
        refined[members] = True
    K_refined = rec.camera(camera.camera_id).calibration_matrix()
    stats = dict(points=rec.num_points3D(), reproj_error_start=error_start,
                 reproj_error_final=rec.compute_mean_reprojection_error(),
                 groups=[[int(n) for n in members] for members in groups], refined=refined, rejected=None)
    if not usable:
        stats["rejected"] = "bundle adjustment found no usable solution"
    elif refined.sum() < MIN_REFINED_SHARE * N:
        stats["rejected"] = (f"only {refined.sum()} of {N} photos could be matched to another; move more slowly "
                             "and keep furniture or the floor in view")
    elif np.abs(np.diag(K_refined)[:2] / np.diag(K)[:2] - 1).max() > MAX_FOCAL_CHANGE:
        stats["rejected"] = f"the focal length moved from {K[0, 0]:.0f} to {K_refined[0, 0]:.0f} pixels"
    if stats["rejected"]:
        stats["refined"] = np.zeros(N, dtype=bool)
        return w2c.copy(), K.copy(), stats, (np.zeros(0, dtype=int), np.zeros((0, 2)), np.zeros(0))

    # 7. SIFT fixes the shape of each group, but a group can still swing as a whole (too few matches tie it to the
    #    others). So each group goes back onto its VGGT cameras as one rigid body: turned by the average rotation
    #    between its BA and VGGT orientations, and moved so both have the same centre.
    out = w2c.copy()
    for g in groups:
        U, _, Vt = np.linalg.svd(np.einsum("nji,njk->ik", w2c[g, :, :3], ba_w2c[g, :, :3]))
        Q = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt        # VGGT world = Q @ BA world, for this group
        R = ba_w2c[g, :, :3] @ Q.T
        C = (ba_centers[g] - ba_centers[g].mean(0)) @ Q.T + centers[g].mean(0)
        out[g] = np.concatenate([R, -np.einsum("nij,nj->ni", R, C)[:, :, None]], axis=2)
    return out, K_refined, stats, sparse


if __name__ == "__main__":
    work_dir = Path(sys.argv[1])
    job = np.load(work_dir / "job.npz")
    w2c, K, stats, (frame, xy, depth) = refine_poses(str(job["image_dir"]), job["names"].tolist(), job["K"], job["w2c"],
                                                     int(job["width"]), int(job["height"]), work_dir)
    np.savez(work_dir / "result.npz", w2c=w2c, K=K, refined=stats.pop("refined"), sparse_frame=frame, sparse_xy=xy,
             sparse_depth=depth, stats=json.dumps(stats, default=float))
