"""Stage 4: train the Gaussian splat with gsplat (MCMC strategy), then score it on frames it never saw."""
import math
from dataclasses import dataclass

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import MCMCStrategy
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from .job import DEVICE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SH_DEGREE = 3                 # view-dependent colour detail (3 is the 3DGS standard)
SH_C0 = 0.28209479177387814   # constant that converts RGB to the first spherical-harmonic coefficient


@dataclass
class Trained:
    splats: torch.nn.ParameterDict
    pose_adjust: torch.nn.Module | None    # the small per-camera corrections training learned
    images: torch.Tensor                   # [S,H,W,3] uint8 on the GPU
    K: torch.Tensor                        # [3,3]
    c2w: torch.Tensor                      # [S,4,4] the cameras training started from


# ---------------------------------------------------------------- building blocks

class CameraOptModule(torch.nn.Module):
    """A small learnable correction per camera: 3 numbers for position, 6 for rotation. From gsplat's examples."""

    def __init__(self, n):
        super().__init__()
        self.embeds = torch.nn.Embedding(n, 9)
        torch.nn.init.zeros_(self.embeds.weight)
        self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, camtoworlds, embed_ids):
        deltas = self.embeds(embed_ids)                                   # [C, 9]
        d6 = deltas[..., 3:] + self.identity
        b1 = F.normalize(d6[..., :3], dim=-1)                             # 6D rotation -> matrix (Gram-Schmidt)
        b2 = F.normalize(d6[..., 3:] - (b1 * d6[..., 3:]).sum(-1, keepdim=True) * b1, dim=-1)
        rot = torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)
        transform = torch.eye(4, device=deltas.device).repeat(len(embed_ids), 1, 1)
        transform[:, :3, :3] = rot
        transform[:, :3, 3] = deltas[..., :3]
        return camtoworlds @ transform


class ExposureModule(torch.nn.Module):
    """One 3x4 colour matrix per training frame, applied to the render before it is compared with the photo.
    It absorbs the phone's auto-exposure and auto white balance, which the splat would otherwise explain with
    floaters and view-dependent colour. The matrices are not exported: the viewer shows the scene at the scan's
    average exposure and tint. (The idea is from Hierarchical 3D Gaussian Splatting, Kerbl et al. 2024.)"""

    def __init__(self, n):
        super().__init__()
        self.affine = torch.nn.Parameter(torch.eye(3, 4).repeat(n, 1, 1))     # every frame starts as "no change"
        self.register_buffer("identity", torch.eye(3, 4))

    def forward(self, rgb, slot):
        # Keep the average over all frames at "no change". Without this the scene can drift darker while every
        # matrix drifts brighter: the training loss cannot tell the two apart, but the viewer shows only the scene.
        m = (self.affine - self.affine.mean(0) + self.identity)[slot]
        return rgb @ m[:, :3].T + m[:, 3]


def _gaussian_window(size=11, sigma=1.5, channels=3, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())[:, None]
    return (g @ g.T)[None, None].repeat(channels, 1, 1, 1)


def ssim(a, b, window=None):
    """Structural similarity for images shaped [B,3,H,W] in 0..1 (the same definition 3DGS uses)."""
    if window is None:
        window = _gaussian_window(channels=a.shape[1], device=a.device)
    pad, ch = window.shape[-1] // 2, a.shape[1]
    mu_a, mu_b = F.conv2d(a, window, padding=pad, groups=ch), F.conv2d(b, window, padding=pad, groups=ch)
    var_a = F.conv2d(a * a, window, padding=pad, groups=ch) - mu_a ** 2
    var_b = F.conv2d(b * b, window, padding=pad, groups=ch) - mu_b ** 2
    cov = F.conv2d(a * b, window, padding=pad, groups=ch) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))).mean()


def psnr(a, b):
    return float(-10.0 * torch.log10(F.mse_loss(a, b).clamp_min(1e-10)))


def match_colors(render, photo):
    """The render after the one 3x4 colour matrix that best maps it onto the photo (least squares, closed form).
    Used only for scoring, so that a frame is not marked down for the phone's exposure and white balance at the
    moment it was taken. Both images are [H,W,3] in 0..1."""
    x = render.reshape(-1, 3).double()
    a = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)                          # [pixels,4]
    ata = (a.T @ a / len(a)).cpu() + 1e-6 * torch.eye(4, dtype=torch.float64)     # 4x4, solved on the CPU
    atb = (a.T @ photo.reshape(-1, 3).double() / len(a)).cpu()
    w = torch.linalg.solve(ata, atb).to(render)                                   # [4,3]
    return (render @ w[:3] + w[3]).clamp(0, 1)


def create_splats(points, colors_u8, scene_scale, init_opacity=0.5, init_scale=0.1):
    """One Gaussian per starting point, plus one Adam optimizer per parameter group (gsplat's MCMC settings)."""
    pts = np.asarray(points, dtype=np.float32)
    dists, _ = NearestNeighbors(n_neighbors=4).fit(pts).kneighbors(pts)
    avg_dist = np.sqrt((dists[:, 1:] ** 2).mean(axis=1)).clip(min=1e-7)            # mean distance to 3 neighbours
    N = len(pts)
    sh = torch.zeros(N, (SH_DEGREE + 1) ** 2, 3)
    sh[:, 0, :] = (torch.from_numpy(np.asarray(colors_u8)).float() / 255.0 - 0.5) / SH_C0
    params = [
        ("means", torch.from_numpy(pts), 1.6e-4 * scene_scale),
        ("scales", torch.log(torch.from_numpy(avg_dist) * init_scale)[:, None].repeat(1, 3), 5e-3),
        ("quats", torch.rand(N, 4), 1e-3),
        ("opacities", torch.logit(torch.full((N,), init_opacity)), 5e-2),
        ("sh0", sh[:, :1, :].clone(), 2.5e-3),
        ("shN", sh[:, 1:, :].clone(), 2.5e-3 / 20),
    ]
    splats = torch.nn.ParameterDict({name: torch.nn.Parameter(value.float()) for name, value, _ in params}).to(DEVICE)
    optimizers = {name: torch.optim.Adam([{"params": splats[name], "lr": lr, "name": name}], eps=1e-15, fused=True)
                  for name, _, lr in params}                         # fused: one GPU call per update, as gsplat's trainer
    return splats, optimizers


def render(splats, camtoworlds, Ks, width, height, antialiased, sh_degree=SH_DEGREE, render_mode="RGB"):
    """Render images for cameras given as camera-to-world matrices [C,4,4]. Returns [C,H,W,3] for render_mode "RGB",
    or [C,H,W,4] for "RGB+ED", where the 4th channel is depth (distance along the camera's viewing direction).

    antialiased: every Gaussian is drawn at least about a pixel wide and its opacity is reduced to match (the
    Mip-Splatting filter, 0.1 pixels squared). The exported files are tagged so the web viewer draws them the
    same way; a viewer that ignored the tag would show them slightly too opaque."""
    colors, alphas, info = rasterization(
        means=splats["means"],
        quats=splats["quats"],                               # normalised inside gsplat
        scales=torch.exp(splats["scales"]),
        opacities=torch.sigmoid(splats["opacities"]),
        colors=torch.cat([splats["sh0"], splats["shN"]], dim=1),
        viewmats=torch.linalg.inv_ex(camtoworlds).inverse,   # inv_ex: no error check, which would stall the GPU
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
        near_plane=0.01,
        far_plane=1e10,
        render_mode=render_mode,
        rasterize_mode="antialiased" if antialiased else "classic",
        eps2d=0.1 if antialiased else 0.3,      # the screen-space filter size each viewer mode expects
    )
    return colors, alphas, info


def needle_penalty(log_scales, max_ratio):
    """Penalty for needle-shaped Gaussians: those whose longest axis is more than max_ratio times their middle axis.
    Flat discs (two long axes and one short) are left alone, because walls and tables need them.
    Works on log scales, where a ratio of lengths is a difference: log(longest) - log(middle)."""
    s = torch.sort(log_scales, dim=-1).values                  # per Gaussian: smallest, middle, longest
    excess = s[:, 2] - s[:, 1] - math.log(max_ratio)           # > 0 only for needles
    return excess.clamp_min(0).mean()


def needle_share(log_scales, max_ratio):
    """Share of Gaussians that are needles, for the report."""
    s = torch.sort(log_scales, dim=-1).values
    return float((s[:, 2] - s[:, 1] > math.log(max_ratio)).float().mean())


def depth_targets(depth, conf, geom, width, height):
    """VGGT's depth maps, resized to the training frames. depth and conf: [S,h,w] at VGGT's resolution, depth already
    in scene units. Returns target depth [S,H,W] and a mask [S,H,W] of the pixels worth trusting: inside the picture
    (not white padding), positive, and in the more confident half (the same rule as the starting point cloud)."""
    t, l, h, w = geom["pad_top"], geom["pad_left"], geom["new_h"], geom["new_w"]
    d, c = depth[:, t:t + h, l:l + w], conf[:, t:t + h, l:l + w]
    valid = np.isfinite(d) & (d > 0)
    good = valid & (c >= np.percentile(c[valid], 50))
    d = torch.from_numpy(np.where(valid, d, 0).astype(np.float32))[:, None]                     # [S,1,h,w]
    good = torch.from_numpy(good.astype(np.float32))[:, None]
    # nearest-neighbour resizing, so no pixel gets a made-up depth halfway between a chair and the wall behind it
    d = F.interpolate(d, size=(height, width), mode="nearest-exact")[:, 0]
    good = F.interpolate(good, size=(height, width), mode="nearest-exact")[:, 0] > 0.5
    return d.to(DEVICE), good.to(DEVICE)


def split_frames(n, test_every):
    ids = np.arange(n)
    if test_every and test_every > 1:
        return ids[ids % test_every != 0], ids[ids % test_every == 0]
    return ids, ids[:0]


def train_splat(s, images, K, camtoworlds, points, colors_u8, target_depth=None, depth_mask=None, on_step=None):
    """s: Settings. images: uint8 [S,H,W,3] on GPU. K: [3,3]. camtoworlds: [S,4,4].
    target_depth and depth_mask: [S,H,W] from depth_targets(), used when s.depth_weight > 0.
    on_step(step, gaussians) is called every 100 steps.
    Returns (splats, pose_adjust, train_ids, test_ids, stats)."""
    device = images.device
    S, H, W, _ = images.shape
    steps = s.train_steps
    train_ids, test_ids = split_frames(S, s.test_every)
    centers = camtoworlds[:, :3, 3]
    scene_scale = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
    Ks = K[None]

    splats, optimizers = create_splats(points, colors_u8, scene_scale)
    strategy = MCMCStrategy(cap_max=s.max_gaussians, refine_stop_iter=int(steps * 0.85))
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state()
    decay = 0.01 ** (1.0 / steps)                                        # learning rate falls to 1% by the end
    schedulers = [torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=decay)]

    pose_adjust, pose_optimizer = None, None
    if s.optimize_poses:
        pose_adjust = CameraOptModule(S).to(device)
        pose_optimizer = torch.optim.Adam(pose_adjust.parameters(), lr=1e-5, weight_decay=1e-6)
        schedulers.append(torch.optim.lr_scheduler.ExponentialLR(pose_optimizer, gamma=decay))

    exposure, exposure_optimizer = None, None
    if s.exposure_comp:
        slot = {int(f): n for n, f in enumerate(train_ids)}             # frame number -> row of its colour matrix
        exposure = ExposureModule(len(train_ids)).to(device)
        exposure_optimizer = torch.optim.Adam(exposure.parameters(), lr=2e-3)
        # 500 steps of warm-up so the scene settles first, then a smooth fall to 10% by the last step
        schedulers.append(torch.optim.lr_scheduler.LambdaLR(
            exposure_optimizer, lambda n: min(1.0, (n + 1) / 500) * 0.1 ** (n / steps)))

    window = _gaussian_window(device=device)
    sh_interval = max(1, min(1000, steps // 4))                          # unlock colour detail gradually
    use_depth = s.depth_weight > 0 and target_depth is not None
    depth_errors = []                                                    # for the report
    generator = torch.Generator().manual_seed(s.seed)
    order = []
    for step in range(steps):
        if not order:                                                    # a fresh shuffle of all the training frames
            order = train_ids[torch.randperm(len(train_ids), generator=generator).numpy()].tolist()
        i = order.pop()
        target = images[i].float() / 255.0                               # [H,W,3]
        c2w = camtoworlds[i][None]
        if pose_adjust is not None:
            c2w = pose_adjust(c2w, torch.tensor([i], device=device))

        out, alphas, info = render(splats, c2w, Ks, W, H, s.antialiased, sh_degree=min(step // sh_interval, SH_DEGREE),
                                   render_mode="RGB+ED" if use_depth else "RGB")
        colors = out[..., :3]
        if exposure is not None:
            colors = exposure(colors, slot[i]).clamp(0.0, 1.0)           # the photo is clipped to 0..1 as well

        l1 = F.l1_loss(colors[0], target)
        ssim_value = ssim(colors.permute(0, 3, 1, 2), target[None].permute(0, 3, 1, 2), window)
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_value)
        # MCMC needs these two small penalties: they keep Gaussians from all becoming opaque or huge
        loss = loss + 0.01 * torch.sigmoid(splats["opacities"]).mean() + 0.01 * torch.exp(splats["scales"]).mean()

        if use_depth:
            # Relative depth error, |rendered - VGGT| / VGGT, on trusted pixels. Relative, so a 10 cm error counts
            # more on a chair 1 m away than on a wall 4 m away. Floaters in front of a surface make the rendered
            # depth too small, so this pushes them back onto the surface or out of the picture.
            m = depth_mask[i] & (alphas[0, ..., 0] > 0.5)                # where nothing is drawn yet, depth reads 0
            if m.any():
                depth_error = ((out[0, ..., 3][m] - target_depth[i][m]).abs() / target_depth[i][m]).mean()
                loss = loss + s.depth_weight * depth_error
                if step % 100 == 0 and step >= 500:           # before that, too little of the picture is covered
                    depth_errors.append(float(depth_error.detach()))
        if s.needle_weight > 0:
            loss = loss + s.needle_weight * needle_penalty(splats["scales"], s.needle_max_ratio)
        loss.backward()

        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if pose_optimizer is not None:
            pose_optimizer.step()
            pose_optimizer.zero_grad(set_to_none=True)
        if exposure_optimizer is not None:
            exposure_optimizer.step()
            exposure_optimizer.zero_grad(set_to_none=True)
        for scheduler in schedulers:
            scheduler.step()

        # relocate dead Gaussians, add new ones, and add the MCMC noise
        strategy.step_post_backward(params=splats, optimizers=optimizers, state=state, step=step, info=info,
                                    lr=schedulers[0].get_last_lr()[0])
        if on_step and step % 100 == 0:
            on_step(step, len(splats["means"]))
        if step % 1000 == 0:
            print(f"step {step}: loss {loss.item():.3f}, {len(splats['means']):,} Gaussians", flush=True)

    stats = {"gaussians": int(len(splats["means"])), "train_frames": int(len(train_ids)), "test_frames": int(len(test_ids))}
    if len(depth_errors) >= 10:                # enough samples for two windows that do not overlap
        stats["depth_rel_error_start"] = round(float(np.mean(depth_errors[:5])), 4)    # steps 500 to 900
        stats["depth_rel_error_end"] = round(float(np.mean(depth_errors[-5:])), 4)     # the last 500 steps
    return splats, pose_adjust, train_ids, test_ids, stats


@torch.no_grad()
def evaluate(splats, images, K, camtoworlds, ids, antialiased, pose_adjust=None):
    """PSNR and SSIM for the given frames, rendered as the viewer shows them (no per-frame colour matrix).
    Each frame is scored twice: as rendered, and after matching its exposure and tint to the photo. The matched
    score is the one to compare between runs: it measures the room, not the phone's exposure at that moment.
    Returns one row per frame plus the rendered images."""
    S, H, W, _ = images.shape
    rows, renders = [], {}
    window = _gaussian_window(device=images.device)
    for i in ids:
        i = int(i)
        c2w = camtoworlds[i][None]
        if pose_adjust is not None:
            c2w = pose_adjust(c2w, torch.tensor([i], device=images.device))
        out = render(splats, c2w, K[None], W, H, antialiased)[0][0].clamp(0, 1)
        gt = images[i].float() / 255.0
        matched = match_colors(out, gt)
        rows.append({"frame": i, "psnr": psnr(out, gt), "psnr_matched": psnr(matched, gt),
                     "ssim": float(ssim(out.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], window)),
                     "ssim_matched": float(ssim(matched.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], window))})
        renders[i] = (out * 255).byte().cpu().numpy()
    return rows, renders


def save_comparison(rows, renders, images, path, title):
    """Best, median and worst frames side by side: real photo on the left, render on the right."""
    ordered = sorted(rows, key=lambda r: r["psnr_matched"])
    picks = [ordered[-1], ordered[len(ordered) // 2], ordered[0]] if len(ordered) >= 3 else ordered
    labels = ["best", "median", "worst"] if len(ordered) >= 3 else ["frame"] * len(picks)
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 3.3 * len(picks)), squeeze=False)
    for row_axes, r, label in zip(axes, picks, labels):
        row_axes[0].imshow(images[r["frame"]].cpu().numpy())
        row_axes[0].set_title(f"real frame {r['frame']} ({label})", fontsize=9)
        row_axes[1].imshow(renders[r["frame"]])
        row_axes[1].set_title(f"render: PSNR {r['psnr_matched']:.1f} dB after exposure matching "
                              f"({r['psnr']:.1f} dB as shown), SSIM {r['ssim_matched']:.3f}", fontsize=9)
        for ax in row_axes:
            ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- the stage

def train(job, scene):
    """scene: Scene from stage 3. Returns Trained."""
    s, report = job.s, job.report
    images = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()) for p in scene.paths]).to(DEVICE)
    K = torch.tensor(scene.K, dtype=torch.float32, device=DEVICE)
    w2c = np.tile(np.eye(4), (len(scene.w2c), 1, 1))
    w2c[:, :3, :] = scene.w2c
    c2w = torch.tensor(np.linalg.inv(w2c), dtype=torch.float32, device=DEVICE)
    target_depth, depth_mask = (depth_targets(scene.depth, scene.depth_conf, scene.geom, scene.width, scene.height)
                                if s.depth_weight > 0 else (None, None))

    def on_step(step, gaussians):
        job.progress("train", step / s.train_steps, f"Building the 3D room: step {step:,} of {s.train_steps:,}")

    torch.cuda.reset_peak_memory_stats()
    with job.timer("train"):
        splats, pose_adjust, train_ids, test_ids, stats = train_splat(
            s, images, K, c2w, scene.points, scene.colors, target_depth, depth_mask, on_step)
    report.update(stats, train_steps=s.train_steps, train_peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2))
    with torch.no_grad():                    # streaks: the share of needle-shaped Gaussians, measured over all of them
        report["needle_share"] = round(needle_share(splats["scales"], s.needle_max_ratio), 4)

    with job.timer("evaluate"):
        def mean(rows, key):
            return float(np.mean([r[key] for r in rows]))

        train_rows, _ = evaluate(splats, images, K, c2w, train_ids[:: max(1, len(train_ids) // 10)], s.antialiased, pose_adjust)
        report.update(train_psnr=round(mean(train_rows, "psnr_matched"), 2), train_psnr_as_rendered=round(mean(train_rows, "psnr"), 2))
        print(f"Training views: PSNR {report['train_psnr']} dB (frames the model has seen)", flush=True)
        if len(test_ids):
            test_rows, test_renders = evaluate(splats, images, K, c2w, test_ids, s.antialiased)
            for row in test_rows:
                row["camera_refined"] = bool(scene.refined[row["frame"]])
            for name, rows in (("test_psnr_refined_cameras", [r for r in test_rows if r["camera_refined"]]),
                               ("test_psnr_unrefined_cameras", [r for r in test_rows if not r["camera_refined"]])):
                if rows:
                    report[name] = [round(mean(rows, "psnr_matched"), 2), len(rows)]
            report.update(test_psnr=round(mean(test_rows, "psnr_matched"), 2), test_ssim=round(mean(test_rows, "ssim_matched"), 4),
                          test_psnr_as_rendered=round(mean(test_rows, "psnr"), 2),
                          test_ssim_as_rendered=round(mean(test_rows, "ssim"), 4), test_rows=test_rows)
            print(f"Held-out views: PSNR {report['test_psnr']} dB, SSIM {report['test_ssim']} ({len(test_rows)} frames "
                  f"never trained on). Before matching each frame's exposure: {report['test_psnr_as_rendered']} dB.", flush=True)
            save_comparison(test_rows, test_renders, images, job.out / "heldout_views.jpg", "Held-out views: real frame vs render")
    return Trained(splats, pose_adjust, images, K, c2w)
