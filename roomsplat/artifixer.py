"""After NVIDIA ArtiFixer3D has run on a scan (see modal_app.py): turn its reconstruction into the same web files as
the normal tour, and draw the two side by side from viewpoints nobody photographed."""
import json

import matplotlib
import numpy as np
import torch
from PIL import Image

from .export import compress_splat, file_mb, write_splat_ply, write_viewer_settings
from .job import DEVICE
from .train import render

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_splat_ply(path):
    """A 3DGS .ply as the parameter tensors render() takes. Also returns whether the file is tagged as trained with
    the antialiasing filter."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        lines = header.decode("ascii").splitlines()
        names = [l.split()[2] for l in lines if l.startswith("property float")]
        count = next(int(l.split()[2]) for l in lines if l.startswith("element vertex"))
        table = torch.from_numpy(np.frombuffer(f.read(), dtype="<f4").reshape(count, len(names)).copy())
    column = {name: i for i, name in enumerate(names)}

    def columns(prefix):
        return table[:, [i for name, i in column.items() if name.startswith(prefix)]]

    rest = columns("f_rest_")                                                    # all R, then G, then B
    splats = {"means": table[:, [column["x"], column["y"], column["z"]]], "quats": columns("rot_"),
              "scales": columns("scale_"), "opacities": table[:, column["opacity"]],
              "sh0": columns("f_dc_")[:, None, :], "shN": rest.reshape(count, 3, -1).permute(0, 2, 1)}
    return {name: value.contiguous().to(DEVICE) for name, value in splats.items()}, "SplatRenderMode: mip" in header.decode("ascii")


@torch.no_grad()
def compare(out, views=4):
    """artifixer_comparison.jpg: for a few places along the tour path, the normal splat, the frame ArtiFixer
    repainted, and the ArtiFixer3D splat."""
    path = json.loads((out / "colmap" / "trajectory.json").read_text())
    K = torch.tensor([[path["fl_x"], 0, path["cx"]], [0, path["fl_y"], path["cy"]], [0, 0, 1]], dtype=torch.float32, device=DEVICE)
    repainted = sorted((out / "artifixer_frames").glob("*.png"))
    picks = np.linspace(0, len(path["frames"]) - 1, views + 2).round().astype(int)[1:-1]
    models = [read_splat_ply(out / "room.ply"), read_splat_ply(out / "room_artifixer.ply")]
    fig, axes = plt.subplots(views, 3, figsize=(16, 3.1 * views), squeeze=False)
    for row, i in zip(axes, picks):
        c2w = torch.tensor(path["frames"][i]["transform_matrix"], dtype=torch.float32, device=DEVICE) @ \
            torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], device=DEVICE))      # OpenGL camera axes -> OpenCV
        pictures = [render(splats, c2w[None], K[None], path["w"], path["h"], antialiased)[0][0].clamp(0, 1).cpu().numpy()
                    for splats, antialiased in models]
        middle = np.asarray(Image.open(repainted[i])) if len(repainted) == len(path["frames"]) else np.ones_like(pictures[0])
        for ax, picture, title in zip(row, [pictures[0], middle, pictures[1]],
                                      ["normal tour", "repainted by ArtiFixer", "ArtiFixer3D tour"]):
            ax.imshow(picture)
            ax.set_title(f"{title} (path frame {i})", fontsize=9)
            ax.axis("off")
    fig.suptitle("Viewpoints nobody photographed")
    fig.tight_layout()
    fig.savefig(out / "artifixer_comparison.jpg", dpi=110)
    plt.close(fig)


def finish(out, work, prune_opacity=0.05):
    """out: the scan's output folder, holding room.ply, room_artifixer.ply, colmap/ and metrics.json.
    Writes room_artifixer.sog, tour_artifixer.html and artifixer_comparison.jpg. Returns a few numbers."""
    work.mkdir(parents=True, exist_ok=True)
    splats, _ = read_splat_ply(out / "room_artifixer.ply")
    kept = write_splat_ply(splats, work / "web.ply", min_opacity=prune_opacity)
    start = json.loads((out / "metrics.json").read_text())["viewer_start"]
    settings = write_viewer_settings(work / "viewer_settings.json", start)
    compress_splat(work / "web.ply", [out / "room_artifixer.sog", out / "tour_artifixer.html"], settings)
    compare(out)
    return {"gaussians": len(splats["means"]), "gaussians_in_web_files": kept, "html_mb": file_mb(out / "tour_artifixer.html")}
