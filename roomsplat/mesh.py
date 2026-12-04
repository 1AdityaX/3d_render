"""Stage 6: a 3D model of the room. The splat is a cloud of soft blobs; fusing its rendered depth from every camera
gives a surface, saved as a .glb mesh and a top-down plan picture."""
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from skimage.measure import marching_cubes

from .export import file_mb, room_box
from .job import DEVICE
from .scene import FLOOR_PERCENTILE
from .train import render

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def depth_edges(depth, rel=0.05, grow=2):
    """Pixels of depth maps [S,H,W] that sit on a jump in depth, such as a table edge against the far wall. The
    splat blends the near and the far surface there, so its depth floats in between; fusing those pixels would
    grow a skirt round every object."""
    d = depth[:, None]
    span = F.max_pool2d(d, 2 * grow + 1, 1, grow) + F.max_pool2d(-d, 2 * grow + 1, 1, grow)   # max - min nearby
    return (span > rel * d)[:, 0]


def fuse_tsdf(depth, color, valid, K, w2c, lo, hi, voxel=0.02, trunc=None):
    """Fuse depth maps into a truncated signed distance volume (KinectFusion style), one frame at a time.
    depth [S,H,W] float, color [S,H,W,3] uint8, valid [S,H,W] bool (False where a pixel has no depth to trust: nothing
    rendered there, depth 0, a depth edge), K [3,3], w2c [S,3,4]; lo, hi: corners of the box to reconstruct; trunc
    defaults to 4 voxels. Runs on the device depth is on. Returns three volumes whose voxel [i,j,k] sits at
    lo + voxel * (i,j,k):
      tsdf   [X,Y,Z]    distance to the surface / trunc: +1 in open air, 0 on the surface, negative just behind it
      weight [X,Y,Z]    how many frames measured the voxel
      colour [X,Y,Z,4]  summed R, G, B and how many frames were summed (mean colour = colour[..., :3] / colour[..., 3:])
    """
    trunc = trunc or 4 * voxel
    dev = depth.device
    K, w2c, lo, hi = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (K, w2c, lo, hi))
    n = ((hi - lo) / voxel).ceil().long() + 1
    gx, gy, gz = (lo[a] + voxel * torch.arange(n[a], device=dev) for a in range(3))
    tsdf, weight, colour = torch.ones(*n, device=dev), torch.zeros(*n, device=dev), torch.zeros(*n, 4, device=dev)
    H, W = depth.shape[1:]
    for d, c, m, P in zip(depth, color, valid, w2c):
        # Every voxel centre in this camera's coordinates. A grid position is a sum of three 1-D axes, so broadcasting
        # builds the answer directly and no [X,Y,Z,3] array of positions is ever stored.
        x, y, z = (P[r, 0] * gx[:, None, None] + P[r, 1] * gy[:, None] + P[r, 2] * gz + P[r, 3] for r in range(3))
        zs = z.clamp(min=1e-6)
        u = (K[0, 0] * x / zs + K[0, 2]).floor().long()        # pixel i covers [i, i+1), which is how gsplat renders
        v = (K[1, 1] * y / zs + K[1, 2]).floor().long()
        ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        pix = torch.where(ok, v * W + u, 0)                    # nearest pixel, as an index into the flattened frame
        sdf = d.reshape(-1)[pix].float() - z                   # positive: the voxel is in front of what the pixel saw
        # A voxel more than trunc behind the surface is hidden from this camera, which therefore knows nothing about it.
        ok &= m.reshape(-1)[pix] & (sdf > -trunc)
        weight += ok
        tsdf = torch.where(ok, tsdf + ((sdf / trunc).clamp(max=1) - tsdf) / weight, tsdf)        # running mean
        # Colour only from frames in which the voxel is AT the surface. Seen from further in front, its pixel shows
        # whatever lies behind it (a far wall past a table edge), and that would tint the surface the wrong colour.
        near = ok & (sdf < trunc)
        rgb1 = F.pad(c.reshape(-1, 3).float(), (0, 1), value=1.0)                                # [H*W,4]: R, G, B, 1
        colour[near] += rgb1[pix[near]]
    return tsdf, weight, colour


def tsdf_to_mesh(tsdf, weight, colour, lo, voxel, glb_path, min_views=3, min_piece_m2=0.1):
    """Marching cubes on the fused volume -> coloured triangle mesh, written to glb_path. lo and voxel as given to
    fuse_tsdf. Returns the mesh in the scene's world coordinates with the photo's (sRGB) colours on its vertices."""
    seen = weight >= min_views
    for axis in range(3):
        # skimage meshes the cube whose HIGHEST corner is voxel [i,j,k] when mask[i,j,k] is set, and looks at no other
        # corner. A never-seen corner still holds the starting value +1 and would draw a false wall along the edge of
        # what was seen. And-ing every voxel with its lower neighbour along each axis demands all 8 corners.
        seen = seen & seen.roll(1, axis)
    # Vertices come back in voxel units; faces are wound so that their front side faces the open air (positive side).
    grid, faces, _, _ = marching_cubes(tsdf.cpu().numpy(), 0.0, mask=seen.cpu().numpy())
    # A vertex lies on the grid edge between a voxel in front of the surface and one behind it. Pool the colour sums
    # of the two: the one behind always has a colour, the one in front sometimes has none.
    a, b = np.floor(grid).astype(int), np.ceil(grid).astype(int)
    c = colour.cpu().numpy()
    c = c[a[:, 0], a[:, 1], a[:, 2]] + c[b[:, 0], b[:, 1], b[:, 2]]
    rgb = (c[:, :3] / np.maximum(c[:, 3:], 1)).round().astype(np.uint8)
    mesh = trimesh.Trimesh(grid * voxel + np.asarray(lo, dtype=np.float64), faces, vertex_colors=rgb, process=False)
    # Drop small floating pieces. Measured as surface area, so the threshold means the same at any voxel size.
    # Also drop triangles collapsed to a point (marching cubes makes them where the surface passes through a voxel
    # centre): they have no normal, and a vertex left with no normal makes the .glb invalid.
    piece = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    area = mesh.area_faces
    mesh.update_faces((np.bincount(piece, weights=area)[piece] >= min_piece_m2) & (area > 1e-12))
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        raise ValueError("the splat's depth maps did not fuse into any surface")

    # glTF is Y-up, the scene is Y-down: turn half a turn about Z, (x, y, z) -> (-x, -y, z). The SuperSplat viewer
    # turns the splat the same way, so the two line up. It is a rotation, not a mirror, so faces keep their winding.
    # glTF vertex colours are linear light and photos are sRGB: without converting, viewers show the room washed out.
    s = mesh.visual.vertex_colors[:, :3] / 255.0
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    # A mesh with no material gets glTF's default one, which is fully metallic and renders almost black.
    material = trimesh.visual.material.PBRMaterial(metallicFactor=0.0, roughnessFactor=1.0)
    glb = trimesh.Trimesh(mesh.vertices * [-1, -1, 1], mesh.faces, process=False,
                          visual=trimesh.visual.TextureVisuals(material=material))
    glb.visual.vertex_attributes["color"] = np.column_stack([linear * 255, np.full(len(s), 255)]).round().astype(np.uint8)
    glb.export(glb_path, include_normals=True)               # without normals, viewers shade every triangle flat
    return mesh


def plan_view(vertices, colors, floor_y, camera_y, path, cell=0.02, headroom=0.3):
    """Top-down picture of the room for a listing: looking straight down with the ceiling taken off.
    vertices [V,3] and colors [V,3 or 4] uint8 from the mesh, in the scene's world. Keeps everything from the floor
    up to `headroom` metres above the camera. cell: metres per picture element; use the mesh's voxel size.
    Returns the room's width (along x) and depth (along z) in metres, as printed on the picture."""
    y = vertices[:, 1]
    keep = (y > camera_y - headroom) & (y < floor_y + headroom)        # +Y is down: a smaller y is higher up
    order = np.flatnonzero(keep)[np.argsort(y[keep])]                  # highest first
    v, c = vertices[order], colors[order, :3]
    x0, z0 = v[:, 0].min(), v[:, 2].min()
    col, row = np.rint((v[:, 0] - x0) / cell).astype(int), np.rint((v[:, 2] - z0) / cell).astype(int)
    w, h = col.max() + 1, row.max() + 1
    image = np.full((h * w, 3), 255, np.uint8)                         # white = nothing was reconstructed there
    cells, top = np.unique(row * w + col, return_index=True)           # first entry of a cell = its highest point,
    image[cells] = c[top]                                              # which is what you see from above
    # Printed size: between the 1st and 99th percentile, so a few stray bits of mesh do not count as walls.
    width, depth = (float(np.subtract(*np.percentile(v[:, i], [99, 1]))) for i in (0, 2))
    fig, ax = plt.subplots(figsize=(8, 8 * (h * cell + 0.5) / (w * cell)))
    # x to the right and z up the page is the room seen from above, not its mirror image
    # (x cross z = -y = up, towards the viewer). The camera-path plot is laid out the same way.
    ax.imshow(image.reshape(h, w, 3), origin="lower", interpolation="nearest",
              extent=(x0 - cell / 2, x0 + (w - 0.5) * cell, z0 - cell / 2, z0 + (h - 0.5) * cell))
    ax.plot([x0, x0 + 1], [z0 - 0.15] * 2, color="black", lw=3, solid_capstyle="butt")      # scale bar: 1 metre
    ax.text(x0 + 0.5, z0 - 0.2, "1 m", ha="center", va="top")
    ax.set_title(f"{width:.2f} m x {depth:.2f} m")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return width, depth


# ---------------------------------------------------------------- the stage

def build_mesh(job, scene, trained):
    """Writes room.glb and floorplan.jpg into the output folder."""
    s, report = job.s, job.report
    glb, plan = job.out / "room.glb", job.out / "floorplan.jpg"
    with job.timer("mesh"):
        # Render colour and depth from every camera the splat was trained or tested on, then fuse the depth.
        rendered = []
        with torch.no_grad():
            for i in range(len(trained.c2w)):
                c2w = trained.c2w[i][None]
                if trained.pose_adjust is not None:                  # the camera where training left it
                    c2w = trained.pose_adjust(c2w, torch.tensor([i], device=DEVICE))
                out, alpha, _ = render(trained.splats, c2w, trained.K[None], scene.width, scene.height, s.antialiased,
                                       render_mode="RGB+ED")
                rendered.append((out[0, ..., 3].clone(), (out[0, ..., :3].clamp(0, 1) * 255).round().to(torch.uint8),
                                 alpha[0, ..., 0], torch.linalg.inv(c2w)[0, :3]))
            depth, color, alpha, w2c = (torch.stack(part) for part in zip(*rendered))
            del rendered
            usable = (alpha > 0.5) & (depth > 0) & ~depth_edges(depth)
            # The mesh has a box of its own (the room plus half a metre), so crop_margin_m does not change it.
            # A very large box (a long corridor, or stray points) gets coarser voxels, so that the volume stays
            # at about 25 million voxels or fewer and fits in GPU memory.
            box = room_box(scene.points, scene.centers, 0.5)
            voxel = max(s.mesh_voxel_m, float(np.prod(box[1] - box[0]) / 25e6) ** (1 / 3))
            volumes = fuse_tsdf(depth, color, usable, trained.K, w2c, *box, voxel=voxel)
        mesh = tsdf_to_mesh(*volumes, box[0], voxel, glb)
        floor_y = float(np.percentile(scene.points[:, 1], FLOOR_PERCENTILE))     # the same floor estimate align_scene uses
        plan_w, plan_d = plan_view(mesh.vertices, mesh.visual.vertex_colors, floor_y,
                                   float(np.median(scene.centers[:, 1])), plan, cell=voxel)
    report.update(mesh_vertices=len(mesh.vertices), mesh_faces=len(mesh.faces), mesh_mb=file_mb(glb),
                  mesh_voxel_m=round(voxel, 3), plan_size_m=[round(plan_w, 2), round(plan_d, 2)])
    print(f"Saved room.glb: {len(mesh.faces):,} triangles, {voxel * 100:.1f} cm voxels, {report['mesh_mb']} MB. "
          f"Plan view: about {plan_w:.2f} m x {plan_d:.2f} m.", flush=True)
