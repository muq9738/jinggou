"""Train oriented 3D Gaussians from a registered, undistorted COLMAP MVS workspace."""
import argparse
import json
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from scipy.spatial import cKDTree

# The native wheels can load different OpenMP runtimes. Only fusion imports
# pycolmap, and only the separate training process imports PyTorch.
torch = None
# Largest Gaussian axis as a fraction of the camera radius (~0.5m for a 50m orbit).
SCALE_CAP = 0.01


def load_torch():
    global torch
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"请安装带 CUDA 的 PyTorch 并检查 Windows 运行库 ({exc})") from exc
    return torch


def save_cameras(work):
    """Carry the undistorted cameras into training without loading SfM libraries there."""
    import pycolmap
    model = pycolmap.Reconstruction(work / "dataset" / "sparse")
    cameras = []
    for im in sorted(model.images.values(), key=lambda v: v.name):
        if not im.has_pose:
            continue
        cam = im.camera
        if cam.model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"Requires undistorted pinhole images: {im.name}")
        cameras.append(dict(name=PureWindowsPath(im.name).as_posix(), width=cam.width, height=cam.height,
                            K=cam.calibration_matrix().tolist(), R=im.cam_from_world().rotation.matrix().tolist(),
                            center=im.projection_center().tolist()))
    (work / "training-cameras.json").write_text(
        json.dumps(cameras, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return len(cameras)


def read_map(path, width, height, channels):
    """COLMAP dense arrays use a width&height&channels& header and planar float data.

    Accepts either full camera dimensions or proportionally downscaled PatchMatch maps.
    """
    with path.open("rb") as f:
        fields = []
        for _ in range(3):
            field = bytearray()
            while True:
                byte = f.read(1)
                if byte == b"&":
                    break
                if not byte or not byte.isdigit() or len(field) >= 10:
                    raise ValueError(f"Invalid COLMAP header: {path}")
                field.extend(byte)
            fields.append(int(field))
        dw, dh, dc = fields
        offset = f.tell()
        size = f.seek(0, 2)
        if (dc != channels or dw < 1 or dh < 1 or dw > width or dh > height
                or abs(dw * height - dh * width) > max(width, height)
                or size != offset + 4 * dw * dh * channels):
            raise ValueError(f"COLMAP size mismatch: {path}, found {fields}, expected <= {width}x{height}x{channels}")
        f.seek(offset)
        raw = np.fromfile(f, dtype="<f4")
    return raw.reshape(channels, dh, dw).transpose(1, 2, 0)


@dataclass(eq=False)
class Photo:
    path: Path
    width: int
    height: int
    K: np.ndarray
    R: np.ndarray
    center: np.ndarray
    stride: int
    target: np.ndarray | None = None

    def matrix(self):
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = self.R
        view[:3, 3] = -self.R @ self.center
        return view

    def load_rgb(self):
        with Image.open(self.path) as image:
            return np.array(image.convert("RGB").resize((self.width, self.height), Image.Resampling.LANCZOS))


def photo(dataset, im, resolution):
    w0, h0 = im["width"], im["height"]
    scale = min(1., resolution / max(w0, h0))
    w, h = max(1, round(w0 * scale)), max(1, round(h0 * scale))
    K = np.diag([w / w0, h / h0, 1.]) @ np.asarray(im["K"], dtype=float)
    stride = math.ceil(max(w, h) / 720)
    name = PureWindowsPath(im["name"])
    if name.anchor or ".." in name.parts or not name.name:
        raise ValueError("Expected relative COLMAP image names")
    view = Photo(dataset / "images" / name.as_posix(), w, h, K, np.asarray(im["R"], dtype=float),
                 np.asarray(im["center"], dtype=float), stride)
    if (view.center.shape != (3,) or view.R.shape != (3, 3) or K.shape != (3, 3)
            or not np.isfinite(view.center).all() or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(view.R.T @ view.R, np.eye(3), atol=1e-6)):
        raise ValueError(f"Invalid camera: {name}")
    with Image.open(view.path) as image:
        if image.size != (w0, h0):
            raise ValueError(f"Photo dimensions differ from camera: {name}")
    depth, normal = [dataset / "stereo" / folder / (name.as_posix() + ".geometric.bin")
                     for folder in ("depth_maps", "normal_maps")]
    if not depth.is_file() or not normal.is_file():
        return view
    # The resized image uses half-pixel centres. Sample the nearest original
    # surface, never a weighted average across a foreground/background edge.
    z_map = read_map(depth, w0, h0, 1)
    n_map = read_map(normal, w0, h0, 3)
    dh, dw = z_map.shape[:2]
    if n_map.shape[:2] != (dh, dw):
        raise ValueError(f"COLMAP depth/normal size mismatch: {name}")
    ix = np.floor((np.arange(stride // 2, w, stride) + .5) * dw / w).clip(0, dw - 1).astype(int)
    iy = np.floor((np.arange(stride // 2, h, stride) + .5) * dh / h).clip(0, dh - 1).astype(int)
    ids = np.ix_(iy, ix)
    z = z_map[ids][..., 0]
    n = n_map[ids]
    length = np.linalg.norm(n, axis=-1)
    valid = np.isfinite(z) & (z > 0) & np.isfinite(length) & (length > .5) & (length < 1.5)
    z[~valid] = 0
    n[~valid] = 0
    n /= np.where(valid, length, 1.)[..., None]
    view.target = np.dstack((z, n))
    return view


def witnesses(world, normal, other):
    q = (world - other.center) @ other.R.T
    uv = q[:, :2] / q[:, 2:].clip(min=1e-6) * other.K.diagonal()[:2] + other.K[:2, 2]
    # Nearest sampled grid point with bounds checked before indexing.
    t = other.stride
    u, v = ((uv - (t // 2 + .5)) / t + .5).T
    h, w = other.target.shape[:2]
    k = np.flatnonzero((q[:, 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    obs = other.target[v[k].astype(int), u[k].astype(int)]
    dz = obs[:, 0] - q[k, 2]
    dot = np.sum(normal[k] * (obs[:, 1:] @ other.R), axis=1)
    match = (np.abs(dz) <= .01 * q[k, 2]) & (np.abs(dot) >= .8)
    # Nearby occluders are neutral. Further observations contradict free space.
    return k[match], k[dz > .02 * q[k, 2]]


def consistent(view, neighbors):
    """Reproject the geometric map to distinct stations before using it as a target."""
    z = view.target[..., 0]
    y, x = np.nonzero(z > 0)
    source = view.target[y, x]
    s = view.stride
    uv = np.stack((x, y), axis=1) * s + s // 2 + .5
    xy = (uv - view.K[:2, 2]) / view.K.diagonal()[:2]
    world = (np.column_stack((xy, np.ones(len(y)))) * source[:, :1]) @ view.R + view.center
    normal = source[:, 1:] @ view.R
    support = np.zeros(len(x), dtype=np.int16)
    conflict = np.zeros_like(support)
    ray = world - view.center
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    baseline = np.zeros(len(x), bool)
    if len(neighbors) > 6:
        # On an oblique flight, the nearest cameras may face away. Rank by
        # measured common surfaces on a small sample before full reprojection.
        sample = slice(None, None, max(1, len(x) // 512))
        neighbors = sorted(neighbors, reverse=True, key=lambda p:
                           len(witnesses(world[sample], normal[sample], p)[0]))[:6]
    for other in neighbors:
        j, bad = witnesses(world, normal, other)
        support[j] += 1
        conflict[bad] += 1
        r = world[j] - other.center
        cosine = np.einsum("ij,ij->i", ray[j], r) / np.linalg.norm(r, axis=1)
        baseline[j] |= np.abs(cosine) < math.cos(math.radians(1.5))
    mask = np.zeros(z.shape, bool)
    # The reference station plus two other independent depth observations.
    mask[y, x] = (support >= 2) & (support > conflict) & baseline
    return mask


def stations(views):
    """Exclude repeated exposures at one centre from geometric voting."""
    distinct = []
    for v in views:
        if all(np.linalg.norm(v.center - p.center) > 1e-5 for p in distinct):
            distinct.append(v)
    return distinct


def prepare_targets(photos):
    # Compute all masks before modifying any source, independent of iteration order.
    valid = [v for v in photos if v.target is not None]
    unique = stations(v for v in valid if np.any(v.target[..., 0] > 0))
    masks = []
    for view in valid:
        others = [v for v in unique if np.linalg.norm(view.center - v.center) > 1e-5]
        masks.append(consistent(view, others))
    verified = stations(v for v, m in zip(valid, masks) if m.any())
    if len(verified) < 3:
        raise ValueError("至少需要三张有跨视角深度和法向支持的照片，请检查 COLMAP 几何图与相机配准")
    for view, mask in zip(valid, masks):
        view.target[~mask] = 0
    return {"photos": len(photos), "missingGeometry": len(photos) - len(valid),
            "verifiedViews": len(verified), "verifiedPixels": sum(int(m.sum()) for m in masks)}


def load_init(path, degree):
    v = PlyData.read(path)["vertex"].data
    if not len(v):
        raise ValueError("Empty MVS initialization")

    def columns(names):
        a = np.column_stack([v[key] for key in names]).astype(np.float32, copy=False)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite input splats")
        return a

    q = columns(f"rot_{i}" for i in range(4))
    length = np.linalg.norm(q, axis=1, keepdims=True)
    if (length < 1e-6).any():
        raise ValueError("Invalid initial quaternion")
    dc = columns(f"f_dc_{i}" for i in range(3))
    rest = np.zeros((len(v), (degree + 1) ** 2 - 1, 3), np.float32)
    if rest.size and "f_rest_0" in v.dtype.names:
        rest = columns(f"f_rest_{i}" for i in range(rest.shape[1] * 3)).reshape(len(v), 3, -1).transpose(0, 2, 1)
    return dict(xyz=columns("xyz"), rotation=q / length, scale=columns(f"scale_{i}" for i in range(3)),
                opacity=columns(["opacity"])[:, 0], dc=dc[:, None], rest=rest)


def write_ply(path, xyz, rotation, scale, opacity, sh):
    # gsplat stores [N, harmonic, RGB]. 3DGS PLY and the SPZ exporter
    # expect all higher-order terms for red, then green, then blue.
    n = len(xyz)
    values = {"": (xyz, "xyz"), "f_dc": (sh[:, 0], None),
              "f_rest": (sh[:, 1:].transpose(0, 2, 1).reshape(n, -1), None),
              "opacity": (opacity[:, None], ["opacity"]), "scale": (scale, None), "rot": (rotation, None)}
    attrs = {}
    for prefix, (a, keys) in values.items():
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite output {prefix or 'position'}")
        for i in range(a.shape[1]):
            attrs[keys[i] if keys else f"{prefix}_{i}"] = a[:, i]
    v = np.empty(n, dtype=[(key, "<f4") for key in attrs])
    for name, x in attrs.items():
        v[name] = x
    PlyData([PlyElement.describe(v, "vertex")], byte_order="<").write(path)


def axes(q):
    """World direction of the local short axis for unit WXYZ quaternions."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x.square() + y.square())), -1)


def _geom_K(K, stride):
    """Exact intrinsics for a strided geometry grid whose pixel j matches j*stride + stride//2 + 0.5."""
    out = K.clone() if torch is not None and isinstance(K, torch.Tensor) else np.array(K, dtype=np.float32, copy=True)
    if stride == 1:
        return out
    shift = stride // 2 + .5
    out[0, 0] = out[0, 0] / stride
    out[1, 1] = out[1, 1] / stride
    out[0, 2] = (out[0, 2] - shift) / stride + .5
    out[1, 2] = (out[1, 2] - shift) / stride + .5
    return out


def render_rgb(gs, params, viewmat, K, width, height, degree):
    xyz, rot, log_scale, logits, sh = params
    coeffs = sh[:, :(degree + 1) ** 2]
    image, alpha, _ = gs.rasterization(
        means=xyz, quats=rot, scales=log_scale.exp(), opacities=logits.sigmoid(),
        colors=coeffs, viewmats=viewmat[None], Ks=K[None], width=width, height=height,
        packed=True, sh_degree=degree, render_mode="RGB", rasterize_mode="antialiased")
    return image[0], alpha[0, ..., 0]


def render_geometry(gs, params, viewmat, K_geom, width, height):
    xyz, rot, log_scale, logits, _ = params
    R = viewmat[:3, :3]
    camera = xyz @ R.T + viewmat[:3, 3]
    normal = axes(rot) @ R.T
    normal = torch.where((normal * camera).sum(-1, keepdim=True) > 0, -normal, normal)
    # PGSR unbiased linear plane distance d_i = -(p_c . n_c) > 0. Detach normal
    # here so depth residuals shift positions without applying a camera-distance
    # lever-arm torque onto rotations; normal loss dn optimizes rotations cleanly.
    plane_d = (-(normal.detach() * camera).sum(-1, keepdim=True)).clamp_min(.01)
    log_z = camera[:, 2:3].clamp_min(.01).log()
    features = torch.cat((plane_d, log_z, log_z.square(), normal), dim=-1)
    image, alpha, _ = gs.rasterization(
        means=xyz, quats=rot, scales=log_scale.exp(), opacities=logits.sigmoid(),
        colors=features, viewmats=viewmat[None], Ks=K_geom[None], width=width, height=height,
        packed=True, sh_degree=None, render_mode="RGB", rasterize_mode="antialiased")
    return image[0], alpha[0, ..., 0]


def _grid_rays(h, w, stride, K, device, dtype):
    if K is None:
        rays = torch.zeros((h, w, 3), device=device, dtype=dtype)
        rays[..., 2] = 1.
        return rays
    u = (torch.arange(stride // 2, stride // 2 + w * stride, stride, device=device, dtype=dtype) + .5)
    v = (torch.arange(stride // 2, stride // 2 + h * stride, stride, device=device, dtype=dtype) + .5)
    yy, xx = torch.meshgrid(v, u, indexing="ij")
    fx = K[0, 0].clamp_min(1e-6)
    fy = K[1, 1].clamp_min(1e-6)
    return torch.stack(((xx - K[0, 2]) / fx, (yy - K[1, 2]) / fy, torch.ones_like(xx)), dim=-1)


def geometry(image, alpha, target, stride=1, K=None, rays=None):
    if stride > 1 and image.shape[0] != target.shape[0]:
        sl = slice(stride // 2, None, stride)
        a = alpha[sl, sl]
        raw = image[sl, sl]
    else:
        a = alpha
        raw = image
    if raw.shape[-1] == 9:
        raw = raw[..., 3:]
    moments = raw / a.clamp_min(1e-4)[..., None]
    ref = target[..., 0]
    plane_d = moments[..., 0]
    mean_z = moments[..., 1]
    variance = (moments[..., 2] - mean_z.square()).clamp_min(0)
    alignment = moments[..., 3:]
    n_unit = torch.nn.functional.normalize(alignment, dim=-1)
    if rays is None:
        rays = _grid_rays(ref.shape[0], ref.shape[1], stride, K, image.device, image.dtype)
    # Convert unbiased linear plane distance D_plane into ray-plane axial
    # intersection depth D(p) = D_plane / (-N_raw(p) . K^-1 p_tilde). Using the
    # unnormalized blended normal cancels ||N_raw|| normal-noise shrinkage identically.
    cos_inc = -(alignment.detach() * rays).sum(-1)
    depth = plane_d.clamp_min(.01) / cos_inc.clamp_min(.1)
    error = depth.log() - ref.clamp_min(.01).log()
    # Reject genuine multi-layer silhouettes (e.g. roof over ground) via
    # lever-arm-free log_z variance, without penalizing variance on oblique walls.
    opaque = (ref > 0) & (a.detach() >= .35)
    thin = opaque & (cos_inc > .12) & (variance.detach() < .025 ** 2)
    keep = thin & (error.detach().abs() < .04)
    normal_keep = keep & (alignment.detach().norm(dim=-1) > .8)
    dot = (n_unit * target[..., 1:]).sum(-1)
    # Smooth absolute relative depth residual without oblique variance tearing.
    dz = ((error.square() + .002 ** 2).sqrt() - .002) * keep
    dn = (1 - dot.abs().clamp_max(1)) * normal_keep
    counts = torch.stack((opaque.sum(), thin.sum(), keep.sum(), normal_keep.sum()))
    return dz.sum() / counts[2].clamp_min(1), dn.sum() / counts[3].clamp_min(1), counts


def make_gauss_ssim(device):
    """Full-resolution separable 11x11 Gaussian SSIM + L1 (Kerbl et al. 3DGS)."""
    coords = torch.arange(11, device=device, dtype=torch.float32) - 5.0
    g1 = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g1 = g1 / g1.sum()
    w_h = g1.view(1, 1, 1, 11).expand(3, 1, 1, 11).contiguous()
    w_v = g1.view(1, 1, 11, 1).expand(3, 1, 11, 1).contiguous()

    def blur(x):
        return torch.nn.functional.conv2d(
            torch.nn.functional.conv2d(x, w_h, padding=(0, 5), groups=3),
            w_v, padding=(5, 0), groups=3,
        )

    def loss_fn(pred, gt):
        l1 = (pred - gt).abs().mean()
        x = pred.permute(2, 0, 1).unsqueeze(0)
        y = gt.permute(2, 0, 1).unsqueeze(0)
        mx, my = blur(x), blur(y)
        vx = (blur(x * x) - mx * mx).clamp_min(0.0)
        vy = (blur(y * y) - my * my).clamp_min(0.0)
        vxy = blur(x * y) - mx * my
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim = ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        return 0.8 * l1 + 0.2 * (1.0 - ssim.mean())

    return loss_fn


def appearance(image, rgb):
    # Local structure term at half size to cap SSIM backward memory.
    pool = torch.nn.functional.avg_pool2d
    x = pool(image.permute(2, 0, 1), 2)
    y = pool(rgb.permute(2, 0, 1), 2)
    stats = pool(torch.cat((x, y, x * x, y * y, x * y), dim=0),
                 kernel_size=5, stride=1, padding=2, count_include_pad=False)
    mx, my, xx, yy, xy = stats.chunk(5, dim=0)
    ss = (2 * mx * my + .01 ** 2) / (mx.square() + my.square() + .01 ** 2)
    cs = (2 * (xy - mx * my) + .03 ** 2) / ((xx - mx.square()) + (yy - my.square()) + .03 ** 2)
    return .8 * (image - rgb).abs().mean() + .2 * (1 - (ss * cs).mean())


class Discs:
    """Fused surfel topology with bounded centre drift and a persistent local normal."""
    def __init__(self, initial, device):
        a = {k: torch.as_tensor(v, device=device) for k, v in initial.items()}
        self.xyz = a["xyz"]
        self.n0 = axes(a["rotation"])
        self.scale0 = a["scale"]
        self.radius = self.scale0[:, :2].amin(1, keepdim=True).exp()
        self.offset = torch.zeros_like(self.xyz, requires_grad=True)
        self.size = torch.zeros_like(self.scale0, requires_grad=True)
        self.rot = a["rotation"].requires_grad_()
        self.logits = a["opacity"].requires_grad_()
        self.dc = a["dc"].requires_grad_()
        self.rest = a["rest"].requires_grad_()
        self.groups = [{"params": [p], "lr": lr} for p, lr in (
            (self.offset, .008), (self.size, .004), (self.rot, .0008),
            (self.logits, .02), (self.dc, .005), (self.rest, .0004)) if p.numel()]

    def values(self):
        q = torch.nn.functional.normalize(self.rot, dim=1)
        d = self.offset.tanh()
        perpendicular = (d * self.n0).sum(-1, keepdim=True) * self.n0
        # Let colours and tangent footprints move more freely than surface position.
        xyz = self.xyz + self.radius * (.6 * (d - perpendicular) + .15 * perpendicular)
        scale = self.scale0 + self.size.tanh()
        thickness = torch.minimum(scale[:, 2:], scale[:, :2].amin(1, keepdim=True) + math.log(.45))
        return xyz, q, torch.cat((scale[:, :2], thickness), 1), self.logits, torch.cat((self.dc, self.rest), 1)

    def regularizer(self, q):
        tilt = 1 - (axes(q) * self.n0).sum(-1).abs().clamp_max(1)
        return .012 * tilt.mean() + .002 * self.offset.square().mean() + .0003 * self.size.square().mean()


def _train_adaptive(work, steps, resolution, degree, gs, device, photos, cameras, report, initial, max_splats):
    """Adaptive AbsGS (DefaultStrategy, absgrad=True) + 11x11 Gaussian SSIM + PGSR plane depth."""
    F = torch.nn.functional
    cap_max = max(int(max_splats or len(initial["xyz"])), 1000)
    init_xyz_full = initial["xyz"].copy()
    n_init = len(init_xyz_full)
    seed_cap = min(n_init, max(cap_max * 4 // 10, 150_000))
    if n_init > seed_cap:
        idx = np.linspace(0, n_init - 1, seed_cap, dtype=np.int64)
        initial = {k: v[idx].copy() for k, v in initial.items()}
        initial["scale"][:, :2] += 0.5 * math.log(n_init / seed_cap)

    cam_centers = np.stack([p.center for p in photos])
    scene_center = np.median(cam_centers, axis=0)
    scene_scale = max(float(np.percentile(np.linalg.norm(cam_centers - scene_center, axis=1), 90)), 1.0)
    max_scale_log = math.log(scene_scale * SCALE_CAP)

    param_dict = {
        "means": torch.nn.Parameter(torch.as_tensor(initial["xyz"], device=device)),
        "scales": torch.nn.Parameter(torch.as_tensor(initial["scale"], device=device).clamp(-9.0, max_scale_log)),
        "quats": torch.nn.Parameter(torch.as_tensor(initial["rotation"], device=device)),
        "opacities": torch.nn.Parameter(torch.full((len(initial["xyz"]),), 0.2, dtype=torch.float32, device=device)),
        "sh0": torch.nn.Parameter(torch.as_tensor(initial["dc"], device=device)),
    }
    if initial["rest"].shape[1] > 0:
        param_dict["shN"] = torch.nn.Parameter(torch.as_tensor(initial["rest"], device=device))
    params = torch.nn.ParameterDict(param_dict)
    del initial

    optimizers = {
        "means": torch.optim.Adam([{"params": params["means"], "lr": 1.6e-4 * scene_scale}], eps=1e-15),
        "scales": torch.optim.Adam([{"params": params["scales"], "lr": 5e-3}], eps=1e-15),
        "quats": torch.optim.Adam([{"params": params["quats"], "lr": 1e-3}], eps=1e-15),
        "opacities": torch.optim.Adam([{"params": params["opacities"], "lr": 5e-2}], eps=1e-15),
        "sh0": torch.optim.Adam([{"params": params["sh0"], "lr": 2.5e-3}], eps=1e-15),
    }
    if "shN" in params:
        optimizers["shN"] = torch.optim.Adam([{"params": params["shN"], "lr": 2.5e-3 / 20.0}], eps=1e-15)
    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / steps))

    use_exposure = len(photos) >= 5
    exp_log_gain = torch.zeros((len(photos), 3), device=device, requires_grad=use_exposure)
    exp_bias = torch.zeros((len(photos), 3), device=device, requires_grad=use_exposure)
    exp_opt = torch.optim.Adam([exp_log_gain, exp_bias], lr=5e-3) if use_exposure else None

    strategy = gs.strategy.DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0006,
        grow_scale3d=0.01,
        prune_scale3d=0.08,
        refine_start_iter=300,
        refine_stop_iter=int(steps * 0.72),
        # Global opacity resets scatter converged surfaces; random backgrounds handle floaters.
        reset_every=steps + 1,
        refine_every=150,
        absgrad=True,
        revised_opacity=False,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)
    ssim_l1 = make_gauss_ssim(device)

    per = max(p.width * p.height * 3 for p in photos)
    gpu_rgb_cache = device.type == "cuda" and len(photos) * per <= (512 << 20)
    rgb_tensors = [None] * len(photos) if gpu_rgb_cache else None
    cached = lru_cache(maxsize=max(1, (512 << 20) // per))(Photo.load_rgb) if not gpu_rgb_cache else None
    mats = [torch.as_tensor(v.matrix(), device=device) for v in photos]
    Ks = [torch.as_tensor(v.K, dtype=torch.float32, device=device) for v in photos]
    target_bytes = sum(v.target.nbytes for v in photos if v.target is not None)
    gpu_target_cache = device.type == "cuda" and target_bytes <= (512 << 20)
    geom_cache = []
    for v, K_t in zip(photos, Ks):
        if v.target is None:
            geom_cache.append(None)
        else:
            gh, gw = v.target.shape[:2]
            Kg = _geom_K(K_t, v.stride)
            rays = _grid_rays(gh, gw, v.stride, K_t, device, torch.float32)
            gt_t = torch.as_tensor(v.target, device=device) if gpu_target_cache else None
            geom_cache.append((gw, gh, Kg, rays, gt_t))

    # Cap active SH bands on sparse (<80) photo sets to avoid oblique SH explosion
    # while keeping full `degree` columns in the exported PLY/SPZ schema.
    max_active_sh = min(degree, 1) if len(photos) < 80 else degree
    geom_every = 2
    geom_ticks = 0
    rng = np.random.default_rng()
    order = []
    counts = torch.zeros((len(photos), 6), dtype=torch.int64, device=device)
    totals = torch.zeros(3, device=device)

    for step in range(steps):
        if not order:
            order = rng.permutation(len(photos)).tolist()
        idx = order.pop()
        view = photos[idx]
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        if exp_opt is not None:
            exp_opt.zero_grad(set_to_none=True)

        if gpu_rgb_cache:
            t_u8 = rgb_tensors[idx]
            if t_u8 is None:
                t_u8 = torch.as_tensor(view.load_rgb(), device=device)
                rgb_tensors[idx] = t_u8
            rgb = t_u8.float().mul_(1. / 255.)
        else:
            rgb = torch.as_tensor(cached(view), device=device).float() / 255.
        mat = mats[idx]
        K = Ks[idx]

        active_sh = min(max_active_sh, step // max(1, steps // (2 * max(max_active_sh, 1) + 1)))
        sh = torch.cat((params["sh0"], params["shN"]), dim=1) if "shN" in params else params["sh0"]
        q = F.normalize(params["quats"], dim=-1)
        scales_log = params["scales"].clamp(-9.0, max_scale_log)
        scales_exp = scales_log.exp()
        op_clamped = params["opacities"].clamp(-10.0, 10.0)
        opacities_sig = op_clamped.sigmoid()

        colors_in = sh[:, :(active_sh + 1) ** 2]
        renders, _, info = gs.rasterization(
            means=params["means"], quats=q, scales=scales_exp, opacities=opacities_sig,
            colors=colors_in, viewmats=mat[None], Ks=K[None], width=view.width, height=view.height,
            packed=True, absgrad=True, sh_degree=active_sh, render_mode="RGB", rasterize_mode="antialiased",
            # Opaque photos vs random backdrop: low-alpha haze can no longer fake dark pixels.
            backgrounds=torch.rand((1, 3), device=device),
        )
        strategy.step_pre_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info)

        pred_rgb = renders[0]
        exp_reg = 0.0
        if use_exposure:
            gain = exp_log_gain[idx].clamp(-.6, .6).exp()
            bias = exp_bias[idx].clamp(-.15, .15)
            pred_rgb = pred_rgb * gain + bias
            exp_reg = (.05 * (exp_log_gain.mean(0).square().sum() + exp_bias.mean(0).square().sum())
                       + .005 * (exp_log_gain.square().mean() + exp_bias.square().mean()))

        color_loss = ssim_l1(pred_rgb, rgb)
        sc_sorted = scales_exp.sort(dim=-1).values
        flat_reg = .002 * sc_sorted[:, 0].mean()
        needle_reg = .001 * F.relu(sc_sorted[:, 2] / sc_sorted[:, 1].clamp_min(1e-5) - 6.0).mean()
        loss = color_loss + exp_reg + flat_reg + needle_reg
        totals[0] += color_loss.detach()

        ginfo = geom_cache[idx]
        if ginfo is not None:
            run_geom = (geom_ticks % geom_every == 0)
            geom_ticks += 1
            if run_geom:
                gw, gh, Kg, rays, gt_t = ginfo
                gt = gt_t if gt_t is not None else torch.as_tensor(view.target, device=device)
                geom_params = (params["means"], q, scales_log, op_clamped, sh)
                geom_img, geom_alpha = render_geometry(gs, geom_params, mat, Kg, gw, gh)
                dz, dn, used = geometry(geom_img, geom_alpha, gt, 1, rays=rays)
                solid = gt[..., 0] > 0
                da = ((1. - geom_alpha).clamp_min(0.).square() * solid).sum() / solid.sum().clamp_min(1)
                w_z = .25 * (.25 ** (step / steps))
                loss = loss + w_z * dz + .025 * dn + .05 * da
                counts[idx, :4] += used
                counts[idx, 4:] += used[2:] > 0
                totals[1:] += torch.stack((dz.detach(), dn.detach()))

        loss.backward()
        for opt in optimizers.values():
            opt.step()
        if exp_opt is not None:
            exp_opt.step()
        means_sched.step()

        if len(params["means"]) < cap_max:
            strategy.step_post_backward(params=params, optimizers=optimizers, state=strat_state, step=step, info=info, packed=True)
        with torch.no_grad():
            params["opacities"].clamp_(-10.0, 10.0)
            # Project in place so the strategy's split/prune sees the capped scale too.
            params["scales"].clamp_(-9.0, max_scale_log)

        if (step + 1) % 25 == 0 or step + 1 in (1, steps):
            if not torch.isfinite(totals).all().item():
                raise ValueError(f"Nonfinite photometric or geometric loss at step {step+1}")
            print(f"train {step+1}", flush=True)

    by_view = counts.cpu().numpy()
    opaque, thin, z_hits, n_hits, z_updates, n_updates = map(int, by_view.sum(axis=0))
    supervised = len(stations(v for v, c in zip(photos, by_view) if c[5] > 0))
    if supervised < 3:
        raise ValueError(f"实际通过深度与法向监督的相机仅 {supervised} 张，请检查融合点云、透明度和相机坐标")

    with torch.no_grad():
        xyz = params["means"].detach().cpu().numpy()
        q_out = F.normalize(params["quats"].detach(), dim=-1).cpu().numpy()
        sc_log = params["scales"].detach().clamp(-9.0, max_scale_log).cpu().numpy()
        op_logit = params["opacities"].detach().clamp(-10.0, 10.0).cpu().numpy()
        sh_out = (torch.cat((params["sh0"].detach(), params["shN"].detach()), dim=1)
                  if "shN" in params else params["sh0"].detach()).cpu().numpy()
        gains = exp_log_gain.clamp(-.6, .6).exp().cpu().numpy()

    sc_exp = np.exp(sc_log)
    sc_sorted = np.sort(sc_exp, axis=1)
    op_sig = 1.0 / (1.0 + np.exp(-op_logit))
    finite = (np.isfinite(xyz).all(1) & np.isfinite(q_out).all(1) & np.isfinite(sc_log).all(1)
              & np.isfinite(op_logit) & np.isfinite(sh_out.reshape(len(xyz), -1)).all(1))
    keep = (finite & (op_sig > 0.02)
            & (sc_sorted[:, 2] / np.maximum(sc_sorted[:, 1], 1e-6) < 25.0))
    # Trim far sky/horizon floaters (> max(2.2m, 10% scene_scale) from verified MVS)
    # while preserving all filled roof/wall/awning holes.
    if keep.any() and len(init_xyz_full):
        max_drift = max(2.2, scene_scale * 0.10)
        dist = cKDTree(init_xyz_full).query(xyz[keep], workers=4)[0]
        keep_idx = np.flatnonzero(keep)[dist <= max_drift]
    else:
        keep_idx = np.flatnonzero(keep)
    if len(keep_idx) > cap_max:
        importance = op_sig[keep_idx] * (sc_sorted[keep_idx, 1] * sc_sorted[keep_idx, 2])
        top = np.argpartition(importance, -cap_max)[-cap_max:]
        keep_idx = keep_idx[top]
    if not len(keep_idx):
        raise ValueError("自适应剪枝后没有剩余有效高斯")

    write_ply(work / "model.ply", xyz[keep_idx], q_out[keep_idx], sc_log[keep_idx],
              op_logit[keep_idx], sh_out[keep_idx])
    logs = totals.cpu().tolist()
    cuda = device.type == "cuda"
    report.update(steps=steps, resolution=resolution, shDegree=degree, activeShDegree=max_active_sh,
                  splats=len(keep_idx), strategy="absgs-default", fullResSSIM=True,
                  randomBackground=True, opacityReset=False, maxScale=math.exp(max_scale_log),
                  unbiasedPlaneDepth=True, exposureCompensation=use_exposure,
                  exposureGainRange=[float(gains.min()), float(gains.max())] if use_exposure else [1., 1.],
                  depthUpdates=z_updates, normalUpdates=n_updates, supervisedViews=supervised,
                  opaqueSamples=opaque, mixedSamples=opaque - thin, depthSamples=z_hits, normalSamples=n_hits,
                  appearanceLoss=logs[0] / steps, depthLoss=logs[1] / max(z_updates, 1),
                  normalLoss=logs[2] / max(n_updates, 1),
                  device=torch.cuda.get_device_name(device) if cuda else str(device),
                  gsplatVersion=gs.__version__, torchVersion=torch.__version__,
                  peakAllocatedBytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                  supervision=[dict(photo=i["name"], depthUpdates=int(c[4]), normalUpdates=int(c[5]))
                               for i, c in zip(cameras, by_view)])
    (work / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                                        encoding="utf-8")
    return report


def train(work, steps, resolution, degree, gs, device, max_splats=None):
    dataset = work / "dataset"
    cameras = json.loads((work / "training-cameras.json").read_text(encoding="utf-8"))
    photos = [photo(dataset, im, resolution) for im in cameras]
    report = prepare_targets(photos)
    initial = load_init(dataset / "init.ply", degree)
    if device.type == "cuda" and steps >= 400 and hasattr(gs, "strategy"):
        return _train_adaptive(work, steps, resolution, degree, gs, device, photos, cameras, report, initial, max_splats)
    splats = Discs(initial, device)
    del initial
    use_exposure = len(photos) >= 5
    exp_log_gain = torch.zeros((len(photos), 3), device=device, requires_grad=use_exposure)
    exp_bias = torch.zeros((len(photos), 3), device=device, requires_grad=use_exposure)
    groups = list(splats.groups)
    if use_exposure:
        groups.append({"params": [exp_log_gain, exp_bias], "lr": .005})
    if device.type == "cuda":
        optimizer = torch.optim.Adam(groups, eps=1e-12, fused=True)
    else:
        optimizer = torch.optim.Adam(groups, eps=1e-12, foreach=False)
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.1 ** (1 / steps))
    # Pre-stage camera matrices, geometry targets/rays, and (within a 512 MiB
    # VRAM budget) decoded uint8 RGB frames on GPU to eliminate per-step PCIe copies.
    per = max(p.width * p.height * 3 for p in photos)
    gpu_rgb_cache = device.type == "cuda" and len(photos) * per <= (512 << 20)
    rgb_tensors = [None] * len(photos) if gpu_rgb_cache else None
    cached = lru_cache(maxsize=max(1, (512 << 20) // per))(Photo.load_rgb) if not gpu_rgb_cache else None
    mats = [torch.as_tensor(v.matrix(), device=device) for v in photos]
    Ks = [torch.as_tensor(v.K, dtype=torch.float32, device=device) for v in photos]
    target_bytes = sum(v.target.nbytes for v in photos if v.target is not None)
    gpu_target_cache = device.type == "cuda" and target_bytes <= (512 << 20)
    geom_cache = []
    for v, K_t in zip(photos, Ks):
        if v.target is None:
            geom_cache.append(None)
        else:
            gh, gw = v.target.shape[:2]
            Kg = _geom_K(K_t, v.stride)
            rays = _grid_rays(gh, gw, v.stride, K_t, device, torch.float32)
            gt_t = torch.as_tensor(v.target, device=device) if gpu_target_cache else None
            geom_cache.append((gw, gh, Kg, rays, gt_t))
    geom_every = 2 if steps >= 100 else 1
    geom_ticks = 0
    rng = np.random.default_rng()
    order = []
    counts = torch.zeros((len(photos), 6), dtype=torch.int64, device=device)
    totals = torch.zeros(3, device=device)
    for step in range(steps):
        if not order:
            order = rng.permutation(len(photos)).tolist()
        idx = order.pop()
        view = photos[idx]
        optimizer.zero_grad(set_to_none=True)
        if gpu_rgb_cache:
            t_u8 = rgb_tensors[idx]
            if t_u8 is None:
                t_u8 = torch.as_tensor(view.load_rgb(), device=device)
                rgb_tensors[idx] = t_u8
            rgb = t_u8.float().mul_(1. / 255.)
        else:
            rgb = torch.as_tensor(cached(view), device=device).float() / 255
        mat = mats[idx]
        K = Ks[idx]
        params = splats.values()
        active = min(degree, step // max(1, steps // (2 * degree + 1)))
        pred_rgb, _ = render_rgb(gs, params, mat, K, view.width, view.height, active)
        exp_reg = 0.
        if use_exposure:
            # Absorb per-photo auto-exposure/WB jumps while anchoring the fleet
            # mean tightly to (gain=1, bias=0) so exported splats stay canonical.
            gain = exp_log_gain[idx].clamp(-.6, .6).exp()
            bias = exp_bias[idx].clamp(-.15, .15)
            pred_rgb = (pred_rgb * gain + bias).clamp(0., 1.)
            exp_reg = (.05 * (exp_log_gain.mean(0).square().sum() + exp_bias.mean(0).square().sum())
                       + .005 * (exp_log_gain.square().mean() + exp_bias.square().mean()))
        color_loss = appearance(pred_rgb, rgb)
        loss = color_loss + splats.regularizer(params[1]) + exp_reg
        totals[0] += color_loss.detach()
        ginfo = geom_cache[idx]
        if ginfo is not None:
            run_geom = (geom_ticks % geom_every == 0)
            geom_ticks += 1
            if run_geom:
                gw, gh, Kg, rays, gt_t = ginfo
                gt = gt_t if gt_t is not None else torch.as_tensor(view.target, device=device)
                geom_img, geom_alpha = render_geometry(gs, params, mat, Kg, gw, gh)
                dz, dn, used = geometry(geom_img, geom_alpha, gt, 1, rays=rays)
                # Push verified solid MVS surfaces toward full opacity so dark roofs
                # and walls do not bleed sky background through in Cesium.
                solid = gt[..., 0] > 0
                da = ((1. - geom_alpha).clamp_min(0.).square() * solid).sum() / solid.sum().clamp_min(1)
                loss = loss + .35 * dz + .04 * dn + .10 * da
                counts[idx, :4] += used
                counts[idx, 4:] += used[2:] > 0
                totals[1:] += torch.stack((dz.detach(), dn.detach()))
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 25 == 0 or step + 1 in (1, steps):
            if not torch.isfinite(totals).all().item():
                raise ValueError(f"Nonfinite photometric or geometric loss at step {step+1}")
            print(f"train {step+1}", flush=True)

    by_view = counts.cpu().numpy()
    opaque, thin, z_hits, n_hits, z_updates, n_updates = map(int, by_view.sum(axis=0))
    supervised = len(stations(v for v, c in zip(photos, by_view) if c[5] > 0))
    if supervised < 3:
        raise ValueError(f"实际通过深度与法向监督的相机仅 {supervised} 张，请检查融合点云、透明度和相机坐标")
    with torch.no_grad():
        result = [x.detach().cpu().numpy() for x in splats.values()]
        gains = exp_log_gain.clamp(-.6, .6).exp().cpu().numpy()
    write_ply(work / "model.ply", *result)
    logs = totals.cpu().tolist()
    cuda = device.type == "cuda"
    report.update(steps=steps, resolution=resolution, shDegree=degree, splats=len(result[0]),
                  unbiasedPlaneDepth=True, exposureCompensation=use_exposure,
                  exposureGainRange=[float(gains.min()), float(gains.max())] if use_exposure else [1., 1.],
                  depthUpdates=z_updates, normalUpdates=n_updates, supervisedViews=supervised,
                  opaqueSamples=opaque, mixedSamples=opaque - thin, depthSamples=z_hits, normalSamples=n_hits,
                  appearanceLoss=logs[0] / steps, depthLoss=logs[1] / z_updates, normalLoss=logs[2] / n_updates,
                  device=torch.cuda.get_device_name(device) if cuda else str(device),
                  gsplatVersion=gs.__version__, torchVersion=torch.__version__,
                  peakAllocatedBytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                  supervision=[dict(photo=i["name"], depthUpdates=int(c[4]), normalUpdates=int(c[5]))
                               for i, c in zip(cameras, by_view)])
    (work / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                                        encoding="utf-8")
    return report


def check(gs, device):
    """Exercise native SH RGB + 6-channel geometry CUDA compositors, masked losses and backward kernels."""
    seed = dict(xyz=[[0., 0., 2.]], rotation=[[1., .03, .04, 0.]],
                scale=[[-1.8, -2., -3.8]], opacity=[2.], dc=[[[.2, .3, -.1]]], rest=np.zeros((1, 15, 3)))
    data = {k: np.asarray(v, dtype="f4") for k, v in seed.items()}
    data["rotation"] /= np.linalg.norm(data["rotation"])
    discs = Discs(data, device)
    K = torch.tensor([[45., 0., 16.], [0., 45., 16.], [0., 0., 1.]], device=device)
    params = discs.values()
    rgb, _ = render_rgb(gs, params, torch.eye(4, device=device), K, 32, 32, 3)
    geom, alpha = render_geometry(gs, params, torch.eye(4, device=device), K, 32, 32)
    target = torch.tensor([2.02, 0., 0., -1.], device=device).expand(32, 32, 4)
    dz, dn, hits = geometry(geom, alpha, target, 1, K=K)
    obj = appearance(rgb, torch.zeros_like(rgb)) + dz + dn
    obj.backward()
    if not hits[-1].item() or not torch.isfinite(obj).item():
        raise RuntimeError("gsplat geometry test had no usable samples")
    for group in discs.groups:
        grad = group["params"][0].grad
        if grad is None or not torch.isfinite(grad).all().item() or grad.abs().max().item() == 0:
            raise RuntimeError("gsplat backward test failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:] != ["--check"]:
        parser.add_argument("work", type=Path)
        parser.add_argument("steps", type=int)
        parser.add_argument("resolution", type=int)
        parser.add_argument("degree", type=int, choices=range(4))
        parser.add_argument("--max-splats", type=int, default=None)
        args = parser.parse_args()
        if args.steps < 3 or args.resolution < 16:
            parser.error("Need >=3 steps and >=16 pixels")
    else:
        args = None
    load_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 NVIDIA GPU，请检查驱动和 PyTorch CUDA 版本")
    import gsplat
    device = torch.device("cuda")
    if args is None:
        check(gsplat, device)
        print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                              cuda=torch.version.cuda, gsplat=gsplat.__version__)), flush=True)
    else:
        train(args.work, args.steps, args.resolution, args.degree, gsplat, device, max_splats=args.max_splats)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"CUDA 高斯训练失败 ({type(exc).__name__}): {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
