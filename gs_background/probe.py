"""CPU orthographic Gaussian probes. Input is a local support layer only."""
import numpy as np
from scipy.spatial.transform import Rotation

from .ply import dc, fields, opacity, xyz


def sh_rgb(rows, direction):
    """Evaluate the standard channel-major real SH splat format."""
    x, y, z = direction
    basis = np.array([
        -.488602512*y, .488602512*z, -.488602512*x,
        1.092548431*x*y, -1.092548431*y*z, .315391565*(3*z*z-1),
        -1.092548431*x*z, .546274215*(x*x-y*y),
        -.59004359*y*(3*x*x-y*y), 2.89061144*x*y*z,
        -.457045799*y*(5*z*z-1), .37317633*z*(5*z*z-3),
        -.457045799*x*(5*z*z-1), 1.44530572*z*(x*x-y*y),
        -.59004359*x*(x*x-3*y*y)])
    count = sum(n.startswith('f_rest_') for n in rows.dtype.names)
    color = dc(rows)
    if count:
        color += fields(rows, "f_rest", count).reshape(len(rows), 3, -1) @ basis[:count//3]
    return np.maximum(color, 0)


def render(rows, frame, angle, size=112):
    """Alpha composite 3-sigma projected ellipses, ordered by center depth."""
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    axes = np.array([[1., 0, 0], [0, c, -s], [0, s, c]])
    scale = size/3.45
    plane = frame.project(xyz(rows))
    crop = (np.linalg.norm(plane[:, :2], axis=1) < 2.5) & (abs(plane[:, 2]) <= .2)
    p = plane[crop] @ axes.T
    rows = rows[crop]
    out = np.zeros((size, size, 5))
    xy = p[:, :2]*scale + (size-1)*.5
    orient = axes @ frame.axes.T
    rgb = sh_rgb(rows, -orient[2])
    rotation = Rotation.from_quat(fields(rows, "rot", 4)[:, [1, 2, 3, 0]]).as_matrix()
    lengths = np.exp(np.clip(fields(rows, "scale", 3), -60, 60)) / frame.radius
    jac = (orient[:2] @ rotation) * lengths[:, None, :] * scale
    cov = jac @ jac.swapaxes(1, 2) + .3*np.eye(2)
    inv = np.linalg.inv(cov)
    bounds = 3*np.sqrt(cov.diagonal(axis1=1, axis2=2))
    lower = np.clip(np.floor(xy-bounds), 0, size).astype(int)
    upper = np.clip(np.ceil(xy+bounds)+1, 0, size).astype(int)
    alphas = opacity(rows)
    values = np.column_stack((rgb, p[:, 2], np.ones(len(rows))))
    coords = np.arange(size)
    for i in np.argsort(-p[:, 2], kind="stable"):
        l, t = lower[i]
        r, b = upper[i]
        if r <= l or b <= t:
            continue
        dx = coords[l:r] - xy[i, 0]
        dy = coords[t:b, None] - xy[i, 1]
        q = inv[i]
        d2 = dx*dx*q[0, 0] + dy*(2*dx*q[0, 1]+dy*q[1, 1])
        tile = out[t:b, l:r]
        a = np.where(d2 <= 9, np.minimum(.999, alphas[i]*np.exp(-.5*d2)), 0)
        tile += ((1-tile[:, :, 4])*a)[:, :, None]*values[i]
    rgb = np.clip(out[:, :, :3] + .35*(1-out[:, :, 4:5]), 0, 1)
    depth = out[:, :, 3] / np.maximum(1e-8, out[:, :, 4])
    grid = (coords-(size-1)*.5) / scale
    radius = np.hypot(grid, grid[:, None] / c)
    return rgb, out[:, :, 4], depth, radius


def scores(reference, current):
    rgb0, alpha0, z0, radius = reference
    rgb, alpha, z, _ = current
    core = radius < .9
    rim = (radius >= 1) & (radius < 1.55)
    common = core & (alpha0 >= .5) & (alpha >= .5)
    delta = (rgb - rgb0)
    return dict(
        hole_psnr_db=float(-10*np.log10(max(1e-12, np.mean(delta[core]**2)))),
        hole_alpha_mae=float(np.mean(abs(alpha-alpha0)[core])),
        hole_depth_mae_r=float(np.mean(abs(z-z0)[common])) if common.any() else None,
        hole_depth_pixel_count=int(common.sum()),
        rim_rgb_mae=float(np.mean(abs(delta[rim]))),
        outside_rgb_mae=float(np.mean(abs(delta[radius > 1.55]))))
