"""Evaluation-only utilities. Never pass references into completion."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

from .completion import Region
from .ply import ROT, SCALE, alpha, matrix, rgb, xyz


def cut(rows, side, fraction, shift=(0., 0.)):
    """Make a known spatial mask on the evaluation set, then remove its contents."""
    axis = "xyz".index(side[0])
    points = xyz(rows)
    axes = [i for i in range(3) if i != axis]
    low, high = np.quantile(points, [0.025, 0.975], axis=0)
    span = (high - low)[axes]
    center = ((low + high) / 2)[axes] + np.asarray(shift) * span
    half = span * fraction / 2
    # Only the crop is known to the method. Its permitted half-space deliberately
    # extends behind the cut face. Its gate is not the estimated symmetry plane.
    extent = high[axis] - low[axis]
    gate = float(np.clip(np.median(points[:, axis]), low[axis] + 0.18 * extent,
                         high[axis] - 0.18 * extent))
    region = Region(side, gate, tuple(center - half), tuple(center + half))
    return region, region.contains(points)


def geometry(held, partial, patch, step):
    """Compare splat centers, not actual physical surfaces."""
    target = xyz(held)
    prediction = xyz(patch)
    all_points = np.concatenate((xyz(partial), prediction))
    error = cKDTree(all_points).query(target)[0]
    result = dict(added=len(patch), held_to_reconstruction_mean_spacing=float(error.mean() / step),
                  held_to_reconstruction_p95_spacing=float(np.quantile(error, 0.95) / step))
    if len(patch):
        forward = cKDTree(prediction).query(target)[0]
        reverse = cKDTree(target).query(prediction)[0]
        p = float(np.mean(reverse <= 2 * step))
        r = float(np.mean(forward <= 2 * step))
        cd = float((np.mean(forward) + np.mean(reverse)) * 0.5 / step)
    else:
        p = r = 0.
        cd = None
    result.update(patch_precision_2s=p, patch_recall_2s=r, patch_f1_2s=2 * p * r / (p + r) if p+r else 0.,
                  patch_chamfer_l1_spacing=cd)
    return result


def render(rows, bounds, region, size=160, opposite=False):
    """CPU orthographic preview using projected ellipses and SH0 only."""
    a, b = region.tangents
    sg = region.sign * (-1 if opposite else 1)
    lower, upper = bounds
    scale = 0.91 * size / max(upper[a] - lower[a], upper[b] - lower[b])
    coords = xyz(rows) - (lower + upper) / 2
    pos = coords[:, [a, b]] * [sg * scale, -scale] + (size - 1) / 2
    quat = matrix(rows, ROT)[:, [1, 2, 3, 0]]
    rot = Rotation.from_quat(quat).as_matrix()
    basis = rot[:, [a, b], :] * np.exp(np.clip(matrix(rows, SCALE), -30, 30))[:, None, :]
    basis *= np.array([sg * scale, -scale])[None, :, None]
    cov = basis @ np.transpose(basis, (0, 2, 1)) + 0.3 * np.eye(2)
    inv = np.linalg.inv(cov)
    extent = 3 * np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    lo = np.clip(np.floor(pos - extent), 0, size).astype(int)
    hi = np.clip(np.ceil(pos + extent) + 1, 0, size).astype(int)
    pixels = np.zeros((size, size, 4))
    opacity = alpha(rows)
    tint = rgb(rows)
    # Back-to-front composite with stable tie ordering.
    idx = np.argsort(sg * coords[:, region.axis], kind="stable")
    axis = np.arange(size)
    for i in idx:
        (x, y), (r, s) = lo[i], hi[i]
        if x >= r or y >= s or opacity[i] < 1/255:
            continue
        u = axis[x:r] - pos[i, 0]
        v = axis[y:s, None] - pos[i, 1]
        q = inv[i]
        m = q[0, 0] * u*u + 2 * q[0, 1] * u*v + q[1, 1] * v*v
        a_map = np.minimum(0.999, np.exp(-0.5 * m) * opacity[i])
        a_map[a_map < 1/255] = 0.
        tile = pixels[y:s, x:r, :]
        tile *= 1. - a_map[..., None]
        tile[..., :3] += a_map[..., None] * tint[i]
        tile[..., 3] += a_map
    return pixels


def image_errors(rendered, side, path):
    """Use missing-face residual on affected pixels, opposite drift on retained pixels."""
    images = {}
    scores = {}
    for view, group in rendered.items():
        truth, masked = group["reference"], group["partial"]
        changed = np.max(np.abs(masked - truth), axis=2) > 1/255
        measure = changed if view == "cut" else (~changed & (truth[..., 3] > 0.1))
        scores[view] = {"pixels": int(measure.sum())}
        images[view] = []
        for name, picture in group.items():
            if name != "reference":
                err = np.abs(picture - truth)[measure]
                scores[view][name] = {
                    "rgb_mae": float(err[:, :3].mean()) if err.size else None,
                    "alpha_mae": float(err[:, 3].mean()) if err.size else None
                }
            composite = picture[..., :3] + (1 - picture[..., 3:]) * 0.16
            images[view].append(Image.fromarray(np.rint(np.clip(composite, 0, 1)*255).astype("uint8")))
    size = truth.shape[0]
    canvas = Image.new("RGB", (size * len(group), (size + 23) * len(images)), (34,34,34))
    draw = ImageDraw.Draw(canvas)
    for row, (view, items) in enumerate(images.items()):
        for col, (label, image) in enumerate(zip(rendered[view], items)):
            y = row * (size + 23)
            canvas.paste(image, (col * size, y + 22))
            draw.text((col * size + 5, y + 4), f"{side} {view} {label}", fill=(245,245,245))
    canvas.save(path)
    return scores
