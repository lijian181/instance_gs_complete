"""Visible-only axis-aligned completion. All distances are in the input frame."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from .ply import alpha, xyz, reflect, rgb, XYZ, C0, DC


@dataclass(frozen=True)
class Region:
    side: str
    gate: float
    lo: tuple
    hi: tuple

    def __post_init__(self):
        if self.side not in ("x+", "x-", "y+", "y-", "z+", "z-"):
            raise ValueError("Use x+, x-, y+, y-, z+ or z-")
        if len(self.lo) != 2 or len(self.hi) != 2 or not np.isfinite([self.gate, *self.lo, *self.hi]).all():
            raise ValueError("Use two finite tangent coordinates per corner")
        if np.any(np.asarray(self.hi) <= self.lo):
            raise ValueError("Empty tangent bounds")

    @property
    def axis(self):
        return XYZ.index(self.side[0])

    @property
    def sign(self):
        return 1 if self.side[1] == "+" else -1

    @property
    def tangents(self):
        return [i for i in range(3) if i != self.axis]

    def contains(self, points, margin=0):
        uv = points[:, self.tangents]
        return (np.all(uv >= np.asarray(self.lo) - margin, axis=1)
                & np.all(uv <= np.asarray(self.hi) + margin, axis=1)
                & ((points[:, self.axis] - self.gate) * self.sign > 0))


def spacing(points):
    if len(points) < 12:
        raise ValueError("Fewer than twelve usable centers")
    distances = cKDTree(points).query(points, k=2)[0][:, 1]
    good = distances[distances > 0]
    if not len(good):
        raise ValueError("Coincident centers")
    return float(np.median(good))


def unprotected(points, boxes):
    keep = np.ones(len(points), dtype=bool)
    for box in boxes:
        bounds = np.asarray(box, dtype=float).reshape(2, 3)
        if not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
            raise ValueError("Invalid protected box")
        keep &= ~np.all((points >= bounds[0]) & (points <= bounds[1]), axis=1)
    return keep


def clamp_dc(rows, delta):
    for channel, name in enumerate(DC):
        color = 0.5 + C0 * rows[name].astype(float)
        rows[name] = (np.clip(color + delta[channel], 0, 1) - 0.5) / C0


def complete(observed, roi, protected=(), min_alpha=0.05):
    """Generate a plain mirror baseline and a donor selected by the visible border.

    No complete model, held-out rows, reference image, or score enters this function.
    A region is a proposal for missing centers, never proof of missing material.
    """
    if not 0 <= min_alpha <= 1:
        raise ValueError("Expected min_alpha in [0,1]")
    valid = np.flatnonzero(alpha(observed) >= min_alpha)
    visible = observed[valid]
    points = xyz(visible)
    step = spacing(points)
    tree = cKDTree(xyz(observed))
    width = np.asarray(roi.hi) - roi.lo
    margin = max(step * 3, float(min(width)) * 0.28)
    rim = roi.contains(points, margin) & ~roi.contains(points)
    # Use only observations at the sides of the edit for the symmetry hypothesis.
    # Robust limits need not coincide with the externally specified depth gate.
    intact = ~np.all((points[:, roi.tangents] >= roi.lo) & (points[:, roi.tangents] <= roi.hi), axis=1)
    context = points[intact] if intact.sum() >= 16 else points
    center = float(np.quantile(context[:, roi.axis], [0.03, 0.97]).mean())
    stats = {"spacing": step, "mirror_center": center, "rim_count": int(rim.sum()),
             "method": "abstain", "candidates": {}}
    empty = observed[:0].copy()
    raw = empty
    rim_points = points[rim]
    rim_colors = rgb(visible[rim])
    candidates = {}
    # Translation includes a guard strip. Otherwise a missing patch in the source
    # could be mistaken for a discontinuity in the target halo.
    transforms = [("mirror", None, 0.)]
    for i, axis in enumerate(roi.tangents):
        for delta in (1, -1):
            transforms.append((f"copy_{XYZ[axis]}{delta:+}", axis, delta * (width[i] + margin)))
    for name, axis, shift in transforms:
        moved = reflect(visible, roi.axis, center) if axis is None else visible.copy()
        if axis is not None:
            moved[XYZ[axis]] += shift
        cloud = xyz(moved)
        patch = roi.contains(cloud) & unprotected(cloud, protected)
        patch &= tree.query(cloud, k=1)[0] >= 0.35 * step
        if name == "mirror":
            raw = moved[patch].copy()
        edge = roi.contains(cloud, margin) & ~roi.contains(cloud)
        if patch.sum() < 3 or rim.sum() < 8 or edge.sum() < 5:
            continue
        edge_xyz = cloud[edge]
        edge_rgb = rgb(moved[edge])
        # Match tangential coordinates to estimate depth and color offsets.
        uv_distance, nearest = cKDTree(edge_xyz[:, roi.tangents]).query(rim_points[:, roi.tangents])
        good = uv_distance < max(3 * step, 0.25 * margin)
        if good.sum() < 5:
            continue
        delta = rim_points[good] - edge_xyz[nearest[good]]
        max_shift = max(3 * step, float(width.min()) * 0.1)
        dz = float(np.clip(np.median(delta[:, roi.axis]), -max_shift, max_shift))
        dc = np.clip(np.median(rim_colors[good] - edge_rgb[nearest[good]], axis=0), -0.18, 0.18)
        edge_xyz[:, roi.axis] += dz
        d1, ids = cKDTree(edge_xyz).query(rim_points)
        d2 = cKDTree(rim_points).query(edge_xyz)[0]
        color_error = np.mean(np.abs(rim_colors - np.clip(edge_rgb[ids] + dc, 0, 1)))
        # Reciprocal cost penalizes donors that explain only one corner.
        distance = (np.minimum(d1 / step, 6).mean() + np.minimum(d2 / step, 6).mean()) / 2
        score = float(distance + 3 * color_error)
        rows = moved[patch].copy()
        rows[XYZ[roi.axis]] += dz
        clamp_dc(rows, dc)
        p = xyz(rows)
        keep = roi.contains(p) & unprotected(p, protected) & (tree.query(p)[0] >= step * 0.35)
        if keep.sum() < 3:
            continue
        stats["candidates"][name] = {
            "score": score, "depth_shift": dz, "rgb_shift": dc.tolist(), "added": int(keep.sum()),
            "rim_correspondences": int(good.sum())
        }
        candidates[name] = (rows[keep], valid[patch][keep])
    if not candidates:
        return raw, empty, np.empty(0, dtype=int), stats
    name = min(candidates, key=lambda k: stats["candidates"][k]["score"])
    if stats["candidates"][name]["score"] > 4.5:
        return raw, empty, np.empty(0, dtype=int), stats
    stats["method"] = name
    rows, donor = candidates[name]
    return raw, rows, donor, stats
