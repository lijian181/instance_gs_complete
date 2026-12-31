"""Frozen-input rim fitting, conservative DC correction, and patch translation."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .ply import dc, fields, opacity, set_dc, xyz


class Unsupported(ValueError):
    """Insufficient visible surface evidence for the requested edit."""


@dataclass(frozen=True)
class Footprint:
    """Coordinates in units of the hole radius. Positive Z points toward the viewer."""
    center: np.ndarray
    axes: np.ndarray
    radius: float

    @classmethod
    def make(cls, center, normal, radius):
        p = np.asarray(center, dtype=float)
        n = np.asarray(normal, dtype=float)
        if (p.shape != (3,) or n.shape != (3,) or not np.isfinite(np.r_[p, n, radius]).all()
                or np.linalg.norm(n) < 1e-12 or radius <= 0):
            raise ValueError("Bad center, normal or radius")
        n = n / np.linalg.norm(n)
        u = np.cross(np.eye(3)[np.argmin(abs(n))], n)
        u /= np.linalg.norm(u)
        return cls(p, np.column_stack((u, np.cross(n, u), n)), float(radius))

    def project(self, points):
        return (points - self.center) @ self.axes / self.radius

    def export(self):
        return dict(center=self.center.tolist(), axes_columns=self.axes.tolist(), radius=self.radius)


def forbidden(uv, disks):
    protected = np.zeros(len(uv), bool)
    for x, y, radius in disks:
        if radius <= 0 or not np.isfinite([x, y, radius]).all():
            raise ValueError("Invalid protection disk")
        protected |= np.sum((uv - [x, y])**2, axis=1) <= radius**2
    return protected


def _fit(xyz_local, support):
    # The footprint identifies the support, the remaining annulus estimates its slope.
    points = xyz_local[support]
    if len(points) < 90:
        raise Unsupported("Insufficient support on this layer")
    x = np.column_stack((points[:, :2], np.ones(len(points))))
    h = points[:, 2]
    beta = np.array([0., 0., np.median(h)])
    for _ in range(5):
        residual = h - x @ beta
        sigma = max(0.002, 1.4826*np.median(abs(residual)))
        weight = np.maximum(0, 1-(residual/(4.685*sigma))**2)
        beta, _, rank, _ = np.linalg.lstsq(x * weight[:, None], h * weight, rcond=None)
        if rank != 3:
            raise Unsupported("Degenerate plane")
    if np.linalg.norm(beta[:2]) > .14 or abs(beta[2]) > .13 or sigma > .085:
        raise Unsupported("Unreliable single surface, inspect in a second view")
    uv = xyz_local[:, :2]
    z = uv @ beta[:2] + beta[2]
    mask = support & (abs(xyz_local[:, 2] - z) <= max(.02, 3.5*sigma))
    around = uv[mask & (np.linalg.norm(uv, axis=1) <= 2.2)]
    if len(around) < 30 or (np.histogram(np.arctan2(around[:, 1], around[:, 0]),
                                       bins=12, range=(-np.pi, np.pi))[0] > 0).sum() < 10:
        raise Unsupported("Not enough observed sides")
    return beta, sigma, mask


def _clean(rows, uv, source, candidates):
    """Conservative color-outlier correction on the visible rim only.

    Use a robust local reference from an independent external annulus.
    Require a spatially coherent hue shift or an approximately multiplicative
    brightness deficit. A user mask is mandatory for protected features.
    """
    out = rows.copy()
    ids = np.flatnonzero(candidates)
    if len(ids) < 4 or source.sum() < 32:
        return out, np.empty(0, int)
    rgb = np.clip(dc(rows), 0, 1)
    dist, jj = cKDTree(uv[source]).query(uv[ids], k=16)
    neighbors = rgb[source][jj]
    target = np.median(neighbors, axis=1)
    scale = np.median(abs(neighbors-target[:, None]), axis=1).mean(axis=1)
    shift = rgb[ids]-target
    color_dist = np.linalg.norm(shift, axis=1)
    dark = (shift.mean(axis=1) < -.07) & (shift.max(axis=1) < .03)
    hue = np.ptp(shift, axis=1) > .15
    candidate = ((color_dist > np.maximum(.13, 4.0*scale)) & (hue | dark)
                 & (dist[:, 0] < 1.1) & (scale < .11))
    # Include the query point; require two additional agreeing residuals.
    d, nn = cKDTree(uv[ids]).query(uv[ids], k=min(12, len(ids)))
    unit = shift / np.maximum(1e-6, color_dist[:, None])
    agree = (np.sum(unit[nn]*unit[:, None], axis=2) > .78) & (d <= .36) & candidate[nn]
    ok = candidate & (agree.sum(axis=1) >= 3) & (agree.sum(axis=1) >= .48*(d <= .36).sum(axis=1))
    if not ok.any():
        return out, np.empty(0, int)
    residual = np.nanmedian(np.where(agree[ok, :, None], shift[nn[ok]], np.nan), axis=1)
    repaired = rgb[ids[ok]] - .82*residual - .18*shift[ok]
    set_dc(out, np.clip(repaired, 0, 1), ids[ok])
    return out, ids[ok]


def _normal_alignment(rows, normal):
    R = Rotation.from_quat(fields(rows, "rot", 4)[:, [1, 2, 3, 0]]).as_matrix()
    scales = fields(rows, "scale", 3)
    short = np.argmin(scales, axis=1)
    n = R[np.arange(len(R)), :, short]
    anisotropy = np.clip(np.ptp(scales, axis=1), 0, 1)
    return 1 - anisotropy*(1-np.abs(n @ normal))


def _translate(rows, donors, frame, uv, heights):
    output = rows[donors].copy()
    p = np.column_stack((uv, heights)) @ frame.axes.T * frame.radius + frame.center
    for i, name in enumerate("xyz"):
        output[name] = p[:, i]
    return output


@dataclass
class Candidate:
    background: np.ndarray
    patch: np.ndarray
    source_rows: np.ndarray
    edited_rows: np.ndarray
    diagnostics: dict


def repair(observed, frame, mode="patch", clean=False, protect=()):
    """Append a patch for a confirmed circular footprint on a single surface.

    No reference, held-out row IDs or clean colors are inputs. Returned row
    indices address the observed array only. Protection operates on centers.
    """
    if mode not in ("nearest", "patch"):
        raise ValueError("Unknown mode")
    p = frame.project(xyz(observed))
    uv = p[:, :2]
    r = np.linalg.norm(uv, axis=1)
    guard = forbidden(uv, protect)
    ring = (r >= 1) & (r < 4.1) & (abs(p[:, 2]) < .2) & (opacity(observed) >= .07)
    beta, sigma, support = _fit(p, ring)
    reference = support & ~guard & (r >= 1.60)
    affected = support & ~guard & (r < 1.55)
    if clean:
        background, edited = _clean(observed, uv, reference, affected)
    else:
        background, edited = observed, np.empty(0, int)
    source = np.flatnonzero(support & ~guard)
    if len(source) < 64:
        raise Unsupported("Not enough unprotected donors")
    x = uv[source]
    tree = cKDTree(x)
    ring_count = np.sum(np.linalg.norm(x, axis=1) <= 2.4)
    density = ring_count / (np.pi*(2.4**2-1))
    if density < 3 or density > 1500:
        raise Unsupported("Choose a better scaled footprint")
    spacing = density**-.5
    existing = (r < 1) & (abs(p[:,2] - uv @ beta[:2] - beta[2]) < max(.04, 3.5*sigma))
    occupied = cKDTree(uv[existing]) if existing.any() else None

    def allowed(q):
        valid = ~forbidden(q, protect)
        if occupied is not None:
            valid &= occupied.query(q)[0] > .6*spacing
        return valid

    diag = dict(plane=beta.tolist(), robust_sigma=float(sigma), density=float(density),
                support_count=int(len(source)), changed_count=len(edited))
    if mode == "nearest":
        axis = np.arange(-1+.5*spacing, 1, spacing)
        q = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        q = q[(np.linalg.norm(q, axis=1) < 1) & allowed(q)]
        ids = source[tree.query(q)[1]]
        patch = _translate(background, ids, frame, q, q @ beta[:2]+beta[2])
    else:
        # Search translations of one disk on the same surface. Reject donors
        # overlapping the affected rim. Compare a narrow outer band at both
        # locations, allowing a local RGB offset to absorb slow lighting drift.
        rgb = np.clip(dc(background[source]), 0, 1)
        normals = _normal_alignment(background[source], frame.axes[:, 2])
        rim = np.flatnonzero(np.linalg.norm(x, axis=1) < 1.32)
        if len(rim) < 8:
            raise Unsupported("Missing boundary samples")
        best = None
        for theta in np.linspace(0, 2*np.pi, 32, endpoint=False):
            delta = 2.72*np.array([np.cos(theta), np.sin(theta)])
            pool = np.asarray(tree.query_ball_point(delta, 1.), dtype=int)
            ratio = len(pool)/(density*np.pi)
            if not .42 <= ratio <= 1.9:
                continue
            d, idx = tree.query(x[rim]+delta)
            diff = rgb[rim] - rgb[idx]
            offset = np.clip(np.median(diff, axis=0), -.22, .22)
            cost = (np.mean(np.minimum(.4, abs(diff-offset)))
                    + .08*np.mean(np.minimum(2., d/spacing))
                    + .08*abs(np.log(ratio)) + .04*np.mean(abs(normals[rim]-normals[idx]))
                    + .12*np.mean(abs(offset)))
            if best is None or cost < best[0]:
                best = (float(cost), delta, pool, offset)
        if best is None:
            raise Unsupported("No compatible reference patch")
        cost, delta, pool, offset = best
        q = x[pool] - delta
        valid = allowed(q) & (tree.query(q)[0] > .21*spacing)
        ids, q = source[pool[valid]], q[valid]
        residual = p[ids, 2] - uv[ids] @ beta[:2] - beta[2]
        heights = q @ beta[:2] + beta[2] + np.clip(residual, -2*sigma, 2*sigma)
        patch = _translate(background, ids, frame, q, heights)
        set_dc(patch, np.clip(dc(patch)+offset, 0, 1))
        diag.update(seam_cost=cost, uv_shift=delta.tolist(), rgb_offset=offset.tolist())
    if not len(patch):
        raise Unsupported("No permitted empty centers")
    diag["new_count"] = len(patch)
    return Candidate(background, patch, ids, edited, diag)
