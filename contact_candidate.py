"""Propose a support disk from an existing instance mask, with no upward axis.

This is an observation-only diagnostic. It never writes a repaired scene.
Inspect the disk and the projection of other objects before approving an edit.
"""
import argparse
import json
import numpy as np

from gs_background.__main__ import mask
from gs_background.ply import load, opacity, xyz
from gs_background.repair import Footprint, Unsupported


def estimate(rows, member, support, seed=42):
    rng = np.random.default_rng(seed)
    p = xyz(rows)
    valid = opacity(rows) > 0.10
    obj = p[member & valid]
    if len(obj) < 100:
        raise Unsupported("Object too sparse")
    pivot = np.median(obj, axis=0)
    scale = np.quantile(np.linalg.norm(obj-pivot, axis=1), .75)
    if scale <= 0:
        raise Unsupported("Degenerate instance")
    near = p[valid & ~member & support & (np.linalg.norm(p-pivot, axis=1) < 4*scale)]
    if len(near) < 200:
        raise Unsupported("Not enough support near object")
    # Bound the hypothesis search, but check actual coverage on all neighbours.
    pool = near[rng.choice(len(near), 12000, replace=False)] if len(near) > 12000 else near
    pts = (pool-pivot) / scale
    obj = (obj-pivot) / scale
    sample = obj[rng.choice(len(obj), min(1500, len(obj)), replace=False)]
    threshold = .045
    candidates = []
    for _ in range(512):
        a,b,c = pts[rng.choice(len(pts),3,replace=False)]
        normal = np.cross(b-a, c-a)
        if np.linalg.norm(normal) < .01:
            continue
        normal /= np.linalg.norm(normal)
        if normal @ a > 0:
            normal *= -1
        d = normal @ a
        inliers = np.abs(pts @ normal-d) < threshold
        if inliers.sum() < 150:
            continue
        gap = np.quantile(sample @ normal - d, .05)
        if abs(gap) > .16:
            continue
        candidates.append((int(inliers.sum()) * np.exp(-abs(gap)/.12), normal, d))
    if not candidates:
        raise Unsupported("No flat, adjacent support on one side of object")
    unique = []
    best = None
    for score, n, d in sorted(candidates, key=lambda t: -t[0]):
        if any(n@old > .995 and abs(z-d)<.04 for old,z in unique):
            continue
        unique.append((n,d))
        try:
            candidate = refine(pts, obj, near, pivot, scale, n, d)
        except Unsupported:
            continue
        rank = (candidate["sectors"], score)
        if best is None or best[0] < rank:
            best = (rank, candidate)
        if len(unique) >= 24 or candidate["sectors"] == 12:
            break
    if best is None:
        raise Unsupported("No reliable footprint")
    return best[1]


def refine(pts, obj, near, pivot, scale, n, d):
    for band in (.05, .035, .025):
        core = pts[np.abs(pts @ n-d) < band]
        if len(core) < 100:
            raise Unsupported("Too few coplanar centers")
        vec = np.linalg.eigh(np.cov(core.T))[1][:, 0]
        n = vec if n @ vec >= 0 else -vec
        d = np.median(core @ n)
    height = obj @ n-d
    if abs(np.quantile(height, .05)) > .18:
        raise Unsupported("Separation from support is uncertain")
    bottom = obj[(height > -.12) & (height < .22)]
    if len(bottom) < 50:
        raise Unsupported("Few observed contact points")
    center = np.median(bottom, axis=0)
    center += (d-center @ n)*n
    uv = bottom - center - ((bottom-center) @ n)[:, None]*n
    radius = np.quantile(np.linalg.norm(uv, axis=1), .78)
    if radius < .04 or radius > 1.4:
        raise Unsupported("Ambiguous footprint")
    f = Footprint.make(pivot+scale*center, n, scale*radius)
    local = f.project(near)
    ring = local[np.abs(local[:,2]) < .08]
    ring = ring[(np.linalg.norm(ring[:,:2],axis=1) > 1) &
                (np.linalg.norm(ring[:,:2],axis=1) < 2.2)]
    sectors = np.histogram(np.arctan2(ring[:,1],ring[:,0]), 12, (-np.pi,np.pi))[0]
    return dict(center=f.center.tolist(), normal=n.tolist(), radius=float(f.radius),
                enough_sectors=bool(np.sum(sectors>1) >= 10),
                sectors=int(np.sum(sectors>1)), object_rows=len(obj),
                support_inliers=len(core), lower_band=len(bottom),
                review_required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--support", help="Optional support row index mask")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    rows = load(args.ply)
    obj = mask(args.rows, len(rows))
    support = mask(args.support, len(rows)) if args.support else ~obj
    print(json.dumps(estimate(rows, obj, support, args.seed), allow_nan=False))


if __name__ == "__main__":
    main()
