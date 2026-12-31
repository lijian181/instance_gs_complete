"""A reversible foreground-residual proposal for a confirmed planar contact.

The original index space is preserved. No input PLY or label file is changed.
The proposed rows may still belong to other unlabelled objects. Review first.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from gs_background.__main__ import mask
from gs_background.ply import fields, load, opacity, xyz
from gs_background.repair import Footprint, Unsupported


def inside_envelope(cloud, proposal, pad):
    """Intersect robust directional slabs of an isolated, nearly convex object."""
    theta = np.arange(16)*np.pi/16
    good = np.ones(len(proposal), bool)
    for a in theta:
        axis = np.array([np.cos(a), np.sin(a), 0.])
        for dz in (-.7, 0., .7):
            direction = axis + np.array([0., 0., dz])
            limits = np.quantile(cloud @ direction, [.005, .995])
            projected = proposal @ direction
            good &= (projected >= limits[0]-pad) & (projected <= limits[1]+pad)
    return good


def residuals(rows, member, frame, protected, envelope=False):
    """Conservatively grow an instance above a plane, checking height and shape."""
    if np.any(member & protected):
        raise ValueError("Resolve member/protection conflicts before editing")
    p = frame.project(xyz(rows))
    h = p[:, 2]
    r = np.linalg.norm(p[:, :2], axis=1)
    valid = opacity(rows) >= .10
    obj = p[member & valid & (r < 2.25) & (h > 0)]
    if len(obj) < 80 or np.median(obj[:, 2]) < .08:
        raise Unsupported("Check that the normal points toward the object")
    plane = p[~member & ~protected & valid & (r > 1.5) & (r < 2.6) & (abs(h) <= .15)]
    if len(plane) < 100:
        raise Unsupported("Not enough nearby support")
    z = np.median(plane[:, 2])
    mad = 1.4826 * np.median(abs(plane[:, 2] - z))
    if abs(z) > .09 or mad > .085:
        raise Unsupported("Support outside reliable contact tolerance")
    sep = np.median(cKDTree(obj).query(obj, k=2)[0][:, 1])
    pad = float(np.clip(6*sep, .05, .16))
    floor = max(.025, 3*mad, .5*sep)
    cap = np.quantile(obj[:, 2], .995) + pad
    if envelope:
        # The user has confirmed a solid object, the exposed plane and the
        # absence of other unlabelled objects within this volume. A conservative
        # surface-distance test alone misses the latent interior of a scan.
        lo = max(z + .04, np.quantile(obj[:,2], .01) - .07)
        pool = np.flatnonzero(~member & ~protected & (r < 2.25) & (h > lo) & (h < cap))
        ids = pool[inside_envelope(obj, p[pool], .085)]
        return ids, dict(method="solid_envelope", candidates=len(ids),
                         lower_limit=float(lo), requires_review=True)
    ids = np.flatnonzero(~member & ~protected & (r < 2.25) & (h > z+floor) & (h < cap))
    # Stay close to a previously selected surface in 3D and near its footprint.
    if len(ids):
        q = p[ids]
        spatial = cKDTree(obj).query(q)[0] <= pad
        footprint = cKDTree(obj[:, :2]).query(q[:, :2])[0] <= .65*pad
        ids = ids[spatial & footprint]
    if len(ids):
        local = rows[ids]
        rotation = Rotation.from_quat(fields(local, "rot", 4)[:, [1, 2, 3, 0]]).as_matrix()
        lengths = np.exp(np.clip(fields(local, "scale", 3), -50, 50))/frame.radius
        sigma = np.linalg.norm((frame.axes[:, 2] @ rotation)*lengths, axis=1)
        ids = ids[h[ids] - 2*sigma > z+floor]
    return ids, dict(support_z=float(z), support_mad=float(mad), height_guard=float(floor),
                     search_distance=pad, candidates=len(ids), requires_review=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", required=True)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--frame", required=True, type=Path, help="Reviewed contact_candidate JSON")
    parser.add_argument("--protect-rows", help="Indices or bool mask of other objects and keep regions")
    parser.add_argument("--solid-envelope", action="store_true",
                        help="Only after reviewing isolated convex part, support and protected neighbors")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.frame.read_text(encoding="utf-8-sig"))
    if not data.get("enough_sectors", False):
        raise Unsupported("Review sparse or unknown contact first")
    if args.solid_envelope and not args.protect_rows:
        parser.error("--solid-envelope requires an explicit --protect-rows mask")
    frame = Footprint.make(data["center"], data["normal"], data["radius"])
    rows = load(args.ply)
    member = mask(args.rows, len(rows))
    protected = mask(args.protect_rows, len(rows)) if args.protect_rows else np.zeros(len(rows), bool)
    extra, stats = residuals(rows, member, frame, protected, envelope=args.solid_envelope)
    args.out.mkdir(parents=True, exist_ok=False)
    np.save(args.out/"extra.npy", extra, allow_pickle=False)
    np.save(args.out/"proposed.npy", np.union1d(np.flatnonzero(member), extra), allow_pickle=False)
    (args.out/"review.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
