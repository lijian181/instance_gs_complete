"""Local B2 appearance completion from a partial splat set and a fixed requested region.

No held-out images, complete vertices or baseline evaluation scores are passed to
refine(). A proposed continuous surface is a visual hypothesis, not geometry truth.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logit

from .completion import Region, complete, unprotected
from .ply import C0, DC, SCALE, ROT, XYZ, alpha, rgb, matrix, read, write, xyz, validate_dtype

MODES = ("harmonize", "hybrid", "balanced", "directional", "structured")


def _local(points, roi):
    width = np.subtract(roi.hi, roi.lo)
    mid = np.add(roi.hi, roi.lo)*.5
    uv = (points[:, roi.tangents]-mid)/width
    h = (points[:, roi.axis]-roi.gate)*roi.sign/min(width)
    return uv, h


def _opposite_support(tree, uv, step):
    if tree is None:
        return np.zeros(len(uv))
    d = tree.query(uv, k=1)[0]
    return np.exp(-np.square(d/max(.085, min(3*step, .18))))


def _rim_features(observed, roi, min_alpha):
    # Sample in a uniform chart, not in proportion to local densification.
    x = xyz(observed)
    uv, h = _local(x, roi)
    solid = alpha(observed) >= min_alpha
    dist = np.max(np.abs(uv), axis=1)
    mask = (dist > .5) & (dist < .84) & (h > 0) & solid
    idx = np.flatnonzero(mask)
    if len(idx) < 12:
        return None
    # Each cell represents the outward visible part of a small group. Drop
    # extreme satellite centers and choose a robust surface depth per cell.
    lower, upper = np.quantile(h[idx], [.01, .985])
    idx = idx[(h[idx] <= upper+.02) & (h[idx] >= lower-.02)]
    if len(idx) < 10:
        return None
    bins = np.clip(np.floor((uv[idx]+.84)*24).astype(int), 0, 40)
    cells = bins[:, 0]*41+bins[:, 1]
    order = np.lexsort((h[idx], cells))
    _, begin, count = np.unique(cells[order], return_index=True, return_counts=True)
    front = idx[order[begin+np.floor((count-1)*.8).astype(int)]]
    if len(front) < 9:
        return None
    rear = solid & (dist < .86) & (h <= 0)
    return (uv[front], h[front], observed[front], cKDTree(uv[front]),
            cKDTree(uv[rear]) if rear.any() else None)


def _gather(rim, query):
    pos, depth, rows, tree, rear = rim
    dist, ids = tree.query(query, k=min(28, len(rows)))
    # Robust local support estimate. Nearest height/appearance outliers have
    # bounded influence even at the scar boundary.
    w = 1/(dist+.05)**1.4
    local_h = depth[ids]
    med = np.median(local_h, axis=1, keepdims=True)
    residual = abs(local_h-med)
    w *= 1/(1+np.square(residual/np.maximum(.035, 2*np.median(residual, axis=1, keepdims=True))))
    w /= w.sum(axis=1, keepdims=True)
    z = np.sum(w*local_h, axis=1)
    color = rgb(rows)[ids]
    median = np.median(color, axis=1)
    low = np.sum(w[..., None]*color, axis=1)
    tone = .52*median + .48*low
    spread = np.sum(w*abs(local_h-z[:, None]), axis=1)
    return z, tone, spread, dist[:, 0], ids, w


def _set_appearance(rows, rim, ids, weights, tone, texture):
    # Compact SH transfer in blocks, in the same world orientation. Low-frequency
    # context remains direction-dependent; damp the donor-specific high bands.
    color = np.clip(tone + texture, .015, .985)
    for c, k in enumerate(DC):
        rows[k] = (color[:, c]-.5)/C0
    degree = validate_dtype(rows.dtype)
    n = 3*((degree+1)**2-1)
    if n:
        names = [f"f_rest_{i}" for i in range(n)]
        src = np.clip(matrix(rim[2], names), -1.5, 1.5)
        for start in range(0, len(rows), 1024):
            sl = slice(start, start+1024)
            band = np.einsum("nk,nkd->nd",weights[sl],src[ids[sl]])
            for j,k in enumerate(names):
                rows[k][sl] = .5*band[:, j] + .12*np.clip(rows[k][sl], -.6, .6)


def _harmonize(patch, rim, roi, step, score):
    possible = patch.copy()
    if not len(possible):
        return possible
    uv, h = _local(xyz(possible), roi)
    z, tone, spread, d, ids, w = _gather(rim, uv)
    visible = _opposite_support(rim[-1], uv, step)
    delta = np.clip(rgb(possible)-tone, -.4, .4)
    _set_appearance(possible, rim, ids, w, tone, .20*delta)
    # A barely supported translation of a disconnected component is risky.
    agree = np.exp(-abs(h-z)/(.21+spread))
    trust = np.clip(1.35-score*.18, .4, 1.)
    factor = (.2+.8*visible)*(.4+.6*agree)*trust
    possible["opacity"] = logit(np.clip(alpha(possible)*factor, 1e-7, 1-1e-7))
    return possible


def _sheet(rim, roi, observed, protected, step, density_min=16):
    pos, depths, donors, tree, rear = rim
    empty = observed[:0].copy()
    # Require rim support on multiple sides, avoiding a patch extrapolated
    # from one isolated edge or sparse row of distant splats.
    sectors = np.histogram(np.arctan2(pos[:,1],pos[:,0]),12,range=(-np.pi,np.pi))[0]
    if np.count_nonzero(sectors) < 6 or rear is None:
        return empty
    width = np.subtract(roi.hi, roi.lo)
    short = width.min()
    density = np.clip(round(1/max(step*1.7,.02)), density_min, 48)
    nu, nv = np.clip(np.rint(width/short*density), 16, 96).astype(int)
    u, v = np.meshgrid((np.arange(nu)+.5)/nu-.5, (np.arange(nv)+.5)/nv-.5)
    uv = np.stack((u.ravel(),v.ravel()),axis=1)
    z, tone, spread, distance, ids, w = _gather(rim,uv)
    rear_score = _opposite_support(rear, uv, step)
    # Smoothly bias toward a global robust front when local samples are remote.
    center = np.median(depths)
    far = np.clip((distance-.08)/.55,0,1)
    z = z*(1-.55*far)+.55*far*center
    depth_trust = 1/(1+(spread/.20)**2)
    evidence = (.34+.66*depth_trust)*rear_score
    keep = (evidence>.08) & (distance<.63) & (z>0)
    xyz_new = np.empty((len(uv),3))
    xyz_new[:,roi.tangents] = np.add(roi.hi,roi.lo)*.5 + uv*width
    xyz_new[:,roi.axis] = roi.gate + roi.sign*z*short
    keep &= unprotected(xyz_new, protected)
    keep &= cKDTree(xyz(observed)).query(xyz_new)[0] > .25*step*short
    if keep.sum() < 16 or keep.mean() < .12:
        return empty
    out = donors[ids[keep,0]].copy()
    # A normal aligned Gaussian disk. Geometric origin and footprint are in
    # physical coordinates even if the chart has very different U and V extents.
    for j,key in enumerate(XYZ):
        out[key] = xyz_new[keep,j]
    for k in ROT:
        out[k] = 0.
    out["rot_0"] = 1.
    for i,axis in enumerate(roi.tangents):
        out[SCALE[axis]] = np.log(.78*width[i]/(nu,nv)[i])
    out[SCALE[roi.axis]] = np.log(.30*short/density)
    for i,axis in enumerate(XYZ):
        name = 'n'+axis
        if name in out.dtype.names:
            out[name] = roi.sign if i==roi.axis else 0.
    out["opacity"] = logit(np.clip(.61*evidence[keep],1e-5,.91))
    _set_appearance(out,rim,ids[keep],w[keep],tone[keep],0.)
    good = roi.contains(xyz(out)) & unprotected(xyz(out), protected)
    return out[good].copy()


def _balance(rim, roi, step, shell, donor):
    """Use the edge-conditioned donor beyond the supported part of the shell.

    Missing projected support at the back often coincides with the silhouette.
    A front-only height field cannot, by itself, restore a broken silhouette.
    Keep the original candidate geometry there and reduce duplicate opacity
    where the two methods agree in projection.
    """
    prior = donor.copy()
    if not len(prior):
        return shell, 0
    chart, h = _local(xyz(prior), roi)
    z, tone, spread, _, ids, weights = _gather(rim, chart)
    rear = _opposite_support(rim[-1], chart, step)
    if len(shell):
        shell_uv, _ = _local(xyz(shell), roi)
        dist = cKDTree(shell_uv).query(chart)[0]
        # Compare to the closest angular texel, allowing for uneven grid spacing.
        pixel = .5 * np.median(cKDTree(shell_uv).query(shell_uv, k=2)[0][:,1])
        gap = 1.-np.exp(-np.square(np.maximum(0.,dist-1.6*pixel)/max(3*pixel,.035)))
    else:
        gap = np.ones(len(prior))
    # Avoid copying isolated donor colors and view-dependent specular extremes.
    texture = np.clip(rgb(prior)-tone, -.23,.23)
    _set_appearance(prior, rim, ids, weights, tone, .13*texture)
    depth_conformity = np.exp(-np.abs(z-h)/(.35+spread))
    factor = gap*(.76 + .24*depth_conformity)*(1.-.40*rear)
    enabled = factor>.12
    prior["opacity"] = logit(np.clip(alpha(prior)*factor,1e-7,1.-1e-7))
    return np.concatenate((shell,prior[enabled])), int(enabled.sum())


def _mirror_texture(base, rim, roi):
    """Keep the supported symmetric shell and align its appearance to local context."""
    out = base.copy()
    uv, h = _local(xyz(out), roi)
    z, tone, spread, _, ids, w = _gather(rim, uv)
    match = np.exp(-abs(z-h)/(.14+spread))
    color = rgb(base)
    # A reflected surface can have different illumination. Use front-side
    # band statistics for its base and keep some local directional detail.
    _set_appearance(out, rim, ids, w, tone, .24*np.clip(color-tone, -.45, .45))
    for name in out.dtype.names:
        if name.startswith("f_rest_"):
            out[name] += .23*match*np.clip(base[name],-1.35,1.35)
    factor = .72+.28*match
    out["opacity"] = logit(np.clip(alpha(base)*factor,1.e-7,1.-1.e-7))
    return out


def refine(observed, roi, protected=(), min_alpha=.05, mode="hybrid"):
    """Return (new splats, diagnostics) for an externally specified missing ROI."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}")
    _, base, _, metrics = complete(observed,roi,protected,min_alpha)
    rim = _rim_features(observed,roi,min_alpha)
    info = dict(mode=mode, old_method=metrics["method"], old_added=len(base),
                spacing=metrics["spacing"], method="abstain", rim_cells=0)
    if not rim:
        if len(base):
            info.update(method="unchanged_donor")
        return base, info
    info["rim_cells"] = len(rim[0])
    step = metrics["spacing"]/np.min(np.subtract(roi.hi,roi.lo))
    if mode in ("hybrid","balanced","directional","structured"):
        texture = None
        if mode in ("directional","structured"):
            from .structure import detect, continue_lines
            texture = detect(observed,roi)
        if mode=="structured" and len(base) and metrics["method"]=="mirror":
            reflected = _mirror_texture(base,rim,roi)
            if texture is not None:
                info["structure"] = continue_lines(reflected,roi,texture,detail=True)
            info.update(method="structured_mirror", donor_rows=len(base), shell_rows=0)
            return reflected,info
        shell = _sheet(rim,roi,observed,protected,step,48 if texture else 16)
        if len(shell) and texture is not None:
            info["structure"] = continue_lines(shell,roi,texture,detail=(mode=="structured"))
        if mode in ("balanced","directional","structured") and len(base):
            combo, used = _balance(rim,roi,step,shell,base)
            if len(combo):
                info.update(method="shell_and_donor" if len(shell) else "calibrated_donor",
                            shell_rows=len(shell), donor_rows=used)
                return combo, info
        if len(shell)>0:
            info.update(method="shell")
            return shell, info
    if len(base):
        score = metrics["candidates"][metrics["method"]]["score"]
        info.update(method="harmonized_donor")
        return _harmonize(base,rim,roi,step,score), info
    return base,info


def _hash(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _dump(path, value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,allow_nan=False)


def run_one(src, dst, mode):
    cfg = json.loads((src/"candidate.json").read_text(encoding="utf-8"))
    obs = read(src/"partial.ply")
    if _hash(obs) != cfg["observed_hash"]:
        raise ValueError("Partial input hash mismatch")
    roi = Region(**cfg["region"])
    return generate(obs, roi, dst, mode, cfg.get("protected",()), cfg.get("min_alpha",.05))


def generate(obs, roi, dst, mode="hybrid", protected=(), min_alpha=.05):
    """Write one reviewable candidate without a full-object reference."""
    started = perf_counter()
    patch, info = refine(obs,roi,protected,min_alpha,mode)
    info.update(seconds=perf_counter()-started, observed=len(obs),added=len(patch),
                region=asdict(roi), observed_hash=_hash(obs), protected=protected,
                min_alpha=min_alpha)
    dst.mkdir(parents=True,exist_ok=False)
    write(dst/"partial.ply",obs)
    if len(patch):
        write(dst/"patch.ply",patch)
    full = np.concatenate((obs,patch))
    write(dst/"completed.ply",full)
    verify=read(dst/"completed.ply")
    if _hash(verify)!=_hash(full) or _hash(verify[:len(obs)])!=_hash(obs):
        raise RuntimeError("Roundtrip failed")
    info["preserved_rows_exact"]=True
    _dump(dst/"candidate.json",info)
    return dict(status="ok" if len(patch) else "abstained",**info)


def _manual_region(path, observed):
    """Accept a plain region or a previous candidate with optional protection."""
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(spec,dict):
        raise ValueError("Expected a region JSON object")
    if "observed_hash" in spec and spec["observed_hash"] != _hash(observed):
        raise ValueError("Region belongs to a different partial input")
    box = spec.get("region",spec)
    if not isinstance(box,dict) or not {"side","gate","lo","hi"}.issubset(box):
        raise ValueError("Expected side, gate, lo, hi")
    roi = Region(box["side"],box["gate"],tuple(box["lo"]),tuple(box["hi"]))
    protected = spec.get("protected",[])
    if not isinstance(protected,list) or any(not isinstance(p,list) or len(p)!=6 for p in protected):
        raise ValueError("Expected an array of 6-entry protected boxes")
    min_alpha = float(spec.get("min_alpha",.05))
    return roi, protected, min_alpha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    options=ap.add_mutually_exclusive_group(required=True)
    options.add_argument("--source", type=Path, help="B0/B1 benchmark results with partial inputs")
    options.add_argument("--input", type=Path, help="Single partially reconstructed instance")
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--mode",choices=MODES,default="structured")
    ap.add_argument("--region-json",type=Path,help="Confirmed ROI in the object's coordinates")
    ap.add_argument("--side",choices=["x+","x-","y+","y-","z+","z-"])
    ap.add_argument("--gate",type=float)
    ap.add_argument("--uv",nargs=4,type=float)
    ap.add_argument("--protect",nargs=6,type=float,action="append",default=[])
    args=ap.parse_args()
    if args.input:
        observed=read(args.input)
        if args.region_json:
            if args.side or args.gate is not None or args.uv:
                ap.error("Use either --region-json or --side/--gate/--uv")
            roi, keep, minimum = _manual_region(args.region_json,observed)
        else:
            if args.side is None or args.gate is None or args.uv is None:
                ap.error("Supply --region-json or --side, --gate, --uv for a single partial object")
            roi=Region(args.side,args.gate,tuple(args.uv[:2]),tuple(args.uv[2:]))
            keep, minimum = [], .05
        print(json.dumps(generate(observed,roi,args.out,args.mode,keep+args.protect,minimum),
                         indent=2,allow_nan=False))
        return
    if args.region_json or args.side or args.gate is not None or args.uv or args.protect:
        ap.error("--source reuses the previous run's fixed regions and protection")
    files = sorted(args.source.glob("*/summary.json"))
    if not files:
        ap.error("Expected <source>/<sample>/summary.json")
    args.out.mkdir(parents=True,exist_ok=False)
    for report in files:
        src, dst = report.parent, args.out/report.parent.name
        meta = json.loads(report.read_text(encoding="utf-8"))
        dst.mkdir()
        summary = {k:meta[k] for k in ("input_count","input_hash","fraction","shift","render_size")}
        summary.update(mode=args.mode,cases=[])
        for record in meta["cases"]:
            side=record["side"]
            if side not in ("x+","x-","y+","y-","z+","z-"):
                raise ValueError("Invalid side")
            if record["status"]=="insufficient_points":
                summary["cases"].append(dict(side=side,status="insufficient_points"))
                continue
            result = run_one(src/side,dst/side,args.mode)
            summary["cases"].append(dict(side=side,**result))
            print(report.parent.name,side,result["method"],result["added"],
                  round(result["seconds"],3),flush=True)
        _dump(dst/"summary.json",summary)


if __name__=="__main__":
    main()
