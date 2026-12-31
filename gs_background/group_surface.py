"""Joint removal on one explicitly reviewed, continuous support surface.

This helper works in an independent output directory. It is deliberately separate
from automatic single-mask trials: it assumes an operator has identified a clear
surface below all targets. Do not use on stacks, fixtures or open structures.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .__main__ import mask, source_digest
from .ply import load, save, xyz, opacity, set_dc, validate
from .probe import sh_rgb
from .repair import Footprint, Unsupported
from .round2 import Proposal, _bool


def joint(rows, targets, protected, frame, seed=42, uniform=False):
    """Mask projected islands in the support chart, never a box around the group."""
    if len(targets) < 2:
        raise ValueError("Provide at least two distinct foreground masks")
    n = len(rows)
    protected = _bool(protected, n)
    members = np.zeros(n, dtype=bool)
    for m in targets:
        m = _bool(m, n)
        if m.sum()<80 or (m & (protected | members)).any():
            raise Unsupported("Sparse or overlapping target; check membership")
        members |= m
    # Bound the working area in support coordinates, independent of model scale.
    p = frame.project(xyz(rows))
    a = opacity(rows)
    obj = p[members & (a > .09)]
    if len(obj)<160 or np.quantile(np.linalg.norm(obj[:,:2],axis=1), .99)>1.02:
        raise Unsupported("Support range does not enclose the group")
    lo, hi = np.quantile(obj[:,2],[.015,.998])
    if lo<-.14 or lo>.18 or hi<.03 or hi>1.4:
        raise Unsupported("Verify support placement and orientation")
    cell=1/154.
    side=449
    def raster(q):
        uv=np.round(q[:,:2]/cell).astype(int)+side//2
        return uv
    def mark(q):
        px=raster(q)
        grid=np.zeros((side,side),bool)
        grid[tuple(px.T)]=True
        return grid
    def dilate(b, r):
        return ndimage.distance_transform_edt(~b)<=r if b.any() else b.copy()
    def inside(grid, q):
        return grid[tuple(raster(q).T)]
    bounded=np.max(np.abs(p[:,:2]),axis=1)<1.42
    use=bounded & (abs(p[:,2])<max(.20,hi*1.15))
    guards=dilate(mark(p[use & protected]), 3.)
    footprint=np.zeros_like(guards)
    for m in targets:
        points=p[m & bounded & (p[:,2]>=-.07) & (p[:,2]<hi+.05) & (a>.09)]
        if len(points)<70 or np.quantile(points[:,2],.04)>.21:
            raise Unsupported("Target lacks near-surface evidence")
        islands=ndimage.binary_closing(mark(points),iterations=5)
        groups, size=ndimage.label(islands)
        counts=np.bincount(groups.ravel())
        keep=(counts>=max(30,.03*len(points)**.8))
        keep[0]=False
        area=keep[groups]
        if size==0 or area.sum()<80 or (area & guards).sum()>.10*area.sum():
            raise Unsupported("Mask has no safe footprint")
        # Only small interior shadow gaps are interpolated. Preserve larger holes.
        gaps, _=ndimage.label(~area)
        area |= np.bincount(gaps.ravel())[gaps] < 120
        footprint |= dilate(area,5.5)
    footprint &= ~guards
    if uniform:
        # Restricted to a reviewed continuous material with no intervening parts.
        # Merge narrow shadow gaps between adjacent islands, then subtract guards.
        footprint = ndimage.binary_closing(dilate(footprint, 5.), iterations=15)
        gaps, _ = ndimage.label(~footprint)
        footprint |= np.bincount(gaps.ravel())[gaps] < max(80, int(.025*footprint.sum()))
        footprint &= ~guards
    # The material estimate uses one front-facing observation per occupied cell.
    plane=bounded & (p[:,2]>-.05) & (p[:,2]<.05) & (a>.15) & ~members & ~protected
    select=np.flatnonzero(plane)
    eligible=dilate(footprint,40.) & ~dilate(footprint,7.) & ~guards
    sample=select[inside(eligible,p[select])]
    if len(sample)<160:
        raise Unsupported("No adjacent surface")
    xy=raster(p[sample])
    keys=xy[:,0]*side+xy[:,1]
    order=np.lexsort((-(p[sample,2]+.023*a[sample]),keys))
    ii=sample[order[np.r_[True,np.diff(keys[order])!=0]]]
    if len(ii)<100:
        raise Unsupported("Weak support coverage")
    obs=np.clip(sh_rgb(rows[ii],-frame.axes[:,2]),0,1)
    bg=np.median(obs,axis=0)
    consistent=np.linalg.norm(obs-bg,axis=1)<.16
    if consistent.mean()<.48:
        raise Unsupported("Nonuniform surface, use smaller groups")
    if uniform and (consistent.mean()<.68 or np.quantile(np.linalg.norm(obs-bg,axis=1),.65)>.115):
        raise Unsupported("Uniform material not supported by ring observations")
    ii, obs=ii[consistent],obs[consistent]
    chart=p[ii,:2]
    reference=cKDTree(chart)
    zone=np.flatnonzero(use & ~members & ~protected & (p[:,2]>-.07) & (p[:,2]<hi+.05))
    zone=zone[inside(footprint,p[zone])]
    top = .008 if uniform else .016
    extra=zone[p[zone,2]>top]
    retained=zone[p[zone,2]<=top]
    # Edit only outlier SH in the narrow support band. All protected rows stay fixed.
    distance=np.zeros(len(retained))
    for v in (frame.axes[:,2],frame.axes[:,2]+.7*frame.axes[:,0],
              frame.axes[:,2]-.7*frame.axes[:,0],frame.axes[:,2]+.7*frame.axes[:,1],
              frame.axes[:,2]-.7*frame.axes[:,1]):
        distance=np.maximum(distance,np.linalg.norm(sh_rgb(rows[retained],-v/np.linalg.norm(v))-bg,axis=1))
    threshold = .052 if uniform else .13
    edits=retained[distance>threshold]
    corrected=rows[edits].copy()
    rng=np.random.default_rng(seed)
    empty=footprint & ~mark(p[retained[(distance<=threshold) & (a[retained]>.65) & (abs(p[retained,2])<cell)]])
    q=(np.argwhere(empty)-side//2)*cell
    if not len(q):
        raise Unsupported("Nothing to fill")
    dist, ids=reference.query(q,k=12)
    if not uniform and np.quantile(dist[:,0],.98)>.46:
        raise Unsupported("Too far from measured texture")
    if uniform and np.quantile(dist[:,0],.98)>.66:
        raise Unsupported("Too far from confirmed uniform material")
    draw=ids[np.arange(len(ids)),rng.integers(0,ids.shape[1],len(ids))]
    source=ii[draw]
    patch=rows[source].copy()
    local_tone=np.median(obs[ids],axis=1)
    color=.60*bg+.40*local_tone+.40*np.clip(obs[draw]-local_tone,-.055,.055)
    if uniform:
        # Transfer aligned colour variations from local material patches.
        # Moving small groups together keeps the same spatial noise scale.
        bins=np.floor(q/(cell*6)).astype(int)
        tiles, label=np.unique(bins,axis=0,return_inverse=True)
        anchors=reference.query((tiles+.5)*cell*6,k=24)[1]
        centers=chart[anchors[np.arange(len(tiles)),rng.integers(24,size=len(tiles))]]
        shifted=q-(bins+.5)*cell*6+centers[label.reshape(-1)]
        tex=reference.query(shifted,k=1)[1]
        # A robust low-frequency illumination field avoids dragging a dark
        # contact shadow across a whole patch via nearest-neighbour extension.
        basis=np.column_stack((chart,np.ones(len(chart))))
        bias=np.vstack((np.zeros((2,3)),bg))
        for _ in range(4):
            residual=np.linalg.norm(obs-basis@bias,axis=1)
            width=max(.015,float(np.median(residual)*2.5))
            weights=1/(1+np.square(residual/width))
            bias=np.linalg.lstsq(basis*weights[:,None],obs*weights[:,None],rcond=None)[0]
        def tone(coords):
            return bg+np.clip(np.column_stack((coords,np.ones(len(coords))))@bias-bg,-.035,.035)
        base=tone(q)
        fine=obs[tex]-tone(chart[tex])
        color=base+.38*np.clip(fine,-.042,.042)
        source=ii[tex]
        patch=rows[source].copy()
    set_dc(patch,np.clip(color,0,1))
    if len(edits):
        base=np.median(obs[reference.query(p[edits,:2],k=9)[1]],axis=1)
        corrected_rgb=tone(p[edits,:2]) if uniform else .6*bg+.4*base
        set_dc(corrected,np.clip(corrected_rgb,0,1))
    for k in rows.dtype.names:
        if k.startswith("f_rest_"):
            corrected[k]*=.04
            patch[k]=.04*np.clip(patch[k],-.10,.10)
    pos=frame.center+(q+rng.uniform(-.12,.12,q.shape)*cell) @ frame.axes[:,:2].T*frame.radius
    for i,k in enumerate("xyz"):
        patch[k]=pos[:,i]
        patch["scale_"+str(i)]=np.log(frame.radius*cell*(.78 if i<2 else .075))
    rot=Rotation.from_matrix(frame.axes).as_quat()[[3,0,1,2]]
    for i in range(4):
        patch["rot_"+str(i)]=rot[i]
    patch["opacity"]=2.4
    validate(patch)
    if np.any(protected[extra]) or np.any(protected[edits]) or np.any((members | protected)[source]):
        raise RuntimeError("Unexpected edit outside scope")
    info=dict(targets=len(targets), target_rows=int(members.sum()), extra=len(extra), edits=len(edits),
              added=len(patch), support_color=bg.tolist(), support_coverage=float(consistent.mean()),
              space="source", frame=frame.export(),uniform=uniform,review_required=True)
    return Proposal(patch,extra,edits,corrected,info,source)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ply",type=Path,required=True)
    p.add_argument("--rows",type=Path,required=True,nargs="+")
    p.add_argument("--protect-rows",type=Path,required=True)
    p.add_argument("--center",type=float,nargs=3,required=True)
    p.add_argument("--normal",type=float,nargs=3,required=True)
    p.add_argument("--radius",type=float,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reviewed-flat-surface",required=True,action="store_true")
    p.add_argument("--uniform",action="store_true",help="Only use on confirmed plain and uncluttered surfaces")
    args=p.parse_args()
    rows=load(args.ply)
    masks=[mask(x,len(rows)) for x in args.rows]
    protect=mask(args.protect_rows,len(rows))
    f=Footprint.make(args.center,args.normal,args.radius)
    rec=joint(rows,masks,protect,f,uniform=args.uniform)
    args.out.mkdir(parents=True,exist_ok=False)
    union=np.logical_or.reduce(masks)
    data=rec.compose(rows,union)
    save(args.out/"background.ply",data)
    save(args.out/"patch.ply",rec.patch)
    np.savez_compressed(args.out/"delta.npz",removed=np.flatnonzero(union),extra=rec.extra,
                        edited=rec.edited,recolored=rec.recolored,donors=rec.donor_ids)
    if not np.array_equal(load(args.out/"background.ply"),data):
        raise ValueError("Candidate readback mismatch")
    info=dict(rec.info,source_sha256=source_digest(args.ply))
    (args.out/"review.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(json.dumps(info))


if __name__=="__main__":
    main()
