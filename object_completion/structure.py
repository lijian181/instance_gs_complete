"""Directionally continue aligned texture bands from visible opposing rim strips.

This module samples only front-side retained Gaussians outside the requested
region. All distances used for band alignment are normalized by the chart size.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .ply import C0, DC, SCALE, ROT, alpha, matrix, validate_dtype, xyz


def axial_colors(rows, roi):
    """View each SH at the center of the front hemisphere (camera to point)."""
    color = .5 + C0 * matrix(rows, DC)
    degree = min(validate_dtype(rows.dtype),3)
    if degree:
        # On a signed coordinate axis the mixed monomials vanish.
        x,y,z = np.eye(3)[roi.axis] * -roi.sign
        basis = np.array([-.488602512*y, .488602512*z, -.488602512*x,
                          0., 0., .315391565*(3*z*z-1), 0., .546274215*(x*x-y*y),
                          .59004359*y, 0., .457045799*y, .37317633*z*(5*z*z-3),
                          .457045799*x, 0., -.59004359*x])
        n = (degree+1)**2-1
        width = (validate_dtype(rows.dtype)+1)**2-1
        for c in range(3):
            channels = [f"f_rest_{c*width+j}" for j in range(n)]
            color[:,c] += matrix(rows,channels) @ basis[:n]
    return np.maximum(color,0.)


def _render_strip(rows, roi, uv, heights, axis, sign, resolution):
    # axis indicates the seam normal, while the profile runs along 1-axis.
    select = (sign*uv[:,axis] > .5) & (sign*uv[:,axis] < .84)
    select &= (np.abs(uv[:,1-axis]) < .66) & (heights>0)
    order = np.flatnonzero(select)
    if len(order)<8:
        return np.zeros((resolution,4))
    order = order[np.argsort(-heights[order])]
    rows = rows[order]
    xy = uv[order]
    colors = axial_colors(rows,roi)
    opacity = alpha(rows)
    limits = np.subtract(roi.hi,roi.lo)
    rot = Rotation.from_quat(matrix(rows,ROT)[:,[1,2,3,0]]).as_matrix()
    basis = rot[:,roi.tangents,:] * np.exp(np.clip(matrix(rows,SCALE),-30,30))[:,None,:]
    basis /= limits[None,:,None]
    cov = basis @ basis.swapaxes(1,2) + (.34/resolution**2)*np.eye(2)
    inv = np.linalg.pinv(cov, hermitian=True)
    lines = np.array([.52,.545,.58,.62]) * sign
    grid = (np.arange(resolution)+.5)/resolution-.5
    x,y = np.meshgrid(lines,grid)
    xyq = np.stack([x,y],axis=-1).reshape(-1,2)
    if axis==1:
        xyq = xyq[:,::-1]
    color = np.zeros((len(xyq),3))
    trans = np.ones(len(xyq))
    # Batched front-to-back alpha compositing. Memory bound is independent
    # of scene size, and no screen-space readback of the test camera is needed.
    for first in range(0,len(order),512):
        sl = slice(first,first+512)
        delta = xy[sl,None,:]-xyq[None,:,:]
        q = np.einsum("nka,nab,nkb->nk",delta,inv[sl],delta)
        a = np.minimum(.999,opacity[sl,None]*np.exp(-.5*np.maximum(q,0.)))
        a[a<1/255] = 0.
        t = np.cumprod(1.-a,axis=0)
        a[1:] *= t[:-1]
        color += trans[:,None] * (a.T @ colors[sl])
        trans *= t[-1]
        if trans.max() < 1.e-4:
            break
    a = (1-trans).reshape(resolution,-1)
    color = color.reshape(resolution,-1,3)
    strip_weight = np.array([.38,.3,.22,.10])
    coverage = a @ strip_weight
    mean = np.einsum("ikc,k->ic",color,strip_weight)/np.maximum(1e-7,coverage[:,None])
    return np.column_stack((np.clip(mean,0,1),coverage))


def _aligned(l, r):
    """Find a shear between opposite edges without rewarding flat or sparse pairs."""
    n = len(l)
    traces = []
    for edge in [l,r]:
        lum = edge[:,:3] @ np.array([.299,.587,.114])
        a = edge[:,3]
        def blur(width):
            return gaussian_filter1d(lum*a,width)/np.maximum(1.e-7,gaussian_filter1d(a,width))
        traces.append(blur(1.15)-blur(7.))
    best = None
    for shift in range(-n//10,n//10+1):
        start = max(0,-shift)
        end = min(n,n-shift)
        u, v = slice(start,end),slice(start+shift,end+shift)
        w = np.minimum(l[u,3],r[v,3])
        if (w>.38).sum() < .35*n:
            continue
        x,y = traces[0][u],traces[1][v]
        w = w/np.maximum(w.sum(),1.e-8)
        sx = np.sqrt(np.sum(w*x*x))
        sy = np.sqrt(np.sum(w*y*y))
        if min(sx,sy)<.015:
            continue
        score = np.sum(w*x*y)/(sx*sy) - 1.25*abs(shift)/n
        if best is None or score>best[0]:
            best = (score,shift)
    return best


def detect(observed, roi, resolution=96):
    p = xyz(observed)
    uv = (p[:,roi.tangents]-np.add(roi.lo,roi.hi)*.5)/np.subtract(roi.hi,roi.lo)
    h = (p[:,roi.axis]-roi.gate)*roi.sign
    choices=[]
    for axis in (0,1):
        left,right = [_render_strip(observed,roi,uv,h,axis,s,resolution) for s in (-1,1)]
        pair = _aligned(left,right)
        if pair is not None and pair[0]>.30:
            choices.append((pair[0],axis,pair[1],left,right))
    return max(choices,key=lambda x:x[0]) if choices else None


def continue_lines(patch, roi, model, detail=False):
    score,axis,shift,left,right = model
    uv = (xyz(patch)[:,roi.tangents]-np.add(roi.lo,roi.hi)*.5)/np.subtract(roi.hi,roi.lo)
    n = len(left)
    t = uv[:,axis]+.5
    k = (uv[:,1-axis]+.5)*n-.5
    i, j = k-shift*t, k+shift*(1-t)
    def trace(edge, index):
        smooth = gaussian_filter1d(edge, .45 if detail else .85,axis=0)
        return np.column_stack([np.interp(index,np.arange(n),s) for s in smooth.T])
    l,r = trace(left,i), trace(right,j)
    valid = (np.minimum(i,j)>=0) & (np.maximum(i,j)<=n-1)
    support = np.minimum(l[:,3],r[:,3])
    track = (1-t[:,None])*l[:,:3] + t[:,None]*r[:,:3]
    if detail:
        # Restore contrast only where both visible edge traces agree on
        # high-frequency direction. Do not paint one-sided marks across a part.
        def band(edge,index):
            low = gaussian_filter1d(edge[:,:3],2.3,axis=0)
            high = edge[:,:3]-low
            return np.column_stack([np.interp(index,np.arange(n),s) for s in high.T])
        dl,dr=band(left,i),band(right,j)
        agree=(dl*dr)>0
        edge=np.sign(dl)*np.minimum(abs(dl),abs(dr))
        track=np.clip(track+.85*np.where(agree,edge,0),0.,1.)
    base = np.clip(axial_colors(patch,roi),0,1)
    amount = valid * np.clip((score-.22)/.32,0,.95) * np.clip(support/.65,0,1)
    # Impose a matched stripe in the outward direction. Keep angular variations
    # finite and attenuate unmatched donor reflectance in the synthesized line.
    if detail:
        amount = np.clip(amount*1.24,0.,.97)
    color = base + amount[:,None]*(track-base)
    for key in patch.dtype.names:
        if key.startswith("f_rest_"):
            patch[key] *= 1-(.12 if detail else .6)*amount
    correction = (color-axial_colors(patch,roi))/C0
    for j,key in enumerate(DC):
        patch[key] += correction[:,j]
    return dict(correlation=float(score), axis=int(axis), shift=int(shift),
                transfer_fraction=float((amount>.1).mean()))
