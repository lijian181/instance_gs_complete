"""Support-plane recovery and reversible removal in the original Gaussian row space.

A proposal is a visual hypothesis. A color or height statistic cannot identify true
free space behind an object. Give the algorithm explicit protection masks for slots,
nearby parts, and fixed features. Unsupported inputs return no change via Unsupported.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment

from .ply import xyz, opacity, dc, set_dc, validate, fields
from .probe import sh_rgb
from .repair import Footprint, Unsupported, repair, forbidden


def _bool(a, n):
    a = np.asarray(a)
    if a.ndim != 1 or len(a) != n or a.dtype != np.bool_:
        raise ValueError("Expected a Boolean per original Gaussian")
    return a


@dataclass
class Proposal:
    patch: np.ndarray
    extra: np.ndarray
    edited: np.ndarray
    recolored: np.ndarray
    info: dict
    donor_ids: np.ndarray

    def compose(self, rows, member):
        keep = ~_bool(member, len(rows))
        keep[self.extra] = False
        if not keep[self.edited].all():
            raise ValueError("Conflicting source rows")
        n = int(keep.sum())
        out = np.empty(n + len(self.patch), rows.dtype)
        out[:n] = rows[keep]
        out[np.searchsorted(np.flatnonzero(keep), self.edited)] = self.recolored
        out[n:] = self.patch
        return out


def _sample(rows, count, rng):
    return rows if len(rows) <= count else rows[rng.choice(len(rows), count, replace=False)]


def _planes(points, eps, rng, n_trials, limit):
    """Score randomized triplets by narrow band mass, then shrink the inlier band."""
    if len(points) < 100:
        return []
    x = _sample(points, 10000, rng)
    a, b, c = x[rng.integers(0, len(x), (n_trials, 3))].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 10 * eps**2
    normals = normals[good] / lengths[good, None]
    offset = np.sum(a[good]*normals, axis=1)
    score = np.zeros(len(offset))
    for i in range(0, len(offset), 64):
        e = abs(x @ normals[i:i+64].T - offset[i:i+64])
        score[i:i+64] = (e < eps).sum(0) + .5*(e < .32*eps).sum(0)
    result = []
    for k in np.argsort(-score):
        n, d = normals[k], offset[k]
        if score[k] < max(60, .022*len(x)):
            break
        if any(abs(n@v) > .985 and abs(d-np.sign(n@v)*b0) < 4*eps for v,b0 in result):
            continue
        for band in (1.25, .8, .48):
            pts = x[abs(x @ n-d) < eps*band]
            if len(pts) < 50:
                break
            n = np.linalg.eigh(np.cov(pts.T))[1][:,0]
            d = np.median(pts @ n)
        if len(pts) >= 50:
            result.append((n, d))
        if len(result) == limit:
            break
    return result


class Scene:
    """Cache the spatial index and dominant support hypotheses per immutable scene.

    Exclude all known mobile instances from support discovery. The support argument
    may additionally restrict support and reference material to a semantic layer.
    """
    def __init__(self, rows, exclude, support=None, seed=42):
        self.rows = rows
        self.exclude = _bool(exclude, len(rows)).copy()
        self.p = xyz(rows)
        self.alpha = opacity(rows)
        self.valid = (self.alpha >= .12) & ~self.exclude
        if support is not None:
            self.valid &= _bool(support, len(rows))
        self.tree = cKDTree(self.p)
        self.seed = seed
        rng = np.random.default_rng(seed)
        ids = _sample(np.flatnonzero(self.valid), 42000, rng)
        if len(ids) < 160:
            self.planes = []
            return
        sample = self.p[ids]
        self.origin = np.median(sample, axis=0)
        sample = sample - self.origin
        self.span = float(np.quantile(np.linalg.norm(sample, axis=1), .84))
        if self.span < 1e-10:
            self.planes = []
            return
        self.planes = [(v, d*self.span + v@self.origin)
                       for v,d in _planes(sample/self.span, .015, rng, 960, 10)]


def _sectors(uv):
    a = np.arctan2(uv[:,1], uv[:,0])
    return int(np.count_nonzero(np.histogram(a, 12, (-np.pi, np.pi))[0] >= 3))


def split_islands(scene, labels):
    """Review-only proposal for independently verified, separated objects.

    Input: name -> Boolean source row mask. Returns a *copy* of the masks and
    diagnostics. Never move rows outside the supplied union. This exploratory
    procedure must not be used in stacks, for disjoint parts, or on unverified
    instance identities. Run the original labels as a separate control.
    """
    n = len(scene.rows)
    names = list(labels)
    if len(names) < 2 or not scene.planes:
        raise Unsupported("No shared plane or no neighboring instance")
    known = np.full(n, -1, int)
    for i, name in enumerate(names):
        m = _bool(labels[name],n)
        if np.any(known[m] != -1):
            raise ValueError("Overlapping source masks")
        known[m] = i
    rows = np.flatnonzero(known>=0)
    if not scene.exclude[rows].all() or len(rows)<100:
        raise Unsupported("Unreliable instance evidence")
    obj = scene.p[rows]
    normal, offset = scene.planes[0]
    if np.median(obj@normal)<offset:
        normal, offset = -normal,-offset
    axis = Footprint.make(normal*offset,normal,1.)
    q = axis.project(obj)
    h = np.quantile(q[:,2],.85)
    if h<=0 or np.quantile(q[:,2],.25)<0:
        raise Unsupported("Ambiguous support")
    uv = q[:, :2]
    nearby = cKDTree(uv).query(uv,k=2)[0][:,1]
    spacing = max(float(h)/36, float(np.median(nearby)))
    lo,hi = np.quantile(q[:,:2],[.001,.999],axis=0)
    spacing = max(float(spacing),float(max(hi-lo))/600)
    size = np.ceil((hi-lo)/spacing).astype(int) + 13
    xy = np.floor((q[:,:2]-lo)/spacing+6).clip(-1,650).astype(int)
    valid = np.all((xy>=0)&(xy<size),axis=1)
    evidence = valid & (scene.alpha[rows]>=.1) & (q[:,2]>.15*h)
    grid = np.zeros(tuple(size),int)
    np.add.at(grid,tuple(xy[evidence].T),1)
    # Small outlying splats cannot bridge two dense silhouettes.
    count = ndimage.uniform_filter(grid.astype(float),size=3)*9
    occ = ndimage.binary_closing(count>=4,iterations=1)
    occ = ndimage.binary_opening(occ,iterations=1)
    islands,_ = ndimage.label(occ)
    blobs = np.bincount(islands.ravel())[1:]
    if len(blobs)<len(names):
        raise Unsupported("No independent component for every part")
    best = np.argsort(-blobs)[:len(names)]
    islands = np.where(np.isin(islands,best+1),islands,0)
    if min(blobs[best])<25:
        raise Unsupported("Fragmented footprints")
    dist, closest = ndimage.distance_transform_edt(islands==0,return_indices=True)
    xy0 = tuple(xy.clip(0,size-1).T)
    component = islands[tuple(closest)][xy0]
    local = valid & (dist[xy0]<=6)
    assignment = np.zeros((len(names),len(names)),int)
    for i,k in enumerate(best):
        assignment[i] = np.bincount(known[rows[local & (component==k+1)]],minlength=len(names))
    _,col = linear_sum_assignment(-assignment)
    new = known[rows].copy()
    for i,k in enumerate(best):
        cluster = local & (component==k+1)
        if assignment[i,col[i]] < .52*cluster.sum():
            raise Unsupported("Ambiguous majority label on a component")
        new[cluster] = col[i]
    flags = {name: np.zeros(n,bool) for name in names}
    for i,name in enumerate(names):
        flags[name][rows[new==i]] = True
    info = dict(labels=names, components=assignment.tolist(), selected=col.tolist(),
                reassigned=int(np.sum(new!=known[rows])), review_required=True)
    return flags,info


def _anchor(scene, obj, protected):
    """Seek a plane with extent beyond the object, on one side of its volume."""
    rng = np.random.default_rng(scene.seed)
    o = np.median(obj, axis=0)
    r = float(np.quantile(np.linalg.norm(obj-o, axis=1), .78))
    if r < 1e-9:
        raise Unsupported("Degenerate extent")
    ids = np.asarray(scene.tree.query_ball_point(o, 7*r), dtype=int)
    ids = ids[scene.valid[ids] & ~protected[ids]]
    if len(ids) < 160:
        raise Unsupported("No independent support near the object")
    local = (scene.p[_sample(ids, 35000, rng)]-o)/r
    target = (_sample(obj, 6000, rng)-o)/r
    # Global evidence is important when much of the nearby context is clutter.
    planes = [(n, (d-n@o)/r) for n,d in scene.planes]
    planes.extend(_planes(local, .055, rng, 450, 8))
    best = None
    for n,d in planes:
        if d > 0:
            n, d = -n, -d
        if not 0 < -d < 2.3:
            continue
        heights = target @ n-d
        lo, md, hi = np.quantile(heights, [.04, .5, .97])
        # Objects sitting on the top of a stack lack a contact with the base plane.
        if lo < -.21 or lo > 1.2 or md < .14 or hi < .28:
            continue
        uv3 = local - (local@n)[:,None]*n
        rho = np.linalg.norm(uv3, axis=1)
        broad = local[(rho >= 1.25) & (rho < 6.7)]
        if len(broad) < 160:
            continue
        # Test one-sided support, then refit against distant annular data.
        # A diffuse depth slab does not constitute a plane.
        for width in (.115, .080, .053):
            inliers = broad[abs(broad @ n-d) <= width]
            if len(inliers) < 100:
                break
            values, vectors = np.linalg.eigh(np.cov(inliers.T))
            v = vectors[:,0]
            if values[1] < .14 or abs(v@n) < .99:
                break
            n = v if v@n > 0 else -v
            d = np.median(inliers@n)
        else:
            h = abs(broad @ n-d)
            count = int((h <= .055).sum())
            ratio = count / max(1, (h < .20).sum())
            if count < 100 or ratio < .41:
                continue
            center = o + d*r*n
            f = Footprint.make(center,n,r)
            plane_uv = (broad[h <= .055] @ f.axes)[:, :2]
            sectors = _sectors(plane_uv)
            gap = np.quantile(target@n-d, .04)
            # For a partial object an unobserved lower edge is not necessarily
            # the actual contact point. Permit a projected (non-contact)
            # hypothesis only on a very well supported, broad common plane.
            # A later test rules out intervening protected components.
            projected = gap > .34
            if (gap < -.20 or gap > 1.1 or sectors < 10 or -d <= .12 or
                    (projected and (count < 280 or ratio < .54 or sectors < 11))):
                continue
            score = count**.42 * ratio * (sectors/12)**2 / (1.+abs(gap)*3.)
            if best is None or score > best[0]:
                best = score, f, dict(projected=bool(projected), annular_inliers=count, concentration=float(ratio),
                                      contact_gap=float(gap), sectors=sectors)
    if best is None:
        raise Unsupported("Insufficient planar and one-sided contact evidence")
    return best[1:]


def _domain(q, step, margin):
    """Reconstruct sampled silhouettes. Keep measured openings unless sub-spacing."""
    size = 255
    k = size//2
    def index(uv):
        return np.floor(uv/step + k + .5).astype(int)
    def raster(uv):
        t = index(uv)
        t = t[np.all((t>=0)&(t<size),axis=1)]
        mask = np.zeros((size,size),bool)
        mask[t[:,0],t[:,1]] = True
        return mask
    def lookup(mask, uv):
        t = index(uv)
        valid = np.all((t>=0)&(t<size),axis=1)
        y = np.zeros(len(t),bool)
        y[valid] = mask[t[valid,0],t[valid,1]]
        return y
    base = raster(q)
    occ = ndimage.binary_closing(base, iterations=margin)
    occ |= base
    labels, n = ndimage.label(occ)
    counts = np.bincount(labels.ravel())
    if n == 0 or counts[1:].max() < 45:
        raise Unsupported("Fragmented or unresolved object silhouette")
    main = labels == counts[1:].argmax()+1
    if (base & main).sum() / max(1,base.sum()) < .60:
        raise Unsupported("Disconnected silhouette. Confirm instance identity")
    # Fill only tiny enclosed sampling pinholes.
    holes, _ = ndimage.label(~main)
    main |= np.bincount(holes.ravel())[holes] <= 32
    return main, raster, lookup, lambda mask: (np.argwhere(mask)-k)*step


def _material(scene, ids, uv, height, frame, domain, avoid, indexer):
    """Near-field, surface-oriented material estimation with area-balanced votes.

    Raw point counts can be dominated by dense high-frequency markings, low
    opacity fragments or a backing surface. First sort splats by height inside
    a small projected cell. Keep one front-facing radiance sample per cell.
    """
    dist = ndimage.distance_transform_edt(~domain)
    eligible = (dist>=5) & (dist<=48) & ~avoid
    ring = np.flatnonzero((height > -.15) & (height < .24) & indexer(eligible,uv))
    if len(ring)<100:
        raise Unsupported("No material reference")
    q = uv[ring]
    grid = np.floor(q*24).astype(int)
    key = grid[:,0]*512+grid[:,1]
    # Frontmost visible center in each cell. Downweight translucent floaters.
    rank = height[ring] + .07*scene.alpha[ids[ring]]
    order = np.lexsort((-rank,key))
    i = order[np.r_[True,np.diff(key[order])!=0]]
    src = ids[ring[i]]
    q = q[i]
    h = height[ring[i]]
    color = np.clip(sh_rgb(scene.rows[src],-frame.axes[:,2]),0,1)
    # Prefer a consensus across adjacent cells, instead of the single largest
    # color bin, which often clips at white/black under overexposure.
    if len(q)<60:
        raise Unsupported("Insufficient surface coverage")
    near = cKDTree(q).query(q,k=7)[1]
    smooth = np.median(color[near],axis=1)
    candidate = np.round(smooth*8)/8
    centers = np.unique(candidate,axis=0)
    # Moderate radial distance bias favors the same material beside the hole.
    radii = np.linalg.norm(q,axis=1)
    weights = 1/np.maximum(.65,radii)**1.6
    cost = [np.sum(weights*np.maximum(0.,1.-np.linalg.norm(smooth-c,axis=1)/.21))
            for c in centers]
    mean = centers[int(np.argmax(cost))]
    inlier = np.linalg.norm(smooth-mean,axis=1)<.20
    coverage = _sectors(q[inlier])
    if inlier.sum() < 55 or coverage < 7 or inlier.mean()<.20:
        raise Unsupported("No coherent support material")
    center = np.median(smooth[inlier],axis=0)
    keep = inlier & (np.linalg.norm(color-center,axis=1) < .22)
    if keep.sum()<32:
        raise Unsupported("Weak front-facing material")
    return src[keep], q[keep], center, coverage, color[keep], float(np.median(h[keep]))


def _seed(rows, donors, source_uv, center_color, donor_rgb, frame, xy, pitch, rng):
    _, sel = cKDTree(source_uv).query(xy,k=12)
    reference = donors[sel]
    # Transfer true high-frequency deviations, but attenuate outliers and
    # directional illumination from elsewhere in the scene.
    k = rng.integers(12,size=len(xy))
    picked = reference[np.arange(len(xy)),k]
    patch = rows[picked].copy()
    surround = np.median(donor_rgb[sel],axis=1)
    source = donor_rgb[sel[np.arange(len(xy)),k]]
    base = .55*surround+.45*center_color
    color = base + .45*np.clip(source-surround,-.085,.085)
    set_dc(patch,np.clip(color,0,1))
    for key in rows.dtype.names:
        if key.startswith("f_rest_"):
            patch[key] = .08*np.clip(patch[key],-.095,.095)
    offsets = (xy + rng.uniform(-.12,.12,xy.shape)*pitch) @ frame.axes[:,:2].T
    for i,key in enumerate('xyz'):
        patch[key] = frame.center[i] + offsets[:,i]*frame.radius
        patch["scale_"+str(i)] = np.log(pitch*frame.radius*(.76 if i < 2 else .08))
    quat = Rotation.from_matrix(frame.axes).as_quat()[[3,0,1,2]]
    for i in range(4):
        patch["rot_"+str(i)] = quat[i]
    patch["opacity"] = 2.2
    return patch, picked


def _silhouettes(points, grid, uvgrid):
    """Fit a robust cylinder in the projected plane for isolated solid parts.

    The slab normals run around the local plane so a tilted rectangular box is
    not forced into an axis-aligned box. The outer shell is a halo for filtering
    object-like splats, not permission to erase a whole spatial box.
    """
    theta = np.arange(24)*np.pi/24
    axes = np.column_stack((np.cos(theta),np.sin(theta)))
    q = uvgrid(np.ones_like(grid))
    silhouette = np.zeros(len(q),bool)
    halo = np.zeros_like(silhouette)
    # A global envelope models the footprint under the body. Sub-bands add
    # thin protrusions which the global trimmed limits would otherwise skip.
    edges = np.quantile(points[:,2], [0., .3, .65, 1.])
    groups = [points]
    for lo,hi in zip(edges,edges[1:]):
        layer = points[(points[:,2]>=lo)&(points[:,2]<=hi)]
        if len(layer)>=100:
            groups.append(layer)
    proj = q @ axes.T
    for group in groups:
        limits = np.quantile(group[:,:2] @ axes.T,[.004,.996],axis=0)
        silhouette |= np.all((proj >= limits[0]-.12)&(proj <= limits[1]+.12),axis=1)
        halo |= np.all((proj >= limits[0]-.23)&(proj <= limits[1]+.23),axis=1)
    return silhouette.reshape(grid.shape),halo.reshape(grid.shape)


def _polish(scene, ids, coord, area, skin, elevated, edits, bg, frame):
    """Limit outliers over a cone of view directions in a confirmed footprint.

    View-dependent low-albedo streaks may have a perfectly ordinary DC term.
    Keep geometry and opacity, damp the illumination of only those rows whose
    radiance is inconsistent with the adjacent support across virtual views.
    """
    h = coord[:,2]
    zone = (~elevated) & (h>=-.22) & (h<.22) & (area|skin)
    idx = np.flatnonzero(zone)
    if not len(idx):
        return edits
    selected = scene.rows[ids[idx]]
    a,b,n = frame.axes.T
    deviation = np.zeros(len(idx))
    for axis in [n, n+.75*a, n-.75*a, n+.75*b, n-.75*b]:
        rgb = sh_rgb(selected,-axis/np.linalg.norm(axis))
        deviation = np.maximum(deviation,np.max(abs(rgb-bg),axis=1))
    # A narrow shell gets a stricter threshold than the body interior.
    sigma = np.exp(np.clip(fields(selected,"scale",3),-50,50)).max(1)/frame.radius
    trigger = np.where(area[idx],.045,.115)
    outlier = (deviation > trigger) | ((sigma > .06) & (deviation > .04))
    proposal = edits.copy()
    proposal[idx[outlier]]=True
    return proposal


def propose(scene, member, protected=None, solid=False, polish=False):
    """Generate an auditable hypothesis. No source data is modified."""
    rows, xyz0 = scene.rows, scene.p
    member = _bool(member, len(rows))
    if (member & ~scene.exclude).any():
        raise ValueError("Scene.exclude must contain this member")
    if solid and protected is None:
        raise ValueError("Explicitly supply protection for a reviewed solid")
    if polish and not solid:
        raise ValueError("Radiance cleanup requires a confirmed solid")
    protected = (scene.exclude & ~member) if protected is None else (
        _bool(protected, len(rows)) | (scene.exclude & ~member))
    if (member & protected).any():
        raise ValueError("Instance overlaps protected rows")
    target = np.flatnonzero(member & (scene.alpha>.09))
    if len(target)<100:
        raise Unsupported("Insufficient observation")
    frame, details = _anchor(scene,xyz0[target],protected)
    local = np.asarray(scene.tree.query_ball_point(frame.center, 6.1*frame.radius),dtype=int)
    p = frame.project(xyz0[local])
    h, uv = p[:,2], p[:,:2]
    obj = p[member[local] & (scene.alpha[local]>.09)]
    obj = obj[(np.linalg.norm(obj[:,:2],axis=1)<2.6) & (obj[:,2] > -.2)]
    if len(obj)<90:
        raise Unsupported("Object not near support")
    cap = np.quantile(obj[:,2],.998) + .20
    step = 1/48.
    domain, raster, lookup, uvgrid = _domain(obj[:,:2],step,6)
    # Reserve neighboring instances and known openings in UV as well as row space.
    keep_mask = protected[local] & (h >= -.15) & (h <= cap)
    avoid = np.zeros_like(domain)
    if keep_mask.any():
        occupied = raster(uv[keep_mask])
        adjacent = ndimage.convolve(occupied.astype(np.int32),np.ones((5,5),int)) >= 6
        avoid = occupied | ndimage.binary_dilation(adjacent,iterations=2)
    protected_count = int(np.sum(domain&avoid))
    if details["projected"] and protected_count>.04*domain.sum():
        raise Unsupported("Projected support overlaps another protected instance")
    # Scale padding to the observed outline. Keep empty apertures and a mask
    # of all neighboring objects. Heights below the plane stay intact.
    domain = ndimage.distance_transform_edt(~domain)<=5.5
    halo = domain
    if solid:
        main_samples = obj[lookup(domain,obj[:,:2])]
        if len(main_samples)<80:
            raise Unsupported("Inadequate main component")
        envelope,halo = _silhouettes(main_samples,domain,uvgrid)
        domain |= envelope
        # A protected center above the surface is already preserved by its
        # immutable row mask. Reserve its footprint on the *plane* only for
        # measured protected surface points. A different part hovering over
        # this patch should not stamp holes into the recovered support.
        projected_overlap = np.count_nonzero(domain & avoid)/domain.sum()
        protected_uv = uv[keep_mask]
        projected_instances = lookup(domain,protected_uv)
        n_other = int(projected_instances.sum())
        if projected_overlap>.10 and n_other > .25*len(obj):
            raise Unsupported("Solid envelope conflicts with protected region")
        avoid = raster(uv[protected[local] & (abs(h)<.065)])
        details.update(protected_projection_fraction=float(projected_overlap),
                       protected_above_footprint=n_other)
        if polish:
            border = (ndimage.distance_transform_edt(~domain) <= 9) & ~ndimage.binary_dilation(avoid,iterations=2)
    details.update(raw_protected_cells=protected_count)
    domain = domain & ~avoid
    halo = halo & ~avoid
    if domain.sum()<50:
        raise Unsupported("Missing patch is entirely protected")
    usable = scene.valid[local] & ~protected[local]
    target_color = np.median(np.clip(dc(rows[target]),0,1),axis=0)
    src, suv, bg, material_sectors, donor_rgb, face_h = _material(
        scene, local[usable], uv[usable], h[usable], frame, domain, avoid, lookup)
    contrast = float(np.linalg.norm(target_color-bg))
    near = ~member[local] & ~protected[local] & (h >= -.23) & (h <= cap)
    near &= np.linalg.norm(uv,axis=1)<2.7
    ids = local[near]
    coord = p[near]
    area = lookup(domain,coord[:,:2])
    rgb = np.clip(dc(rows[ids]),0,1)
    diff = np.linalg.norm(rgb-bg,axis=1)
    # Stay within the silhouette. Only non-coplanar remnants can be removed.
    # Keep possibly real surface rows, correcting outlier radiance in place.
    skin = lookup(halo,coord[:,:2])
    # A projected skin can include touching material; outside the core require
    # a radiance shift matching the object and high distance from the plane.
    similar = np.linalg.norm(rgb-target_color,axis=1)<diff+.14
    elevated = (coord[:,2]>max(.035,face_h+.015)) & area
    if solid:
        elevated |= skin & similar & (coord[:,2]>.065) & (diff>.15)
    extra = ids[elevated]
    surface = (~elevated) & area & (abs(coord[:,2])<.17)
    discolored = (diff>.09) & similar
    if solid:
        projected_color = np.clip(sh_rgb(rows[ids],-frame.axes[:,2]),0,1)
        optical_delta = np.linalg.norm(projected_color-bg,axis=1)
        # A DC value alone can miss strongly directional material cast.
        discolored |= (optical_delta>.16) & (np.linalg.norm(projected_color-target_color,axis=1)<optical_delta+.06)
    edits = surface & discolored
    if polish:
        edits = _polish(scene,ids,coord,area,skin|lookup(border,coord[:,:2]),elevated,edits,bg,frame)
    edited = ids[edits]
    recolored = rows[edited].copy()
    if len(edited):
        residual = .06 if polish else .12
        set_dc(recolored,np.clip(bg+residual*np.clip(dc(recolored)-bg,-.18,.18),0,1))
        for key in rows.dtype.names:
            if key.startswith("f_rest_"):
                if polish:
                    recolored[key] = .035*np.clip(recolored[key],-.12,.12)
                else:
                    recolored[key] *= .12
    # Don't cover an already observed intact support patch. Occupancy is
    # evaluated in the very thin layer of the estimated plane.
    known = surface & ~discolored & (abs(coord[:,2])<.035) & (scene.alpha[ids]>.55)
    occupied = raster(coord[known,:2])
    need = domain & ~occupied
    xy = uvgrid(need)
    if len(xy)<8:
        raise Unsupported("No uncovered pixels on the estimated layer")
    if len(xy)>26000:
        raise Unsupported("Excessive footprint")
    patch, donor_ids = _seed(rows,src,suv,bg,donor_rgb,frame,xy,step,np.random.default_rng(scene.seed))
    validate(patch)
    info = dict(center=frame.center.tolist(), normal=frame.axes[:,2].tolist(), solid=solid, polish=polish,
                radius=frame.radius, diagnostics=dict(**details, material_sectors=material_sectors,
                material_median=bg.tolist(), object_median=target_color.tolist(),
                contrast=contrast, face_height=face_h, patch_count=len(patch), extra_count=len(extra),
                edited_count=len(edited), protected_cells=int(avoid.sum()),
                footprint_cells=int(domain.sum()), observed_cells=int((domain&occupied).sum())),
                review_required=True)
    return Proposal(patch,extra,edited,recolored,info,donor_ids)


def repair_controlled(observed, frame, protect=(), method="conservative"):
    """Upgrade a confirmed circular R1 holdout, without the deleted splats.

    Start from its geometric donor. Compare DC chroma with local, scale-matched
    examples outside the edit and with the spread of chroma in that reference.
    Require spatial agreement before correcting an anomaly. Suppress appearance
    outliers from copying splats with very different spatial support.
    """
    r1 = repair(observed, frame, mode="patch", clean=True, protect=protect)
    if method not in {"baseline", "conservative", "adaptive", "texture"}:
        raise ValueError("Unknown circular repair method")
    if method=="baseline":
        return np.concatenate((r1.background,r1.patch))
    if method=="texture":
        return _texture(observed,frame,protect,r1)
    background = r1.background.copy()
    uv = frame.project(xyz(observed))[:, :2]
    r = np.linalg.norm(uv, axis=1)
    usable = ~forbidden(uv,protect)
    source = np.flatnonzero(usable & (r >= 1.65))
    active = np.flatnonzero(usable & (r >= 1) & (r < 1.60))
    patch = r1.patch.copy()
    if len(source) < 50 or len(active) < 10:
        return np.concatenate((background,patch))
    rgb = np.clip(dc(observed),0,1)
    scales = np.sort(fields(observed,"scale",3)-np.log(frame.radius),axis=1)
    features = np.column_stack((uv, .16*scales, .50*opacity(observed)))
    nn = cKDTree(features[source])
    ids = source[nn.query(features[active],k=23)[1]]
    ref = rgb[ids]
    expect = np.median(ref,axis=1)
    colors = rgb[active]
    delta = colors-expect
    # A cast changes channel differences, even on multi-material textured rims.
    chroma = delta-delta.mean(axis=1,keepdims=True)
    ref_chroma = ref-ref.mean(axis=2, keepdims=True)
    spread = np.median(np.abs(ref_chroma-np.median(ref_chroma, axis=1,keepdims=True)),axis=1)
    chroma_noise = .035 + np.linalg.norm(spread,axis=1)
    has_cast = np.linalg.norm(chroma,axis=1)>2.3*chroma_noise
    chroma_unit = chroma / np.maximum(np.linalg.norm(chroma,axis=1,keepdims=True),1e-8)
    dist, neighbors = cKDTree(uv[active]).query(uv[active],k=min(21,len(active)))
    peer = (np.sum(chroma_unit[neighbors]*chroma_unit[:,None],axis=2)>.75)
    nearby = dist<.32
    same = nearby & peer & has_cast[neighbors]
    trusted = has_cast & (same.sum(1)>=np.maximum(3,.45*nearby.sum(1)))
    if method=="conservative":
        # A large spread in the exterior indicates structured materials or
        # sparse floaters. Do not smooth their SH or infer a new white balance.
        material = np.median(rgb[source],axis=0)
        spread = np.quantile(np.linalg.norm(rgb[source]-material,axis=1),.75)
        if spread>.18:
            return np.concatenate((r1.background,r1.patch))
        # Do not re-correct rows already treated by the first estimator.
        trusted[np.isin(active,r1.edited_rows)]=False
        trusted &= (np.linalg.norm(chroma,axis=1)>3*chroma_noise)
    if trusted.any():
        # Estimate the cast from neighboring splats; retain existing fine detail.
        bias = np.nanmedian(np.where(same[trusted,:,None],delta[neighbors[trusted]],np.nan),1)
        restored = .75*(colors[trusted]-bias) + .25*expect[trusted]
        set_dc(background,np.clip(restored,0,1),active[trusted])
    # Continuous regularization toward the observed perimeter, with high
    # confidence SH/albedo variations left in place on low-disagreement areas.
    target_uv = frame.project(xyz(patch))[:,:2]
    rim = np.flatnonzero(usable & (r>1) & (r<2.0))
    if len(rim)>=16:
        rim_ids = rim[cKDTree(uv[rim]).query(target_uv,k=16)[1]]
        estimate = np.median(dc(background)[rim_ids],axis=1)
        donor = dc(patch)
        leverage = np.linalg.norm(donor-estimate,axis=1,keepdims=True)
        if method=="conservative":
            # Handle only highly anomalous donor texels on flat colors.
            estimate = np.broadcast_to(material, donor.shape)
            leverage = np.linalg.norm(donor-estimate,axis=1,keepdims=True)
            weight = .7*np.clip((leverage - max(.09,2*spread))/.16, 0., 1.)
        else:
            weight = .60*leverage / (.17+leverage)
        set_dc(patch,np.clip((1-weight)*donor+weight*estimate,0,1))
        for field in patch.dtype.names:
            if field.startswith('f_rest_'):
                patch[field] *= 1.-weight[:,0]*.7
    return np.concatenate((background,patch))


def _texture(observed, frame, protect, baseline):
    """Alternative for structured surfaces, evaluated separately from the default.

    A reference pupil sees the same angular directions on each donor. Match
    donor translations on the exterior annulus before making any patch write.
    Mix only the radiance of several compatible samples, keeping the selected
    single patch's covariances, positions, and opacity unchanged.
    """
    uv = frame.project(xyz(observed))[:,:2]
    radius = np.linalg.norm(uv,axis=1)
    reliable = ~forbidden(uv,protect) & (opacity(observed)>.06)
    edge = np.flatnonzero(reliable & (radius>=1.) & (radius<=1.34))
    source = np.flatnonzero(reliable & (radius>=1.65) & (radius<4.1))
    q = frame.project(xyz(baseline.patch))[:,:2]
    if len(edge)<12 or len(source)<64:
        return np.concatenate((baseline.background,baseline.patch))
    u, v, n = frame.axes.T
    rgb = np.stack([np.clip(sh_rgb(baseline.background,-a/np.linalg.norm(a)),0,1)
                    for a in (n,n+.65*u,n-.65*u,n+.65*v,n-.65*v)],axis=1)
    # Avoid using raw single-splat colors on very thin or overlapping surface
    # reconstructions. Compare medians of corresponding small neighborhoods.
    source_tree = cKDTree(uv[source])
    edge_color = np.median(rgb[edge[cKDTree(uv[edge]).query(uv[edge],k=5)[1]]],axis=1)
    candidates=[]
    for theta in np.linspace(0, 2*np.pi, 36,endpoint=False):
        center = 2.76*np.array([np.cos(theta),np.sin(theta)])
        distance,j = source_tree.query(uv[edge]+center,k=5)
        support = np.mean(distance[:,0]<.25)
        if support<.58:
            continue
        neighbors = np.median(rgb[source[j]],axis=1)
        discrepancy = edge_color-neighbors
        bias = np.clip(np.median(discrepancy,axis=(0,1)),-.12,.12)
        cost = np.minimum(abs(discrepancy-bias),.32).mean()
        cost += .14*np.minimum(distance[:,0],.4).mean()+.2*abs(bias).mean()
        candidates.append((float(cost),center,bias))
    if len(candidates)<3:
        return np.concatenate((baseline.background,baseline.patch))
    alternatives, high=[],[]
    for _,center,bias in sorted(candidates,key=lambda x:x[0])[:5]:
        _,j = source_tree.query(q+center,k=5)
        ids = source[j]
        alternatives.append(np.median(dc(observed)[ids],axis=1)+bias)
        high.append(np.median(rgb[ids],axis=1)+bias)
    appearance = np.stack(high)
    consensus = np.median(appearance,axis=0)
    spread = np.median(abs(appearance-consensus),axis=(0,2,3))
    out = baseline.patch.copy()
    patch_rgb = np.stack([np.clip(sh_rgb(out,-a/np.linalg.norm(a)),0,1)
                          for a in (n,n+.65*u,n-.65*u,n+.65*v,n-.65*v)],axis=1)
    residual = np.mean(abs(patch_rgb-consensus),axis=(1,2))
    w = np.clip((residual-.7*spread-.015)/.2,0,.8)
    donor_color = np.median(np.stack(alternatives),axis=0)
    corrected = (1-w[:,None])*dc(out)+w[:,None]*donor_color
    set_dc(out,np.clip(corrected,0,1))
    for key in out.dtype.names:
        if key.startswith("f_rest_"):
            out[key] *= 1-.7*w
    return np.concatenate((baseline.background,out))
