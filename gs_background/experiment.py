"""Controlled missing surface and color damage on pre-existing Gaussian layers."""
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

from .ply import dc, opacity, save, set_dc, xyz
from .probe import render, scores
from .repair import Footprint, Unsupported, forbidden, repair


def _local_frame(coarse, points, rng):
    """Refit a surface using only a broad annulus outside the future hole.

    The center displacement is parallel to the coarse normal. Thus points
    surviving at local radius <1 and height within +/-0.2 can project to at
    most sqrt(1+0.2**2) in coarse UV. The 1.3 inner guard excludes all of them.
    """
    p = coarse.project(points)
    radius = np.linalg.norm(p[:, :2], axis=1)
    annulus = p[(radius >= 1.3) & (radius <= 3.4)]
    if len(annulus) < 100:
        return None
    if len(annulus) > 768:
        annulus = annulus[rng.choice(len(annulus), 768, replace=False)]
    triples = annulus[rng.integers(len(annulus), size=(96, 3))]
    a, b, c = triples.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    nz = abs(n[:, 2])
    good = (nz > .35) & (np.linalg.norm(n[:, :2], axis=1) < .65*nz)
    if not good.any():
        return None
    slopes = -n[good, :2] / n[good, 2:3]
    offset = a[good, 2] - np.sum(slopes * a[good, :2], axis=1)
    error = abs(annulus[:, 2, None] - annulus[:, :2] @ slopes.T - offset)
    cost = (np.maximum(0., 1-(error/.085)**2)**2).sum(axis=0)
    best = np.argmax(cost)
    beta = np.r_[slopes[best], offset[best]]
    x = np.column_stack((annulus[:, :2], np.ones(len(annulus))))
    for width in (.12, .095, .075):
        weights = np.maximum(0., 1 - ((x @ beta - annulus[:, 2])/width)**2)
        if np.count_nonzero(weights) < 55:
            return None
        beta, _, rank, _ = np.linalg.lstsq(x*weights[:, None], annulus[:, 2]*weights, rcond=None)
        if rank < 3:
            return None
    if np.linalg.norm(beta[:2]) > .65:
        return None
    center = coarse.center + coarse.axes[:, 2] * (beta[2]*coarse.radius)
    normal = coarse.axes @ np.r_[-beta[:2], 1.]
    f = Footprint.make(center, normal, coarse.radius)
    # Score the fitted annular support without accessing the core colors.
    residual = abs(x @ beta - annulus[:, 2])
    good = residual < .075
    near = residual < .20
    if not near.any() or good.sum() < .58*near.sum():
        return None
    return f


def candidate_layers(rows, seed, count, strategy="local"):
    """Discover candidate planes. Orientation and scene units are arbitrary.

    Scene geometry is used here for constructing the intervention only.
    No held-out vertices enter repair(), texture lookup or tint diagnostics.
    """
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(opacity(rows) >= .07)
    if len(valid) < 500:
        raise Unsupported("Not enough visible splats")
    pts = xyz(rows)
    sample = pts[rng.choice(valid, min(len(valid), 10000), replace=False)]
    span = np.linalg.norm(np.ptp(np.percentile(sample, [5, 95], axis=0), axis=0))
    eps = max(span*.004, 1e-12)
    proposals = []
    for _ in range(320):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b-a, c-a)
        if np.linalg.norm(n) < eps**2:
            continue
        n /= np.linalg.norm(n)
        if n[np.argmax(abs(n))] < 0:
            n = -n
        d = float(a @ n)
        support = int((abs(sample @ n - d) < eps).sum())
        proposals.append((support, n, d))
    planes = []
    for _, n, d in sorted(proposals, key=lambda x: -x[0]):
        if any(abs(n @ prev_n) > .97 and abs(d-np.sign(n @ prev_n)*prev_d) < 4*eps
               for prev_n, prev_d in planes):
            continue
        planes.append((n, d))
        if len(planes) >= 7:
            break
    refit_rng = np.random.default_rng(seed+701)
    for n, d in planes:
        for _ in range(2):
            idx = abs(sample @ n - d) < eps
            if idx.sum() < 32:
                break
            centroid = sample[idx].mean(axis=0)
            centered = sample[idx] - centroid
            normal = np.linalg.eigh(centered.T @ centered)[1][:, 0]
            n = normal if normal @ n >= 0 else -normal
            d = float(n @ centroid)
        axis = Footprint.make(d*n, n, 1.)
        local = axis.project(pts)
        layer = np.flatnonzero(abs(local[:, 2]) < eps)
        eligible = layer[opacity(rows[layer]) >= .07]
        if len(eligible) < 400:
            continue
        uv = local[eligible, :2]
        tree = cKDTree(uv)
        sample_count = min(len(uv), max(180, 60*count))
        centers = uv[rng.choice(len(uv), sample_count, replace=False)]
        # Increasing the radius adds real support where a scene-scale band
        # contains several thin layers. The actual repair gates do not change.
        scales = (72,) if strategy == "global" else (72, 160, 280, 380)
        radii = tree.query(centers, k=list(scales))[0]
        for col, k in enumerate(scales):
            candidates = []
            for center, radius in zip(centers, radii[:, col]):
                if radius < span*1e-5:
                    continue
                ii = tree.query_ball_point(center, radius*4.1)
                if not 400 <= len(ii) <= (3800 if strategy == "global" else 8000):
                    continue
                diff = (uv[ii]-center) / radius
                radial = np.linalg.norm(diff, axis=1)
                ann = (radial > 1) & (radial < 2.25)
                theta = np.arctan2(diff[ann, 1], diff[ann, 0])
                sectors = np.histogram(theta, bins=12, range=(-np.pi, np.pi))[0]
                if (sectors > 1).sum() < 11:
                    continue
                target_size = 1200 if strategy == "global" else (k*4.1**2)
                score = np.std(sectors)/sectors.mean() + abs(np.log(len(ii)/target_size))*.17
                candidates.append((score, center, radius))
            limit = 50 if strategy == "global" else 18
            for _, center, radius in sorted(candidates, key=lambda x: x[0])[:limit]:
                frame = Footprint.make(d*n + axis.axes[:, :2] @ center, n, radius)
                if strategy == "local":
                    ring = tree.query_ball_point(center, radius*3.4)
                    frame = _local_frame(frame, pts[eligible[ring]], refit_rng)
                yield frame, pts


def subset(points, frame, tree=None):
    # Bound calculations and memory even when scanning multi-million-vertex PLYs.
    if tree is None:
        distance = np.linalg.norm(points-frame.center, axis=1)
        rows = np.flatnonzero(distance < 4.2*frame.radius)
    else:
        rows = np.asarray(sorted(tree.query_ball_point(frame.center, 4.2*frame.radius)), dtype=int)
    p = frame.project(points[rows])
    return rows[(np.linalg.norm(p[:, :2], axis=1) < 4.1) & (abs(p[:, 2]) < .2)]


def _damage(reference, frame, protect):
    p = frame.project(xyz(reference))
    r = np.linalg.norm(p[:, :2], axis=1)
    hole = (r < 1) & ~forbidden(p[:, :2], protect)
    keep = ~hole
    rgb = np.clip(dc(reference[keep]), 0, 1)
    theta = np.arctan2(p[keep, 1], p[keep, 0])
    tint = (r[keep] >= 1) & (r[keep] < 1.49) & (theta > -.65) & (theta < 1.02)
    tint &= ~forbidden(p[keep, :2], protect)
    damaged = reference[keep].copy()
    # Unknown to repair, tint a sector and attenuate its neighbors.
    corrupt = rgb[tint]*.59 + np.array([.04, .01, .24])
    dark = theta[tint] > .44
    corrupt[dark] = .54*rgb[tint][dark]
    set_dc(damaged, corrupt, tint)
    return damaged, keep, tint


def _preview(images, output):
    w = images[0][0].shape[0]
    labels = ["reference", "removed", "nearest", "patch", "patch + DC"]
    canvas = Image.new("RGB", (w*len(labels), w*len(images)+20), "white")
    draw = ImageDraw.Draw(canvas)
    for k, name in enumerate(labels):
        draw.text((k*w+5, 3), name, fill="black")
    for i, row in enumerate(images):
        for j, rgb in enumerate(row):
            canvas.paste(Image.fromarray(np.rint(255*rgb).astype(np.uint8)), (j*w, 20+i*w))
    canvas.save(output)


def evaluate(reference, frame, output_dir, index, original_idx):
    protect = [(-1.03, .1, .24)]
    observed, keep, tint = _damage(reference, frame, protect)
    if (~keep).sum() < 20 or tint.sum() < 8:
        raise Unsupported("Too few points to measure damage")
    edited_mask = forbidden(frame.project(xyz(observed))[:, :2], protect)
    if not edited_mask.any():
        raise Unsupported("No observed centers inside the test protection disk")
    variants = {"removed": observed}
    timings = {}
    trace = {}
    for method, mode, clean in [("nearest", "nearest", False),
                                ("patch", "patch", False), ("patch_dc", "patch", True)]:
        start = perf_counter()
        result = repair(observed, frame, mode=mode, clean=clean, protect=protect)
        timings[method] = perf_counter()-start
        variants[method] = np.concatenate([result.background, result.patch])
        trace[method] = result.diagnostics
        frozen = np.ones(len(observed), bool)
        frozen[result.edited_rows] = False
        if result.background[frozen].tobytes() != observed[frozen].tobytes():
            raise AssertionError("Frozen rows changed")
        if (not frozen[edited_mask].all()
                or forbidden(frame.project(xyz(result.patch))[:, :2], protect).any()):
            raise AssertionError("Protected center affected")
    selected = result.edited_rows
    correct = int(tint[selected].sum())
    metrics = {name: {} for name in variants}
    panels = []
    for angle in [0, -35, 35]:
        before = render(reference, frame, angle)
        compare = [before[0]]
        for name, rows in variants.items():
            after = render(rows, frame, angle)
            metrics[name][str(angle)] = scores(before, after)
            compare.append(after[0])
        panels.append(compare)
    path = output_dir / f"case_{index:02d}"
    path.mkdir()
    save(path/"reference_slab.ply", reference)
    save(path/"observed_slab.ply", observed)
    save(path/"restored_slab.ply", variants["patch_dc"])
    save(path/"patch.ply", result.patch)
    np.savez_compressed(path/"provenance.npz", observed=original_idx[keep],
                        held_out=original_idx[~keep], tinted=original_idx[keep][tint],
                        recolored=original_idx[keep][selected],
                        donors=original_idx[keep][result.source_rows])
    _preview(panels, path/"comparison.png")
    return dict(frame=frame.export(), protect_uv_radius=protect, slab_count=len(reference),
                held_out=int((~keep).sum()), tinted=int(tint.sum()), changed=len(selected),
                protected=int(edited_mask.sum()), protected_center_violations=0,
                true_color_edits=correct, false_color_edits=len(selected)-correct,
                edit_seconds=timings, diagnostics=trace, probes=metrics)


def benchmark(rows, seed, count, output, strategy="local"):
    cases, footprints, refused = [], [], {}
    prefilter_rejected = 0
    tree = None
    for frame, points in candidate_layers(rows, seed, count, strategy):
        if frame is None:
            prefilter_rejected += 1
            continue
        if tree is None:
            tree = cKDTree(points)
        if any(np.linalg.norm(frame.center-f.center) < 2.1*(frame.radius+f.radius)
               for f in footprints):
            continue
        try:
            idx = subset(points, frame, tree)
            if len(idx) > 9000:
                raise Unsupported("Local slab too dense")
            record = evaluate(rows[idx], frame, output, len(cases), idx)
        except Unsupported as exc:
            refused[str(exc)] = refused.get(str(exc), 0)+1
            if sum(refused.values()) >= 100:
                break
            continue
        cases.append(record)
        footprints.append(frame)
        if len(cases) == count:
            break
    if not cases:
        raise Unsupported(f"No supported surface. Prefilter {prefilter_rejected}, rejections {refused}")
    average = {}
    for method in cases[0]["probes"]:
        measures = [v for c in cases for v in c["probes"][method].values()]
        for field in measures[0]:
            vals = [v[field] for v in measures if v[field] is not None]
            average.setdefault(method, {})[field] = float(np.mean(vals)) if vals else None
    return dict(experiment="held-out support layer + synthetic DC damage", seed=seed,
                proposal=strategy, prefilter_rejected=prefilter_rejected,
                requested=count, measured=len(cases), rejections=refused,
                mean_probes=average, cases=cases)
