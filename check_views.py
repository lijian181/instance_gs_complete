"""Optional, evaluation-only CUDA checks on controlled PLY holdouts.

Use a fresh output directory. The target is the uncut reconstructed model,
not a ground-truth photograph. Requires torch, gsplat, plyfile, numpy, Pillow.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData
import torch
from gsplat import rasterization


def read(path):
    return PlyData.read(path)["vertex"].data


def vec(data, fields):
    return np.stack([data[f] for f in fields], axis=-1).astype(np.float32)


def normalize(v):
    return v / np.linalg.norm(v)


def cameras(center, outward, up, radius, kind):
    """Use calibrated virtual cameras around the fixed evaluation volume."""
    outward = normalize(np.array(outward, float))
    right = normalize(np.cross(up, outward))
    up = normalize(np.cross(outward, right))
    for angle in ([0, -35, 35] if kind == "background" else [0, -35, 35, 180]):
        a = math.radians(angle)
        direction = math.cos(a) * outward + math.sin(a) * right
        eye = center + 4 * radius * direction
        R = np.stack((np.cross(up, direction), -up, -direction))
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = R, -R @ eye
        yield angle, view


@torch.no_grad()
def render(rows, view, size):
    def gpu(array):
        return torch.as_tensor(np.asarray(array, np.float32), device="cuda").contiguous()

    def group(prefix, n):
        return vec(rows, [f"{prefix}_{i}" for i in range(n)])

    high = sum(f.startswith("f_rest_") for f in rows.dtype.names)
    degree = math.isqrt(high // 3 + 1) - 1
    if high != 3 * ((degree + 1)**2 - 1):
        raise ValueError("malformed SH channels")
    sh = group("f_dc", 3)[:, None, :]
    if high:
        sh = np.concatenate((sh, group("f_rest", high).reshape(len(rows), 3, -1).transpose(0, 2, 1)), 1)
    intr = np.array([[1.55, 0., .5], [0., 1.55, .5], [0., 0., 1. / size]]) * size
    color, alpha, _ = rasterization(
        gpu(vec(rows, "xyz")), gpu(group("rot", 4)), gpu(group("scale", 3)).exp(),
        gpu(rows["opacity"].copy()).sigmoid(), gpu(sh), gpu(view[None]),
        gpu(intr[None]), size, size, sh_degree=degree, packed=False,
        render_mode="RGB", near_plane=1e-5,
    )
    rgba = torch.cat(((color + .35 * (1 - alpha)).clamp(0, 1), alpha), dim=-1)
    if not torch.isfinite(rgba).all():
        raise ValueError("Nonfinite image")
    return rgba[0].cpu().numpy()


def imdiff(a, b, mask):
    return float(abs(a[mask] - b[mask]).mean()) if mask.any() else None


def cases(items, kind, inputs, use_guard):
    for index, entry in enumerate(items):
        meta = json.loads(entry.read_text(encoding="utf-8"))
        parent = entry.parent
        if kind == "object":
            ref = read(inputs / (parent.name + ".ply"))
            if hashlib.sha256(ref.tobytes()).hexdigest() != meta["input_hash"]:
                raise ValueError("mismatched instance")
            lo, hi = np.quantile(vec(ref, "xyz"), [.01, .99], axis=0)
            center, radius = (lo+hi)/2, np.linalg.norm(hi-lo)/2
        for i, case in enumerate(meta["cases"]):
            name = f"sample{index+1:02d}_case{i+1:02d}"
            if kind == "object":
                if case["status"] not in ("ok", "abstained"):
                    continue
                side = case["side"]
                folder = parent / side
                partial = read(folder / "partial.ply")
                restored = read(folder / ("guarded.ply" if use_guard else "completed.ply"))
                if partial.tobytes() != restored[:len(partial)].tobytes():
                    raise ValueError("Input was changed")
                axis = "xyz".index(side[0])
                n = np.eye(3)[axis] * (1 if side[1] == "+" else -1)
                up = np.eye(3)[(axis + 2) % 3]
            else:
                folder = parent / f"case_{i:02d}"
                ref, partial, restored = [read(folder / (key + "_slab.ply"))
                                          for key in ("reference", "observed", "restored")]
                frame = case["frame"]
                center, radius = np.array(frame["center"]), frame["radius"] * 1.6
                axes = np.asarray(frame["axes_columns"])
                n, up = axes[:, 2], axes[:, 1]
            yield name, case.get("status", "ok"), (ref, partial, restored), cameras(
                center, n, up, radius, kind)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["object", "background"], required=True)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--inputs", type=Path, help="Object input folder with <report parent>.ply")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--use-guard", action="store_true", help="Compare the guarded object variant")
    args = p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        p.error("Select one free GPU via CUDA_VISIBLE_DEVICES")
    if args.kind == "object" and args.inputs is None:
        p.error("Provide --inputs for object mode")
    if args.kind != "object" and args.use_guard:
        p.error("Guard is valid only for object mode")
    if not 64 <= args.size <= 1024:
        p.error("Use 64 to 1024 pixels")
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    for name, status, groups, poses in cases(args.reports, args.kind, args.inputs, args.use_guard):
        panels = []
        for angle, view in poses:
            ref, partial, candidate = [render(rows, view, args.size) for rows in groups]
            # Only the evaluator sees the uncut reconstruction.
            mask = np.max(np.abs(ref - partial), axis=-1) > 0.04
            valid = ref[..., 3] >= .5
            row = dict(case=name, status=status, angle=angle,
                       affected_pixels=int(mask.sum()), visible_pixels=int(valid.sum()))
            for field, img in [("before", partial), ("after", candidate)]:
                row[field] = dict(
                    rgb_mae=imdiff(img[..., :3], ref[..., :3], mask),
                    alpha_mae=imdiff(img[..., 3], ref[..., 3], mask),
                    visible_mae=imdiff(img[..., :3], ref[..., :3], valid),
                    spill_mae=imdiff(img[..., :3], partial[..., :3], ~mask),
                )
            records.append(row)
            panels.append(np.hstack([frame[..., :3] for frame in (ref, partial, candidate)]))
        image = Image.fromarray(np.uint8(np.rint(255*np.vstack(panels))))
        board = Image.new("RGB", (image.width, image.height+24), "white")
        board.paste(image, (0, 24))
        draw = ImageDraw.Draw(board)
        for i, label in enumerate(("Reference", "Partial", "Candidate")):
            draw.text((args.size*i+4, 5), label, fill="black")
        board.save(args.out/(name+".png"))
    if not records:
        raise ValueError("No eligible cases")
    out = dict(kind=args.kind, guard=args.use_guard, size=args.size, cuda_device=torch.cuda.get_device_name(),
               peak_allocated_mib=torch.cuda.max_memory_allocated()/(1024**2), views=len(records))
    for group, match in [("front", lambda r: r["angle"] != 180),
                         ("back", lambda r: r["angle"] == 180)]:
        subset = [r for r in records if match(r)]
        if not subset:
            continue
        summary = {}
        for key in ("rgb_mae", "alpha_mae", "visible_mae", "spill_mae"):
            # Exclude views with fewer than 16 affected pixels from change-only metrics.
            active = [r for r in subset if r["before"][key] is not None and
                      (key not in ("rgb_mae", "alpha_mae") or r["affected_pixels"] >= 16)]
            if not active:
                continue
            a, b = [np.array([r[f][key] for r in active]) for f in ("before", "after")]
            summary[key] = dict(n=len(a), before=float(a.mean()), after=float(b.mean()),
                                improved=int((b < a-1e-7).sum()), worse=int((b > a+1e-7).sum()))
        out[group] = summary
    print(json.dumps(out, allow_nan=False, indent=2))
    (args.out/"check.json").write_text(json.dumps(dict(**out, records=records),
                                        indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
