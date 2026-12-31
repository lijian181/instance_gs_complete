"""Offline experiment and candidate generation. See README for the data contract."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .completion import complete, Region
from .evaluate import cut, geometry, render, image_errors
from .guard import soft_guard
from .ply import read, write, xyz

SIDES = ("x+", "x-", "y+", "y-", "z+", "z-")


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def digest(rows):
    return hashlib.sha256(rows.tobytes()).hexdigest()


def run(observed, roi, dest, protected=(), min_alpha=0.05, guard=False):
    then = time.perf_counter()
    raw, patch, donors, info = complete(observed, roi, protected, min_alpha)
    elapsed = time.perf_counter() - then
    if guard:
        start_guard = time.perf_counter()
        guarded, factors = soft_guard(observed, patch, roi)
        info["guard_ms"] = (time.perf_counter() - start_guard) * 1000
        info["mean_opacity_multiplier"] = float(factors.mean()) if len(factors) else None
        np.save(dest / "guard_factors.npy", factors, allow_pickle=False)
        merged = np.concatenate((observed, guarded))
        write(dest / "guarded.ply", merged)
        check = read(dest / "guarded.ply")
        if digest(check) != digest(merged) or digest(check[:len(observed)]) != digest(observed):
            raise RuntimeError("Guarded output failed roundtrip")
        if len(guarded):
            write(dest / "guarded_patch.ply", guarded)
    output = np.concatenate((observed, patch))
    write(dest / "completed.ply", output)
    reread = read(dest / "completed.ply")
    if digest(reread) != digest(output) or digest(reread[:len(observed)]) != digest(observed):
        raise RuntimeError("Unexpected PLY roundtrip or preserved-row change")
    if len(patch):
        write(dest / "patch.ply", patch)
    np.save(dest / "donor_indices.npy", donors, allow_pickle=False)
    info.update(observed=len(observed), added=len(patch), completion_ms=elapsed * 1000,
                observed_hash=digest(observed), preserved_rows_exact=True, region=asdict(roi),
                protected=protected, min_alpha=min_alpha)
    dump(dest / "candidate.json", info)
    return raw, patch, info


def cases(rows, args):
    full = xyz(rows)
    bounds = np.quantile(full, [0.01, 0.99], axis=0)
    results = []
    for side in args.sides:
        roi, hidden = cut(rows, side, args.fraction, args.shift)
        observed, target = rows[~hidden].copy(), rows[hidden].copy()
        entry = dict(side=side, withheld=len(target))
        results.append(entry)
        if len(target) < 8 or len(observed) < 24:
            entry["status"] = "insufficient_points"
            continue
        dest = args.out / side
        dest.mkdir()
        write(dest / "partial.ply", observed)
        np.save(dest / "retained_indices.npy", np.flatnonzero(~hidden), allow_pickle=False)
        raw, patch, info = run(observed, roi, dest, args.protect, args.min_alpha, args.guard)
        if len(raw):
            write(dest / "mirror.ply", np.concatenate((observed, raw)))
        entry.update(status="ok" if len(patch) else "abstained", method=info["method"],
                     completion_ms=info["completion_ms"], preserved_rows_exact=info["preserved_rows_exact"])
        variants = {"partial": patch[:0], "mirror": raw, "selected": patch}
        if args.guard:
            variants["guarded"] = read(dest / "guarded_patch.ply") if len(patch) else patch
            entry["guard_ms"] = info["guard_ms"]
            entry["mean_opacity_multiplier"] = info["mean_opacity_multiplier"]
        entry["geometry"] = {
            k: geometry(target, observed, v, info["spacing"]) for k, v in variants.items()
        }
        if not args.no_render:
            groups = {}
            for name, flip in (("cut", False), ("reverse", True)):
                group = {}
                for key, proposal in variants.items():
                    if not len(proposal) and "partial" in group:
                        group[key] = group["partial"]
                    else:
                        group[key] = render(np.concatenate((observed, proposal)), bounds, roi, args.size, flip)
                groups[name] = group
                groups[name]["reference"] = render(rows, bounds, roi, args.size, flip)
            entry["render"] = image_errors(groups, side, dest / "comparison.png")
        dump(dest / "scores.json", entry)
        print(side, entry["status"], info["method"], "withheld", len(target), "added", len(patch), flush=True)

    done = [r for r in results if r["status"] in ("ok", "abstained")]
    summary = {"input_count": len(rows), "input_hash": digest(rows), "completed_or_abstained": len(done),
               "abstained": sum(r["status"] == "abstained" for r in done),
               "insufficient": len(results) - len(done), "fraction": args.fraction, "shift": args.shift,
               "render_size": None if args.no_render else args.size}
    if done:
        summary["median_completion_ms"] = float(np.median([x["completion_ms"] for x in done]))
        summary["known_rows_unchanged"] = all(x["preserved_rows_exact"] for x in done)
        if args.guard:
            summary["median_guarded_ms"] = float(np.median([x["completion_ms"] + x["guard_ms"] for x in done]))
        for name in done[0]["geometry"]:
            scores = [entry["geometry"][name] for entry in done]
            summary[name] = {k: float(np.mean([item[k] for item in scores]))
                             for k in ("held_to_reconstruction_mean_spacing", "patch_f1_2s", "added")}
            if not args.no_render:
                for key in ("cut", "reverse"):
                    errors = [d["render"][key][name]["rgb_mae"] for d in done]
                    valid = [x for x in errors if x is not None]
                    summary[name][key + "_rgb_mae"] = float(np.mean(valid)) if valid else None
                    summary[name][key + "_n"] = len(valid)
    print(json.dumps(summary, allow_nan=False), flush=True)
    dump(args.out / "summary.json", {**summary, "cases": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for mode in ("benchmark", "repair"):
        p = subs.add_parser(mode)
        p.add_argument("input", type=Path)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--indices", type=Path)
        p.add_argument("--protect", nargs=6, action="append", type=float, default=[])
        p.add_argument("--min-alpha", type=float, default=0.05)
        p.add_argument("--guard", action="store_true", help="also emit the opacity-protected B1 variant")
        if mode == "benchmark":
            p.add_argument("--sides", choices=SIDES, nargs="+", default=SIDES)
            p.add_argument("--fraction", default=0.38, type=float)
            p.add_argument("--shift", nargs=2, default=(0., 0.), type=float)
            p.add_argument("--size", type=int, default=160)
            p.add_argument("--no-render", action="store_true")
        else:
            p.add_argument("--side", choices=SIDES, required=True)
            p.add_argument("--gate", type=float, required=True)
            p.add_argument("--uv", type=float, nargs=4, required=True, metavar=("U0","V0","U1","V1"))
    args = parser.parse_args()
    if args.action == "benchmark" and not (
        0 < args.fraction < 1 and len(set(args.sides)) == len(args.sides)
        and 80 <= args.size <= 1024 and np.isfinite(args.shift).all()
    ):
        parser.error("Use 0 < fraction < 1, unique sides, size 80..1024 and finite shift")
    rows = read(args.input, args.indices)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.action == "repair":
        roi = Region(args.side, args.gate, tuple(args.uv[:2]), tuple(args.uv[2:]))
        _, _, info = run(rows, roi, args.out, args.protect, args.min_alpha, args.guard)
        print(json.dumps(info))
    else:
        cases(rows, args)


if __name__ == "__main__":
    main()
