"""Command line entry point for background research."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .experiment import benchmark, subset
from .ply import load, save, xyz
from .repair import Footprint, repair


def source_digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def mask(path, length):
    rows = np.load(path, allow_pickle=False)
    if rows.dtype.kind == "b" and rows.shape == (length,):
        return rows
    if rows.dtype.kind not in "iu" or rows.ndim != 1:
        raise ValueError("Expected a flat integer index array or an N-element boolean mask")
    if len(rows) and (rows.min() < 0 or rows.max() >= length):
        raise ValueError("Out-of-range row ID")
    keep = np.zeros(length, bool)
    keep[rows] = True
    return keep


def apply(rows, args):
    frame = Footprint.make(args.center, args.normal, args.radius)
    remove = mask(args.rows, len(rows)) if args.rows else np.zeros(len(rows), bool)
    slab = subset(xyz(rows), frame)
    slab = slab[~remove[slab]]
    result = repair(rows[slab], frame, mode=args.mode, clean=args.clean_rim, protect=args.protect)
    edits = slab[result.edited_rows]
    donors = slab[result.source_rows]
    # No renumbering of source IDs in the edit record.
    output = np.empty(len(rows)-int(remove.sum())+len(result.patch), dtype=rows.dtype)
    n = len(rows)-int(remove.sum())
    output[:n] = rows[~remove]
    output[np.searchsorted(np.flatnonzero(~remove), edits)] = result.background[result.edited_rows]
    output[n:] = result.patch
    save(args.out/"background.ply", output)
    save(args.out/"patch.ply", result.patch)
    np.savez_compressed(args.out/"edits.npz", removed=np.flatnonzero(remove),
                        recolored=edits, original_colors=rows[edits], donor_ids=donors)
    return dict(experiment="single confirmed footprint, no reference", mode=args.mode,
                frame=frame.export(), protect_uv_radius=args.protect, clean_rim=args.clean_rim,
                removed=int(remove.sum()), output_count=len(output), diagnostics=result.diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ply", type=Path, required=True)
    common.add_argument("--out", type=Path, required=True, help="New directory, never overwritten")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("benchmark", parents=[common])
    b.add_argument("--cases", type=int, default=3)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--proposal", choices=["global", "local"], default="local",
                   help="Global plane only or adaptive annular refit (default)")
    a = sub.add_parser("repair", parents=[common])
    a.add_argument("--center", type=float, nargs=3, required=True)
    a.add_argument("--normal", type=float, nargs=3, required=True)
    a.add_argument("--radius", type=float, required=True)
    a.add_argument("--rows", type=Path, help="Zero-based instance IDs .npy or boolean mask")
    a.add_argument("--mode", choices=["nearest", "patch"], default="patch")
    a.add_argument("--protect", action="append", nargs=3, type=float, default=[],
                   help="Local U V R in radius units, repeat for more disks")
    a.add_argument("--clean-rim", action="store_true", help="Opt in to conservative DC recoloring")
    args = parser.parse_args()
    if args.command == "benchmark" and not 1 <= args.cases <= 50:
        parser.error("Expected between 1 and 50 cases")
    start = perf_counter()
    rows = load(args.ply)
    fingerprint = source_digest(args.ply)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.command == "benchmark":
        report = benchmark(rows, args.seed, args.cases, args.out, args.proposal)
    else:
        report = apply(rows, args)
    report.update(input_count=len(rows), source_sha256=fingerprint, wall_seconds=perf_counter()-start)
    (args.out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                         encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, allow_nan=False))
    for i, case in enumerate(report.get("cases", [])):
        print(i, json.dumps({k:case[k] for k in ("held_out", "tinted", "true_color_edits",
                                               "false_color_edits", "protected", "edit_seconds")}))


if __name__ == "__main__":
    main()
