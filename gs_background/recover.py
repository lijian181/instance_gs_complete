"""Build a reviewed second-round proposal without changing the source PLY."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from .__main__ import mask, source_digest
from .ply import load, save
from .repair import Unsupported
from .round2 import Scene, propose


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ply", required=True, type=Path)
    p.add_argument("--rows", required=True, type=Path)
    p.add_argument("--protect-rows", action="append", default=[], type=Path,
                   help="Other objects and keep-out regions. Repeat per mask.")
    p.add_argument("--support", type=Path, help="Optionally restrict support and material estimation")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preview-ply", action="store_true", help="Also write a full candidate PLY for review")
    p.add_argument("--solid", action="store_true", help="Reviewed, isolated convex body only")
    p.add_argument("--polish", action="store_true", help="Optional SH cleanup for a uniform contact")
    args = p.parse_args()
    if args.solid and not args.protect_rows:
        p.error("--solid needs explicit --protect-rows")
    if args.polish and not args.solid:
        p.error("--polish requires --solid")
    start = time.perf_counter()
    rows = load(args.ply)
    member = mask(args.rows, len(rows))
    protected = np.zeros(len(rows),bool)
    for path in args.protect_rows:
        protected |= mask(path,len(rows))
    if (member & protected).any():
        p.error("Resolve conflicts between source and protection masks first.")
    support = mask(args.support,len(rows)) if args.support else None
    meta = dict(source_sha256=source_digest(args.ply), points=len(rows),
                member=int(member.sum()), protected=int(protected.sum()),
                support_points=int(support.sum()) if args.support else None,
                seed=args.seed, review_required=True)
    args.out.mkdir(exist_ok=False,parents=True)
    try:
        init = time.perf_counter()
        context = Scene(rows, protected | member, support, args.seed)
        ready = time.perf_counter()
        candidate = propose(context,member,protected,solid=args.solid,polish=args.polish)
        meta.update(status="candidate", init_s=ready-init, proposal_s=time.perf_counter()-ready,
                    **candidate.info)
        if (protected[candidate.extra].any() or protected[candidate.edited].any() or
                (member|protected)[candidate.donor_ids].any()):
            raise RuntimeError("Forbidden edit or donor")
        save(args.out/"patch.ply",candidate.patch)
        np.savez_compressed(args.out/"update.npz", member=np.flatnonzero(member),
                            protected=np.flatnonzero(protected), extra=candidate.extra,
                            edited=candidate.edited, recolored=candidate.recolored,
                            donors=candidate.donor_ids)
        if args.preview_ply:
            preview = candidate.compose(rows,member)
            save(args.out/"background.ply",preview)
            check = load(args.out/"background.ply")
            if len(check) != len(preview):
                raise RuntimeError("Unexpected preview size")
            for i in range(0,len(preview),32768):
                if not np.array_equal(check[i:i+32768],preview[i:i+32768]):
                    raise RuntimeError("Unexpected PLY change")
    except Unsupported as exc:
        meta.update(status="abstained", reason=str(exc))
    meta["elapsed_s"] = time.perf_counter()-start
    text = json.dumps(meta, indent=2, allow_nan=False)
    (args.out/"review.json").write_text(text,encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
