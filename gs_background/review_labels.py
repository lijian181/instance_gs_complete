"""Create review-only component proposals. Never update the source annotations."""
import argparse
import json
from pathlib import Path
import numpy as np

from .__main__ import mask, source_digest
from .ply import load
from .repair import Unsupported
from .round2 import Scene, split_islands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ply",required=True,type=Path)
    p.add_argument("--rows",nargs="+",required=True,type=Path,
                   help="Masks of separated targets. Keep a stable order.")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--support",type=Path)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if len(args.rows)<2:
        p.error("Pass two or more instance masks")
    rows=load(args.ply)
    labels={f"item_{i:02d}": mask(x,len(rows)) for i,x in enumerate(args.rows,1)}
    source=np.logical_or.reduce(list(labels.values()))
    if int(source.sum())!=sum(int(v.sum()) for v in labels.values()):
        p.error("Input masks overlap")
    support=mask(args.support,len(rows)) if args.support else None
    scene=Scene(rows, source, support=support, seed=args.seed)
    args.out.mkdir(parents=True,exist_ok=False)
    info=dict(source_sha256=source_digest(args.ply),seed=args.seed,review_required=True,
              source_masks={k:source_digest(v) for k,v in zip(labels,args.rows)})
    try:
        changed,stats=split_islands(scene, labels)
        combined=np.logical_or.reduce(list(changed.values()))
        if not np.array_equal(source,combined) or source.sum()!=sum(v.sum() for v in changed.values()):
            raise RuntimeError("Component assignment changed the foreground union")
        info.update(stats,status="candidate",differences={})
        for key in labels:
            np.save(args.out/(key+".npy"),np.flatnonzero(changed[key]),allow_pickle=False)
            info["differences"][key]=dict(before=int(labels[key].sum()),
                                          after=int(changed[key].sum()),
                                          added=int((changed[key]&~labels[key]).sum()),
                                          lost=int((labels[key]&~changed[key]).sum()))
    except Unsupported as exc:
        info.update(status="abstained",reason=str(exc))
    data=json.dumps(info,indent=2,allow_nan=False)
    (args.out/"labels.json").write_text(data,encoding="utf-8")
    print(data)


if __name__=="__main__":
    main()
