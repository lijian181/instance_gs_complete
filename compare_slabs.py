"""Re-evaluate exactly the same first-round controlled holes.

Run one source metrics.json per command. Use check_views.py on the new output
for the optional multi-view CUDA test. No reference colors enter the fitter.
"""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np

from gs_background.ply import load, save, xyz
from gs_background.repair import Footprint, Unsupported, forbidden
from gs_background.round2 import repair_controlled


def compare(first, dest, method):
    meta=json.loads(first.read_text(encoding="utf8"))
    dest.mkdir(parents=True,exist_ok=False)
    results=[]
    for i, source in enumerate(meta["cases"]):
        folder=first.parent/f"case_{i:02d}"
        target=dest/folder.name
        target.mkdir()
        f=source["frame"]
        frame=Footprint(np.array(f["center"]),np.array(f["axes_columns"]),float(f["radius"]))
        observed=load(folder/"observed_slab.ply")
        before=observed.copy()
        record=dict(frame=f,protect_uv_radius=source["protect_uv_radius"])
        start=time.perf_counter()
        try:
            output=repair_controlled(observed,frame,source["protect_uv_radius"],method=method)
            record["status"]="candidate"
        except Unsupported as exc:
            output=before
            record.update(status="abstained",reason=str(exc))
        record["seconds"]=time.perf_counter()-start
        if before.tobytes()!=observed.tobytes() or len(output)<len(observed):
            raise ValueError("Input changed or original rows lost")
        # Center-based protection. A projected ellipse can still reach outside.
        locked=forbidden(frame.project(xyz(output))[:,:2],source["protect_uv_radius"])
        keep=locked[:len(before)]
        if locked[len(before):].any() or not np.array_equal(before[keep],output[:len(before)][keep]):
            raise ValueError("Protected center changed")
        record.update(protected_centers=int(keep.sum()),new_rows=len(output)-len(before))
        save(target/"restored_slab.ply",output)
        if not np.array_equal(load(target/"restored_slab.ply"),output):
            raise ValueError("Invalid output")
        for file in ("observed_slab.ply","reference_slab.ply"):
            shutil.copyfile(folder/file,target/file)
        results.append(record)
    report=dict(cases=results,method=method,source_sha256=meta.get("source_sha256"))
    (dest/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=Path,required=True,help="First round metrics.json")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--method",choices=["texture","baseline","conservative","adaptive"],default="texture")
    args=parser.parse_args()
    compare(args.first,args.out,args.method)
