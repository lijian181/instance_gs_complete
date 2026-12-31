"""Evaluate the second-round outputs. Run separately, after the inputs are frozen."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .evaluate import geometry
from .ply import read


def digest(rows):
    return hashlib.sha256(rows.tobytes()).hexdigest()


def compare(source, out, inputs):
    scores, skipped, cases = [], [], []
    for i, report in enumerate(sorted(out.glob("*/summary.json")),1):
        key = report.parent.name
        base = json.loads((source/key/"summary.json").read_text(encoding="utf-8"))
        new = json.loads(report.read_text(encoding="utf-8"))
        full = read(inputs/(key+".ply"))
        if digest(full)!=base["input_hash"] or base["input_hash"]!=new["input_hash"]:
            raise ValueError("Mismatched source hash")
        if [x["side"] for x in base["cases"]] != [x["side"] for x in new["cases"]]:
            raise ValueError("Cuts do not match")
        for raw, pred in zip(base["cases"],new["cases"]):
            side = raw["side"]
            if raw["status"]=="insufficient_points":
                if pred["status"]!="insufficient_points":
                    raise ValueError("Invalid evaluation case was changed")
                skipped.append([i,side])
                continue
            if pred["status"] not in ("ok","abstained"):
                raise ValueError("An eligible case was dropped")
            if side not in ("x-","x+","y-","y+","z-","z+"):
                raise ValueError("Invalid side")
            folder = report.parent/side
            kept = np.load(source/key/side/"retained_indices.npy",allow_pickle=False)
            if kept.ndim != 1 or kept.dtype.kind not in "iu" or not len(kept) or kept.min()<0 or kept.max()>=len(full) or len(np.unique(kept))!=len(kept):
                raise ValueError("Invalid retained indices")
            held = np.ones(len(full),dtype=bool)
            held[kept] = False
            observed = read(folder/"partial.ply")
            done = read(folder/"completed.ply")
            if digest(full[kept])!=digest(observed) or digest(observed)!=digest(done[:len(kept)]):
                raise ValueError("Roundtrip failed on retained rows")
            if len(done)-len(kept)!=pred["added"] or bool(pred["added"])!=(pred["status"]=="ok"):
                raise ValueError("Incorrect addition count")
            baseline = json.loads((source/key/side/"candidate.json").read_text(encoding="utf-8"))
            if pred["region"]!=baseline["region"] or pred["spacing"]!=baseline["spacing"]:
                raise ValueError("Changed region or tolerance")
            metrics = geometry(full[held],observed,done[len(kept):],baseline["spacing"])
            record = dict(sample=i,side=side,status=pred["status"],method=pred["method"],
                          previous_status=raw["status"],seconds=pred["seconds"],
                          before=raw["geometry"]["selected"],after=metrics)
            cases.append(record)
        scores.append(i)
    if not cases:
        raise ValueError("No valid cuts")
    summary = {"instances":len(scores),"insufficient":len(skipped),"eligible":len(cases),
               "b1_patched":sum(c["previous_status"]=="ok" for c in cases),
               "b2_patched":sum(c["status"]=="ok" for c in cases),
               "recovered_abstentions":sum(c["status"]=="ok" and c["previous_status"]!="ok" for c in cases),
               "lost_patches":sum(c["status"]!="ok" and c["previous_status"]=="ok" for c in cases),
               "unchanged_visible_rows":True,
               "median_seconds":float(np.median([c["seconds"] for c in cases]))}
    for field in ("patch_f1_2s","held_to_reconstruction_mean_spacing","added"):
        summary[field]={k:float(np.mean([c[k][field] for c in cases])) for k in ("before","after")}
    return {"summary":summary,"skipped":skipped,"cases":cases}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True,help="Existing second round output root")
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    results=compare(a.source,a.out,a.inputs)
    print(json.dumps(results["summary"],indent=2,allow_nan=False))
    if a.save:
        with a.save.open("x",encoding="utf-8") as w:
            json.dump(results,w,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
