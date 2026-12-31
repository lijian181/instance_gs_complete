"""Paired perspective evaluation for two sets of object completion results.

Full models are only used here after both candidates exist. Retained PLY rows,
per-side input identity, crop, and all decisions to abstain are checked.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageDraw

from check_views import cameras, imdiff, read, render, vec


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gradient_error(rgb, reference, region):
    if not region.any():
        return None
    d = rgb - reference
    return float(np.mean([np.mean(np.abs(g[region])) for g in np.gradient(d, axis=(0, 1))]))


def summarize(records):
    result = {}
    for side, angles in (("front", [0, -35, 35]), ("back", [180])):
        rows = [x for x in records if x["angle"] in angles]
        values = {}
        for field in ("rgb_mae", "alpha_mae", "visible_mae", "spill_mae", "gradient_mae"):
            valid = [x for x in rows if all(x[k][field] is not None for k in ("partial","r1","r2"))]
            if valid:
                delta = np.array([x["r2"][field] - x["r1"][field] for x in valid])
                item = {k: mean(x[k][field] for x in valid) for k in ("partial", "r1", "r2")}
                item.update(n=len(valid), improved=int(sum(delta < -1e-7)),
                            worse=int(sum(delta > 1e-7)), tied=int(sum(abs(delta) <= 1e-7)))
                values[field] = item
        result[side] = values
    return result


def check_unchanged(visible, candidate):
    if visible.dtype != candidate.dtype or visible.tobytes() != candidate[:len(visible)].tobytes():
        raise ValueError("Visible rows differ from fixed input")


def compare(args):
    results, sheets, counts, mapping = [], [], dict(attempts=0, insufficient=0, active_r1=0, active_r2=0), {}
    for ix, old in enumerate(sorted(args.first.glob("*/summary.json"))):
        old_meta = read_json(old)
        folder = old.parent.name
        ref = read(args.inputs / (folder + ".ply"))
        if hashlib.sha256(ref.tobytes()).hexdigest() != old_meta["input_hash"]:
            raise ValueError("Input checksum mismatch")
        lo, hi = np.quantile(vec(ref,"xyz"), [.01, .99], axis=0)
        center, radius = (lo+hi)/2, np.linalg.norm(hi-lo)/2
        for j, case in enumerate(old_meta["cases"]):
            counts["attempts"] += 1
            if case["status"] not in ("ok","abstained"):
                counts["insufficient"] += 1
                continue
            side = case["side"]
            base = old.parent / side
            partial = read(base / "partial.ply")
            retained = np.load(base / "retained_indices.npy", allow_pickle=False)
            if ref[retained].tobytes() != partial.tobytes():
                raise ValueError("Retained indices mismatch")
            first = read(base / "guarded.ply")
            second = read(args.second / folder / side / "completed.ply")
            check_unchanged(partial, first)
            check_unchanged(partial, second)
            key = f"sample{ix+1:02d}_case{j+1:02d}"
            mapping[key] = [folder,side]
            counts["active_r1"] += int(len(first)>len(partial))
            counts["active_r2"] += int(len(second)>len(partial))
            axis="xyz".index(side[0])
            normal=np.eye(3)[axis]*(1 if side[1]=="+" else -1)
            up=np.eye(3)[(axis+2)%3]
            stack=[]
            for angle,view in cameras(center,normal,up,radius,"object"):
                ref_image, broken, before, after = [render(a, view, args.size)
                                                    for a in (ref,partial,first,second)]
                mask = np.max(abs(ref_image-broken),axis=-1)>.04
                visible = ref_image[...,3]>=.5
                row = dict(case=key,side=side,angle=angle,mask=int(mask.sum()),
                           r1_added=len(first)-len(partial),r2_added=len(second)-len(partial))
                for k,img in (("partial",broken),("r1",before),("r2",after)):
                    rgb, gt = img[...,:3], ref_image[...,:3]
                    row[k] = dict(rgb_mae=imdiff(rgb,gt,mask) if mask.sum()>=16 else None,
                                  alpha_mae=imdiff(img[...,3],ref_image[...,3],mask) if mask.sum()>=16 else None,
                                  gradient_mae=gradient_error(rgb,gt,mask) if mask.sum()>=16 else None,
                                  visible_mae=imdiff(rgb,gt,visible),
                                  spill_mae=imdiff(rgb,broken[...,:3],~mask))
                results.append(row)
                stack.append(np.hstack([frame[...,:3] for frame in (ref_image,broken,before,after)]))
            if not args.no_images:
                board=Image.new("RGB",(args.size*4,args.size*4+24),"white")
                draw=ImageDraw.Draw(board)
                for n,label in enumerate(["Reference","Partial","Round 1 (guard)","Round 2"]):
                    draw.text((n*args.size+4,5),label,fill="black")
                board.paste(Image.fromarray(np.uint8(np.rint(255*np.vstack(stack)))), (0,24))
                board.save(args.out/(key+".png"))
            print(key, side, "new rows", len(first)-len(partial), len(second)-len(partial),flush=True)
    if not results:
        raise ValueError("No matched cases")
    counts["valid"]=len(mapping)
    out=dict(counts=counts, views=len(results), preserved=True, overall=summarize(results),
             active_first=summarize([r for r in results if r["r1_added"]]),
             initial_abstentions=summarize([r for r in results if not r["r1_added"]]),
             size=args.size,mapping=mapping,records=results)
    (args.out/"metrics.json").write_text(json.dumps(out, indent=2, allow_nan=False),encoding="utf-8")
    print(counts,flush=True)
    for group in ("overall","active_first","initial_abstentions"):
        for side, field in (("front","rgb_mae"),("front","alpha_mae"),("back","visible_mae")):
            item=out[group][side].get(field)
            if item:
                print(group,side,field,round(item["r1"],7),round(item["r2"],7),item["improved"],item["worse"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("first","second","inputs","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--size",type=int,default=256)
    parser.add_argument("--no-images",action="store_true")
    args=parser.parse_args()
    if not 64 <= args.size <= 1024 or torch.cuda.device_count()!=1:
        parser.error("Use one idle GPU and size 64 to 1024")
    args.out.mkdir(parents=True,exist_ok=False)
    compare(args)
