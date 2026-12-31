"""Print aggregate geometry and render diagnostics from multiple benchmark JSONs."""
import argparse
import json
from pathlib import Path

import numpy as np


def mean(values):
    return round(float(np.mean(values)), 6) if values else None


def group(cases, accessor):
    keys = ["partial", "mirror", "selected"]
    if cases and "guarded" in cases[0]["geometry"]:
        keys.append("guarded")
    values = [[accessor(c, method) for method in keys] for c in cases]
    valid = np.array([v for v in values if all(x is not None and np.isfinite(x) for x in v)])
    result = {"n": len(valid)}
    if valid.size:
        for i, key in enumerate(keys):
            result[key] = round(float(valid[:, i].mean()), 6)
    return result


def aggregate(items):
    ids = [item["input_hash"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate input splats, separate repeated runs from independent instances")
    settings = {(item["fraction"], tuple(item["shift"])) for item in items}
    if len(settings) > 1:
        raise ValueError("Use a single crop size and offset per report")
    if len({item["render_size"] for item in items if item["render_size"] is not None}) > 1:
        raise ValueError("Use the same render resolution across cases")
    records = [c for item in items for c in item["cases"]]
    cases = [c for c in records if c["status"] in ("ok", "abstained")]
    if not cases:
        raise ValueError("No valid cases")
    if len({"guarded" in c["geometry"] for c in cases}) > 1:
        raise ValueError("Separate runs with and without --guard")
    times = [c["completion_ms"] for c in cases]
    result = {
        "instances": len(items), "trials": len(records), "valid_cuts": len(cases),
        "insufficient": len(records) - len(cases),
        "abstained": sum(c["status"] == "abstained" for c in cases),
        "known_rows_unchanged": all(c["preserved_rows_exact"] for c in cases),
        "median_completion_ms": round(float(np.median(times)), 3),
        "p95_completion_ms": round(float(np.percentile(times, 95)), 3),
    }
    for metric in ("held_to_reconstruction_mean_spacing", "patch_f1_2s", "added"):
        result[metric] = group(cases, lambda c, k: c["geometry"][k][metric])
    for view in ("cut", "reverse"):
        for channel in ("rgb_mae", "alpha_mae"):
            result[view + "_" + channel] = group(
                [c for c in cases if "render" in c],
                lambda c, k: c["render"][view][k][channel],
            )
    if "guarded" in cases[0]["geometry"]:
        guarded_times = [c["completion_ms"] + c["guard_ms"] for c in cases]
        result["median_guarded_ms"] = round(float(np.median(guarded_times)), 3)
        result["p95_guarded_ms"] = round(float(np.percentile(guarded_times, 95)), 3)
        active_times = [c["guard_ms"] for c in cases if c["status"] == "ok"]
        result["mean_extra_ms_when_applied"] = mean(active_times)
        for view in ("cut", "reverse"):
            for channel in ("rgb_mae", "alpha_mae"):
                differences = [c["render"][view]["selected"][channel] -
                               c["render"][view]["guarded"][channel]
                               for c in cases if "render" in c and
                               c["render"][view]["selected"][channel] is not None]
                result["guarded_vs_selected_" + view + "_" + channel] = dict(
                    improved=sum(d > 1e-9 for d in differences),
                    tied=sum(abs(d) <= 1e-9 for d in differences),
                    worse=sum(d < -1e-9 for d in differences), mean_gain=mean(differences))
    # Report individual losses, not only the average. A zero change is a tie.
    for label, accessor, direction in (
        ("coverage", lambda c, k: c["geometry"][k]["held_to_reconstruction_mean_spacing"], -1),
        ("patch_f1", lambda c, k: c["geometry"][k]["patch_f1_2s"], 1),
        ("cut_rgb_mae", lambda c, k: c["render"]["cut"][k]["rgb_mae"] if "render" in c else None, -1),
        ("reverse_rgb_mae", lambda c, k: c["render"]["reverse"][k]["rgb_mae"] if "render" in c else None, -1),
    ):
        for method in ("partial", "mirror"):
            deltas = []
            for case in cases:
                a, b = accessor(case, method), accessor(case, "selected")
                if a is not None and b is not None:
                    deltas.append((b - a) * direction)
            result[label + "_vs_" + method] = dict(
                improved=sum(d > 1e-9 for d in deltas),
                tied=sum(abs(d) <= 1e-9 for d in deltas),
                worse=sum(d < -1e-9 for d in deltas),
                mean_gain=mean(deltas),
            )
    result["by_side"] = {}
    for side in sorted(set(c["side"] for c in records)):
        sa = [c for c in records if c["side"] == side]
        sc = [c for c in cases if c["side"] == side]
        sr = [c for c in sc if "render" in c]
        result["by_side"][side] = dict(
            n=len(sa), insufficient=len(sa)-len(sc),
            abstained=sum(c["status"] == "abstained" for c in sc),
            held_error=group(sc, lambda c, k: c["geometry"][k]["held_to_reconstruction_mean_spacing"]),
            patch_f1=group(sc, lambda c, k: c["geometry"][k]["patch_f1_2s"]),
            cut_rgb_mae=group(sr, lambda c, k: c["render"]["cut"][k]["rgb_mae"]),
            reverse_rgb_mae=group(sr, lambda c, k: c["render"]["reverse"][k]["rgb_mae"]),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--brief", action="store_true", help="omit per-axis breakdown")
    args = parser.parse_args()
    result = aggregate([json.loads(p.read_text(encoding="utf-8")) for p in args.files])
    if args.brief:
        del result["by_side"]
    print(json.dumps(result, indent=2, allow_nan=False))
