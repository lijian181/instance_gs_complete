"""Aggregate local probe metrics without exporting filenames or scene identifiers."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median


def aggregate(files):
    summaries = []
    identities = set()
    rejection_reasons = Counter()
    for index, file in enumerate(files, 1):
        report = json.loads(Path(file).read_text(encoding="utf-8"))
        if "cases" not in report:
            raise ValueError("Expected benchmark output")
        source = report["source_sha256"]
        if source in identities:
            raise ValueError("One run per scene only. A duplicate input would overweight its scene.")
        identities.add(source)
        rejection_reasons.update(report["rejections"])
        cases = report["cases"]
        row = {"id": index, "n": len(cases), "seconds": report["wall_seconds"]}
        for method in ("removed", "nearest", "patch", "patch_dc"):
            probes = [p for c in cases for p in c["probes"][method].values()]
            row[method] = {
                key: mean(p[key] for p in probes) for key in
                ("hole_psnr_db", "hole_alpha_mae", "rim_rgb_mae", "outside_rgb_mae")
            }
        for key in ("true_color_edits", "false_color_edits", "tinted", "protected_center_violations"):
            row[key] = sum(c[key] for c in cases)
        row["times"] = [c["edit_seconds"]["patch_dc"] for c in cases]
        summaries.append(row)
    print("|Scene|Cases|Removed dB|Nearest dB|Patch dB|Patch+DC dB|Rim before|Rim after|TP / tinted|FP|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        print(f"|{s['id']}|{s['n']}|{s['removed']['hole_psnr_db']:.2f}|"
              f"{s['nearest']['hole_psnr_db']:.2f}|{s['patch']['hole_psnr_db']:.2f}|"
              f"{s['patch_dc']['hole_psnr_db']:.2f}|{s['removed']['rim_rgb_mae']:.4f}|"
              f"{s['patch_dc']['rim_rgb_mae']:.4f}|{s['true_color_edits']} / {s['tinted']}|"
              f"{s['false_color_edits']}|")
    metrics = {}
    for method in ("removed", "nearest", "patch", "patch_dc"):
        metrics[method] = {k: mean(s[method][k] for s in summaries) for k in summaries[0][method]}
    all_times = [t for s in summaries for t in s["times"]]
    if not all_times or not all(isfinite(t) and t >= 0 for t in all_times):
        raise ValueError("Invalid benchmark timing")
    print(json.dumps(dict(scene_means=metrics, tests=sum(s["n"] for s in summaries),
                          rejections=dict(rejection_reasons), scenes=len(summaries),
                          protected_center_violations=sum(
                              s["protected_center_violations"] for s in summaries),
                          patch_dc_ms_median=median(all_times)*1000,
                          benchmark_seconds_total=sum(s["seconds"] for s in summaries)),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="metrics.json files from distinct input scenes")
    aggregate(parser.parse_args().files)
