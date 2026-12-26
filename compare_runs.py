# compare_runs.py
import argparse
import glob
import json
import os

from data import CLASS_NAMES


def find_summaries(runs_dir):
    paths = []
    for pattern in ("*/summary.json", "*/val/summary.json"):
        paths.extend(glob.glob(os.path.join(runs_dir, pattern)))
    out = []
    for p in sorted(paths):
        try:
            with open(p, encoding="utf-8") as f:
                s = json.load(f)
        except Exception:
            continue
        s["_path"] = p
        parent = os.path.dirname(p)
        run_dir = os.path.dirname(parent) if os.path.basename(parent) == "val" else parent
        s["_run"] = os.path.basename(run_dir)
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--sort", default="mean_iou_foreground")
    args = ap.parse_args()

    summaries = find_summaries(args.runs_dir)
    if not summaries:
        print("Nenhum summary.json encontrado em", args.runs_dir)
        return
    summaries.sort(key=lambda s: s.get("metrics", {}).get(args.sort, 0), reverse=True)

    header = f"{'run':<45}{'exp':<22}{'model':<28}{'miou':>7}{'fg':>7}"
    for c in CLASS_NAMES:
        header += f"{c[:12]:>13}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        m = s.get("metrics", {})
        exp = str(s.get("exp", ""))[:20]
        model = str(s.get("model") or s.get("arch", ""))[:26]
        row = (
            f"{s['_run'][:43]:<45}{exp:<22}{model:<28}"
            f"{m.get('mean_iou', 0):>7.3f}{m.get('mean_iou_foreground', 0):>7.3f}"
        )
        for c in CLASS_NAMES:
            iou = s.get("per_class", {}).get(c, {}).get("iou", 0)
            row += f"{iou:>13.3f}"
        print(row)


if __name__ == "__main__":
    main()
