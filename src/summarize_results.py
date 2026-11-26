"""Collect test-set metrics from runs/logs/*_test.log into results/summary.csv and print a markdown table.
Usage: python3 src/summarize_results.py
"""
import csv, glob, os, re, collections
CL = ["fuzzy_ball", "nep", "broken_pick", "cut_selvage", "broken_end"]
rows = []
for p in sorted(glob.glob("runs/logs/*_test.log")):
    name = os.path.basename(p)[:-9]
    txt = open(p, errors="ignore").read().replace("\r", "\n")
    r = dict(run=name, model=name.split("_")[0], split=name.split("_", 1)[1])
    for line in txt.splitlines():
        t = line.split()
        if len(t) >= 7 and t[0] in ["all"] + CL and re.match(r"^\d+$", t[1]):
            r[f"{t[0]}_P"], r[f"{t[0]}_R"], r[f"{t[0]}_mAP50"] = t[3], t[4], t[5]
    m = re.search(r"Speed: ([\d.]+)ms preprocess, ([\d.]+)ms inference", txt)
    if m: r["infer_ms"] = m[2]
    w = f"runs/{name}/weights/best.pt"
    if os.path.exists(w): r["size_MB"] = round(os.path.getsize(w) / 1e6, 1)
    if "all_mAP50" in r: rows.append(r)
if not rows: raise SystemExit("no finished test logs yet")
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "model", "split"), k))
with open("results/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("| run | all P | all R | all mAP50 | " + " | ".join(f"{c} mAP50" for c in CL) + " | ms/img | MB |")
print("|" + "---|" * (7 + len(CL)))
for r in rows:
    g = lambda k: r.get(k, "-")
    print(f"| {r['run']} | {g('all_P')} | {g('all_R')} | {g('all_mAP50')} | " + " | ".join(g(f"{c}_mAP50") for c in CL) + f" | {g('infer_ms')} | {g('size_MB')} |")
by = collections.defaultdict(list)
for r in rows:
    if r["split"].startswith("fold"): by[r["model"]].append(float(r["all_mAP50"]))
print("\nmean all-class mAP50 across finished folds:", {k: round(sum(v) / len(v), 3) for k, v in by.items()}, "folds done:", {k: len(v) for k, v in by.items()})
