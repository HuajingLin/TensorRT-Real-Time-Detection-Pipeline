"""Score one or more detection files with the official COCO metric and compare them.

Usage:
  python scripts/coco_eval.py --list eval_list.txt fp32=dets_fp32.json fp16=dets_fp16.json int8=dets_int8.json

The first run is the reference; the others show their difference from it.
Metrics:
  mAP       AP averaged over IoU thresholds 0.50:0.05:0.95 (the main COCO number)
  mAP50     AP at IoU 0.50 (loose box overlap)
  mAP75     AP at IoU 0.75 (tight boxes; sensitive to small box-coordinate errors)
  small/medium/large: mAP by object size (< 32^2, 32^2..96^2, > 96^2 pixels)
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

p = argparse.ArgumentParser()
p.add_argument("--ann", default="coco/annotations/instances_val2017.json")
p.add_argument("--list", default="eval_list.txt", help="images to score (must match eval_coco --list)")
p.add_argument("--per-class", action="store_true", help="also show the classes that changed most")
p.add_argument("runs", nargs="+", help="name=detections.json")
args = p.parse_args()

with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(args.ann)
img_ids = sorted(int(Path(line.strip()).stem) for line in open(args.list) if line.strip())
cat_names = {c["id"]: c["name"] for c in gt.loadCats(gt.getCatIds())}

COLS = ["mAP", "mAP50", "mAP75", "small", "medium", "large"]
STAT_IDX = [0, 1, 2, 3, 4, 5]
results, per_class = {}, {}
for run in args.runs:
    name, path = run.split("=", 1)
    dets = json.load(open(path))
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox")
        E.params.imgIds = img_ids
        E.evaluate()
        E.accumulate()
        E.summarize()
    results[name] = [100 * E.stats[i] for i in STAT_IDX]
    # per-class AP at IoU .50:.95: precision[T, R, K, A, M], area=all, maxDets=100
    prec = E.eval["precision"][:, :, :, 0, -1]
    per_class[name] = {cid: 100 * prec[:, :, k][prec[:, :, k] > -1].mean()
                       for k, cid in enumerate(E.params.catIds) if (prec[:, :, k] > -1).any()}
    print(f"{name}: {len(dets)} detections on {len(img_ids)} images")

ref = list(results)[0]
print(f"\n{'run':<12}" + "".join(f"{c:>9}" for c in COLS))
print("-" * (12 + 9 * len(COLS)))
for name, vals in results.items():
    print(f"{name:<12}" + "".join(f"{v:9.2f}" for v in vals))
    if name != ref:
        d = [v - r for v, r in zip(vals, results[ref])]
        print(f"{'  vs ' + ref:<12}" + "".join(f"{x:+9.2f}" for x in d))

if args.per_class:
    for name in list(results)[1:]:
        common = [c for c in per_class[ref] if c in per_class[name]]
        diffs = sorted(((per_class[name][c] - per_class[ref][c], c) for c in common), key=lambda t: t[0])
        print(f"\n{name}: 5 classes that lost the most AP vs {ref}")
        for d, c in diffs[:5]:
            print(f"  {cat_names[c]:<16} {per_class[ref][c]:6.2f} -> {per_class[name][c]:6.2f}  ({d:+.2f})")
