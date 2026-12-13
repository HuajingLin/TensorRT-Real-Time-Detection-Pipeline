#!/usr/bin/env bash
# Download COCO val2017 (5000 images, ~780 MB) + annotations, then split it:
#   calib_list.txt : 500 images used ONLY for INT8 calibration
#   eval_list.txt  : the other 4500 images, used ONLY for measuring accuracy
# Calibrating and evaluating on the same images would hide overfitting of the
# quantization scales to those images, so the two sets must not overlap.
set -euo pipefail
mkdir -p coco
cd coco
wget -q -c --show-progress http://images.cocodataset.org/zips/val2017.zip
wget -q -c --show-progress http://images.cocodataset.org/annotations/annotations_trainval2017.zip
[ -d val2017 ] || unzip -q val2017.zip
[ -f annotations/instances_val2017.json ] || unzip -q annotations_trainval2017.zip annotations/instances_val2017.json
cd ..

# Shuffle with a fixed seed so the split is random but the same every time.
ls coco/val2017/*.jpg | sort | shuf --random-source=<(yes) > /tmp/all_val.txt
head -n 500 /tmp/all_val.txt | sort > calib_list.txt
tail -n +501 /tmp/all_val.txt | sort > eval_list.txt
echo "calibration images: $(wc -l < calib_list.txt)"
echo "evaluation images:  $(wc -l < eval_list.txt)"
