"""Gantt chart of the pipeline: one lane per stage, one colored bar per frame.

With --slots 1 the bars form a staircase (nothing overlaps).
With --slots 4 the lanes run side by side (frames overlap).

Usage: python scripts/plot_timeline.py slots1=timeline_s1.csv slots4=timeline_s4.csv [--frames 12]
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

LANES = [("decode", "decode_start", "decode_end"),
         ("GPU (h2d+pre+infer+d2h)", "gpu_start", "gpu_end"),
         ("postprocess", "post_start", "post_end"),
         ("draw/write", "sink_start", "sink_end")]

n_frames = 12
runs = {}
args = sys.argv[1:]
i = 0
while i < len(args):
    if args[i] == "--frames":
        n_frames = int(args[i + 1]); i += 2; continue
    name, path = args[i].split("=", 1)
    runs[name] = pd.read_csv(path)
    i += 1

fig, axes = plt.subplots(len(runs), 1, figsize=(12, 2.2 * len(runs)), squeeze=False)
colors = plt.get_cmap("tab10")
for ax, (name, df) in zip(axes[:, 0], runs.items()):
    start_row = 100 if len(df) >= 100 + n_frames else 0
    df = df.iloc[start_row:start_row + n_frames]   # a window in the middle of the run
    t0 = df["decode_start"].min()
    for lane, (label, start, end) in enumerate(LANES):
        for _, row in df.iterrows():
            f = int(row["frame"])
            x, w = row[start] - t0, row[end] - row[start]
            ax.barh(lane, w, left=x, height=0.6, color=colors(f % 10), edgecolor="black", linewidth=0.3)
            if w > 0.4:
                ax.text(x + w / 2, lane, str(f % 100), ha="center", va="center", fontsize=7)
    ax.set_yticks(range(len(LANES)))
    ax.set_yticklabels([l[0] for l in LANES])
    ax.invert_yaxis()
    ax.set_xlabel("time (ms)")
    ax.set_title(f"{name}: {n_frames} frames (bar label = frame number)")
plt.tight_layout()
plt.savefig("timeline.png", dpi=150)
print("saved timeline.png")
