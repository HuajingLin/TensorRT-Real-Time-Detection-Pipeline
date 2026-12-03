"""Compare per-stage timing of several runs as a stacked bar chart.

Usage: python scripts/plot_timings.py fp32=timings_fp32.csv fp16=timings_fp16.csv
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

STAGES = ["decode", "h2d", "preprocess", "inference", "d2h", "postprocess", "draw_write"]

runs = dict(arg.split("=", 1) for arg in sys.argv[1:])
means = {name: pd.read_csv(path)[STAGES].mean() for name, path in runs.items()}
df = pd.DataFrame(means).T  # rows = runs, cols = stages

print(df.round(3).to_string())
print("\nsum of stage means (ms):")
print(df.sum(axis=1).round(2).to_string())

ax = df.plot(kind="barh", stacked=True, figsize=(9, 1.2 + 0.6 * len(df)))
ax.set_xlabel("mean time per frame (ms)")
ax.set_title("Where does the time go? (serial pipeline)")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
plt.tight_layout()
plt.savefig("stage_breakdown.png", dpi=150)
print("\nsaved stage_breakdown.png")
