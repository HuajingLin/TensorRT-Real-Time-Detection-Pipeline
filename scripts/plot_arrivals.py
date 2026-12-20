"""Do frames arrive evenly or in bursts? Analyze det_multistream --arrival-log output.

Usage: python scripts/plot_arrivals.py arrivals.csv [--streams 4]

For a 12 fps camera, frames should come out of the decoder about 83 ms apart.
Bursts show up as many very short gaps (a few ms) followed by long ones, and
are a classic reason for drops: a burst fills a stream's slots instantly.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

path = sys.argv[1]
n_plot = int(sys.argv[sys.argv.index("--streams") + 1]) if "--streams" in sys.argv else 4
df = pd.read_csv(path)

print(f"{'stream':>6} {'frames':>7} {'dropped':>8} {'gap p5':>8} {'p50':>8} {'p95':>8} {'max':>8} {'bursty%':>8}")
for s, g in df.groupby("stream"):
    gaps = np.diff(g["t_ms"].to_numpy())
    if len(gaps) == 0:
        continue
    med = np.median(gaps)
    avg = gaps.mean()  # = total time / frames: ~83 ms at 12 fps even when frames come in bursts
    bursty = 100.0 * np.mean(gaps < 0.25 * avg)  # gaps far shorter than the average
    print(f"{s:>6} {len(g):>7} {int(g['dropped'].sum()):>8} {np.percentile(gaps, 5):>8.1f} {med:>8.1f} "
          f"{np.percentile(gaps, 95):>8.1f} {gaps.max():>8.1f} {bursty:>8.1f}")
print("\ngap = time between consecutive frames from the decoder (ms). Even 12 fps -> all gaps near 83 ms.")
print("bursty% = share of gaps shorter than 1/4 of the average gap (0% for an even stream).")

streams = sorted(df["stream"].unique())[:n_plot]
fig, axes = plt.subplots(len(streams), 1, figsize=(11, 2.0 * len(streams)), sharex=True, squeeze=False)
for ax, s in zip(axes[:, 0], streams):
    g = df[df["stream"] == s]
    t = g["t_ms"].to_numpy() / 1000.0
    gaps = np.diff(g["t_ms"].to_numpy(), prepend=np.nan)
    drop = g["dropped"].to_numpy() == 1
    ax.plot(t[~drop], gaps[~drop], ".", ms=3, label="processed")
    ax.plot(t[drop], gaps[drop], "x", ms=4, color="red", label="dropped")
    avg = np.nanmean(gaps)
    ax.axhline(avg, color="gray", lw=0.8, ls="--")  # the gap an even stream would have
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(500.0, np.nanmax(gaps) * 1.5))  # fixed range: even streams look flat
    ax.set_ylabel(f"stream {s}\ngap (ms)")
axes[0, 0].plot([], [], "--", color="gray", lw=0.8, label="average gap")
axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)
axes[-1, 0].set_xlabel("time since start (s)")
plt.tight_layout()
plt.savefig("arrivals.png", dpi=130)
print("saved arrivals.png")
