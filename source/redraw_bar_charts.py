"""
Redraw the two bar charts made by models.py (accuracy_comparison.png, prf_comparison.png) from
plant_outputs/results.csv with the legend below the plot and the value printed on each bar.
Numbers, colours and figure size are the same as in models.py.

  python redraw_bar_charts.py --results plant_outputs/results.csv --outdir assets
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--outdir", required=True)
a = ap.parse_args()
res = pd.read_csv(a.results)
names = ["KNN", "SVM", "Random Forest"]
xs = np.arange(len(names))


def labels(ax, bars):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=7)


# Figure 5.2: accuracy with and without PCA
w = 0.35
fig, ax = plt.subplots(figsize=(6, 3))
for i, lab in enumerate(["Without PCA", "With PCA"]):
    v = [res[(res.Model == n) & (res.Features == lab)].Accuracy.values[0] * 100 for n in names]
    labels(ax, ax.bar(xs + (i - .5) * w, v, w, label=lab))
ax.set_xticks(xs, names); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 110)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "fig5_2.png"), dpi=200); plt.close(fig)

# Figure 5.4: precision, recall and F1 (models without PCA)
best = res[res.Features == "Without PCA"].set_index("Model").loc[names]
fig, ax = plt.subplots(figsize=(6, 3))
for i, m in enumerate(["Precision", "Recall", "F1"]):
    labels(ax, ax.bar(xs + (i - 1) * 0.25, best[m].values * 100, 0.25, label=m))
ax.set_xticks(xs, names); ax.set_ylabel("Score (%)"); ax.set_ylim(0, 110)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "fig5_4.png"), dpi=200); plt.close(fig)
print("written fig5_2.png and fig5_4.png")
