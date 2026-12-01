"""
Sample leaf images for Figures 2.1 (healthy) and 2.2 (diseased).

  python make_samples.py --data PlantVillage --outdir assets
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HEALTHY = [("Pepper,_bell___healthy", "Pepper bell - healthy"),
           ("Potato___healthy", "Potato - healthy"),
           ("Tomato___healthy", "Tomato - healthy")]
DISEASED = [("Potato___Early_blight", "Potato - Early blight"),
            ("Tomato___Late_blight", "Tomato - Late blight"),
            ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato - Yellow Leaf Curl Virus")]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def panel(root, classes, path, seed):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(classes), figsize=(7.2, 2.6))
    picked = []
    for ax, (folder, title) in zip(axes, classes):
        files = sorted(f for f in os.listdir(os.path.join(root, folder)) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        f = files[rng.integers(len(files))]
        picked.append(f"{folder}/{f}")
        img = cv2.imdecode(np.fromfile(os.path.join(root, folder, f), np.uint8), cv2.IMREAD_COLOR)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#898781"); sp.set_linewidth(0.8)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path)
    plt.close(fig)
    return picked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    print(panel(a.data, HEALTHY, os.path.join(a.outdir, "fig2_1.png"), 42))
    print(panel(a.data, DISEASED, os.path.join(a.outdir, "fig2_2.png"), 7))
