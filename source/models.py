
"""
Plant Leaf Disease Classification (binary: Healthy vs Diseased) - PlantVillage (GitHub spMohanty/PlantVillage-Dataset, raw/color)
Run:  py models.py
Needs: numpy pandas matplotlib opencv-python scikit-image scikit-learn
Set DATA_DIR to the folder that contains the 15 class sub-folders.
All numbers for the report (Tables 3.2, 4.2, 5.2, Figures 2.3, 5.1-5.4) are printed/saved in OUT_DIR.
"""
import os, time, json, glob
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from features import extract, IMG_SIZE   # the 77-feature extractor, shared with predict.py
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)

DATA_DIR = r"PlantVillage"        # <-- change if needed
OUT_DIR = "plant_outputs"
MAX_PER_CLASS = None              # e.g. 500 to use a subset; None = all images
SEED = 42
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- load + features (cached) ----------
cache = os.path.join(OUT_DIR, "features.npz")
if os.path.exists(cache):
    d = np.load(cache, allow_pickle=True); X, y, cls = d["X"], d["y"], d["cls"]
else:
    X, y, cls, bad = [], [], [], 0
    for folder in sorted(os.listdir(DATA_DIR)):
        p = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(p): continue
        files = sorted(glob.glob(os.path.join(p, "*.*")))
        if MAX_PER_CLASS: files = files[:MAX_PER_CLASS]
        for fp in files:
            im = cv2.imread(fp)
            if im is None: bad += 1; continue
            X.append(extract(im)); y.append(0 if "healthy" in folder.lower() else 1); cls.append(folder)
    X, y, cls = np.array(X), np.array(y), np.array(cls)
    np.savez(cache, X=X, y=y, cls=cls); print("Unreadable files skipped:", bad)

print("Images used:", len(y), "| feature vector length:", X.shape[1])
print("Healthy:", int((y == 0).sum()), "Diseased:", int((y == 1).sum()))
cc = pd.Series(cls).value_counts().sort_index(); print(cc); cc.to_csv(os.path.join(OUT_DIR, "class_counts.csv"))

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})
cc.sort_index(ascending=False).plot.barh(ax=a); a.set_title("(a) Original classes"); a.set_xlabel("Number of images")
b.bar(["Healthy", "Diseased"], [(y == 0).sum(), (y == 1).sum()]); b.set_title("(b) Binary task")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"), dpi=200); plt.close()

# ---------- split ----------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print("Train:", len(ytr), "Test:", len(yte))

# ---------- PCA variance curve ----------
sc = StandardScaler().fit(Xtr); pca_full = PCA().fit(sc.transform(Xtr))
cum = np.cumsum(pca_full.explained_variance_ratio_) * 100
n95 = int(np.argmax(cum >= 95) + 1); print("Components for 95% variance:", n95)
plt.figure(figsize=(5.6, 3)); plt.plot(range(1, len(cum) + 1), cum, "k-o", ms=3)
plt.axhline(95, ls="--", c="gray"); plt.xlabel("Number of principal components"); plt.ylabel("Cumulative variance kept (%)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "pca_variance.png"), dpi=200); plt.close()

# ---------- models ----------
models = {
 "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7, 9], "clf__weights": ["uniform", "distance"]}),
 "SVM": (SVC(class_weight="balanced"), [{"clf__kernel": ["rbf"], "clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01]},
                                         {"clf__kernel": ["linear"], "clf__C": [0.1, 1]}]),
 "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
                   {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 30]}),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows, cms, fitted = [], {}, {}
for name, (clf, grid) in models.items():
    for use_pca in (False, True):
        steps = [("scaler", StandardScaler())] + ([("pca", PCA(n_components=0.95, random_state=SEED))] if use_pca else []) + [("clf", clf)]
        gs = GridSearchCV(Pipeline(steps), grid, cv=cv, scoring="f1", n_jobs=-1)
        t0 = time.time(); gs.fit(Xtr, ytr); tt = time.time() - t0
        pred = gs.predict(Xte)
        r = dict(Model=name, Features="With PCA" if use_pca else "Without PCA",
                 Accuracy=accuracy_score(yte, pred), Precision=precision_score(yte, pred),
                 Recall=recall_score(yte, pred), F1=f1_score(yte, pred), TrainTime_s=tt,
                 CV_F1=gs.best_score_, BestParams=json.dumps(gs.best_params_, default=str))
        if use_pca: r["PCA_components"] = gs.best_estimator_.named_steps["pca"].n_components_
        rows.append(r); cms[(name, use_pca)] = confusion_matrix(yte, pred); print(r)
        fitted[(name, use_pca)] = gs.best_estimator_   # tuned pipeline, refitted on the whole training set
res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False); print(res.round(4).to_string())

# ---------- winner: highest cross-validated F1 on the training set (the test set is not used to choose) ----------
win = res.sort_values("CV_F1", ascending=False).iloc[0]
print(f"\nBest model: {win.Model} ({win.Features}) | cross-validated F1 = {win.CV_F1:.4f} | "
      f"on the test set: F1 = {win.F1:.4f}, Accuracy = {win.Accuracy:.4f} | settings: {win.BestParams}")

# save the winner (scaler + optional PCA + classifier) so predict.py can classify new leaf photos
best_path = os.path.join(OUT_DIR, "best_model.joblib")
joblib.dump({"model": fitted[(win.Model, win.Features == "With PCA")], "name": win.Model, "features": win.Features,
             "f1": float(win.F1), "accuracy": float(win.Accuracy), "img_size": IMG_SIZE}, best_path)
print("Saved best model to", best_path)

# ---------- charts ----------
names = list(models); w = 0.35; xs = np.arange(len(names))
plt.figure(figsize=(6, 3)); 
for i, (lab, flag) in enumerate([("Without PCA", False), ("With PCA", True)]):
    v = [res[(res.Model == n) & (res.Features == lab)].Accuracy.values[0] * 100 for n in names]
    plt.bar(xs + (i - .5) * w, v, w, label=lab)
plt.xticks(xs, names); plt.ylabel("Accuracy (%)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "accuracy_comparison.png"), dpi=200); plt.close()

best = res[res.Features == "Without PCA"]
plt.figure(figsize=(6, 3))
for i, m in enumerate(["Precision", "Recall", "F1"]):
    plt.bar(xs + (i - 1) * 0.25, best[m].values * 100, 0.25, label=m)
plt.xticks(xs, names); plt.ylabel("Score (%)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "prf_comparison.png"), dpi=200); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(9, 3))
for ax, n in zip(axs, names):
    cm = cms[(n, False)]; ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Healthy", "Diseased"]); ax.set_yticklabels(["Healthy", "Diseased"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(n)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "confusion_matrices.png"), dpi=200); plt.close()
print("Done. See", OUT_DIR)
