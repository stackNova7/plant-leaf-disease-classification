# Plant Leaf Disease Classification Using Machine Learning

Case study for **Machine Learning (BAI503)**, B.E. Artificial Intelligence & Machine Learning,
BMS Institute of Technology and Management (VTU), academic year 2026–27.
By Nandan T and Deepak Kumar, under the guidance of Dr. Deepak D J.

A leaf photograph is classified as **Healthy** or **Diseased**. Each image is turned into 77
hand-crafted features (colour, texture, shape), and three classifiers — **KNN, SVM and Random
Forest** — are tuned and compared, each with and without **PCA**.

The full report is [`Plant_Leaf_Disease_Classification_ML_Report.pdf`](Plant_Leaf_Disease_Classification_ML_Report.pdf).

## Results (test set: 4,558 images)

| Model | Features | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| KNN | Without PCA | 98.53% | 98.88% | 99.41% | 99.15% |
| KNN | With PCA | 98.40% | 98.78% | 99.36% | 99.07% |
| **SVM** | **Without PCA** | **99.45%** | **99.67%** | **99.69%** | **99.68%** |
| SVM | With PCA | 99.28% | 99.52% | 99.64% | 99.58% |
| Random Forest | Without PCA | 99.17% | 99.46% | 99.57% | 99.51% |
| Random Forest | With PCA | 97.74% | 98.23% | 99.16% | 98.69% |

**Best model:** SVM with an RBF kernel (C = 10, gamma = scale) on all 77 features. PCA keeps 41 of
77 components (95% variance); it speeds up training but lowers accuracy for every model.
Precision, recall and F1 are for the diseased class. Full numbers: [`source/plant_outputs/results.csv`](source/plant_outputs/results.csv).

## How the best model is chosen

1. 80/20 stratified train/test split (seed 42): 18,229 training and 4,558 test images.
2. For each model, a grid search with 5-fold stratified cross-validation on the training set picks
   the settings with the highest **F1-score for the diseased class** (the classes are imbalanced,
   about 1 healthy : 6 diseased, so accuracy alone would be misleading).
3. The model with the highest cross-validated F1 on the training set wins: SVM without PCA (99.62%).
   The test set plays no part in the choice; it only shows how well the models do on unseen images.
   `models.py` prints the winner after the results table.

## Dataset

PlantVillage (Hughes and Salathé, 2015), colour images from the original public release:
<https://github.com/spMohanty/PlantVillage-Dataset> (folder `raw/color`). The 15 pepper, potato and
tomato classes are used — 22,787 images, all 256 x 256 pixels (3,221 healthy, 19,566 diseased).
Labels come from the folder names: a folder containing "healthy" is class 0, every other folder class 1.

The images are **not** stored in this repository. To download only the 15 classes (about 415 MB),
run in PowerShell from the repository folder:

```powershell
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/spMohanty/PlantVillage-Dataset pv
cd pv
git sparse-checkout set --no-cone "/raw/color/Pepper*/" "/raw/color/Potato*/" "/raw/color/Tomato*/"
git checkout
cd ..
Move-Item pv\raw\color source\PlantVillage
Remove-Item pv -Recurse -Force
```

`source/PlantVillage` should then contain the 15 class folders.

## How to run

```powershell
py -m pip install numpy pandas matplotlib opencv-python scikit-image scikit-learn
cd source
py models.py
```

`source/plant_outputs/features.npz` holds the already-extracted features, so `models.py` skips
the slow image-processing step and only trains and evaluates the models (a few minutes on a laptop).
Delete that file to extract the features again from the images (roughly 20-40 minutes on a laptop CPU).

At the end, `models.py` prints the best model and saves it to `source/plant_outputs/best_model.joblib`.

## Classify a new leaf photo

```powershell
cd source
py predict.py path\to\leaf.jpg
```

`predict.py` loads the saved best model, computes the same 77 features (from `features.py`) and prints
**Healthy** or **Diseased** for each photo. It also accepts several photos or a folder of images:
`py predict.py demo_leaves` classifies the six sample photos in `source/demo_leaves/` (3 healthy,
3 diseased), all taken from the test set, so the model never saw them during training.
The model was trained on PlantVillage photos (single leaf, plain background), so it works best on
photos taken the same way.

## Repository contents

| Path | What it is |
|---|---|
| `Plant_Leaf_Disease_Classification_ML_Report.pdf` | The case study report |
| `source/models.py` | Training, evaluation, charts; prints and saves the best model |
| `source/features.py` | The 77-feature extractor, shared by `models.py` and `predict.py` |
| `source/predict.py` | Classifies new leaf photos with the saved best model |
| `source/demo_leaves/` | Six unseen test-set leaf photos for a quick demo of `predict.py` |
| `source/plant_outputs/` | Results (`results.csv`, `class_counts.csv`), charts, run log, feature cache, `best_model.joblib` |
| `source/make_samples.py` | Sample leaf images for Figures 2.1 and 2.2 |
| `source/redraw_bar_charts.py` | Figures 5.2 and 5.4 redrawn from `results.csv` with the legend below the plot |
| `source/report.html`, `source/assets/` | Editable source of the report and its images |
