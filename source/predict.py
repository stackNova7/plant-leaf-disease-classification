"""
Classify leaf photos as Healthy or Diseased with the best model saved by models.py.

Run:  py predict.py leaf.jpg                 (one photo)
      py predict.py leaf1.jpg leaf2.jpg      (several photos)
      py predict.py some_folder              (every image in a folder)

Needs plant_outputs/best_model.joblib, which models.py writes at the end of its run.
"""
import os, sys
import numpy as np, cv2, joblib
from features import extract   # the same 77 features the model was trained on

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "plant_outputs", "best_model.joblib")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
LABELS = {0: "Healthy", 1: "Diseased"}


def image_paths(args):
    for a in args:
        if os.path.isdir(a):
            for f in sorted(os.listdir(a)):
                if f.lower().endswith(IMG_EXT):
                    yield os.path.join(a, f)
        else:
            yield a


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    if not os.path.exists(MODEL_PATH):
        print("No saved model found. Run  py models.py  first; it writes", MODEL_PATH)
        return
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    print(f"Model: {saved['name']} ({saved['features']}), test accuracy {saved['accuracy'] * 100:.2f}%\n")

    counts = {"Healthy": 0, "Diseased": 0}
    for path in image_paths(sys.argv[1:]):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if os.path.isfile(path) else None
        if img is None:
            print(f"{os.path.basename(path)}: could not read this image")
            continue
        label = LABELS[int(model.predict(np.array([extract(img)]))[0])]
        counts[label] += 1
        print(f"{os.path.basename(path)}: {label}")
    if sum(counts.values()) > 1:
        print(f"\nTotal: {counts['Healthy']} healthy, {counts['Diseased']} diseased")


if __name__ == "__main__":
    main()
