"""
The 77 hand-crafted features used for every leaf image.
Shared by models.py (training) and predict.py (classifying new photos), so both use exactly the same features.
"""
import numpy as np, cv2
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

IMG_SIZE = 128


def extract(img_bgr):
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f = []
    for ch, rng in zip(range(3), [180, 256, 256]):           # 48 colour (HSV histograms)
        h = cv2.calcHist([hsv], [ch], None, [16], [0, rng]).flatten()
        f += list(h / (h.sum() + 1e-9))
    px = img.reshape(-1, 3) / 255.0
    f += list(px.mean(0)) + list(px.std(0))                  # 6 colour (RGB mean/std)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, 8, 1, "uniform")        # 10 texture (LBP)
    f += list(np.bincount(lbp.astype(int).ravel(), minlength=10) / lbp.size)
    g = graycomatrix(gray, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=256, symmetric=True, normed=True)
    f += [graycoprops(g, p).mean() for p in
          ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]]   # 5 texture (GLCM)
    _, m = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    f.append(m.mean() / 255.0)                               # 1 shape (area ratio)
    hu = cv2.HuMoments(cv2.moments(m, binaryImage=True)).flatten()
    f += list(-np.sign(hu) * np.log10(np.abs(hu) + 1e-30))   # 7 shape (Hu moments)
    return f
