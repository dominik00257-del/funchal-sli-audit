#!/usr/bin/env python3
"""Epoch leakage: can texture alone predict the acquisition year?

Folds are defined by pair, so both frames of a pair - and the two pairs that
share a source panorama - always fall in the same fold (Roberts et al. 2017).
All preprocessing is fitted inside the training fold via a pipeline.

Usage:  python epoch_leakage.py --frames /path/to/frames
Frames are named <epoch>_c<cluster>_<id>.jpg and are not redistributed;
retrieve them from Mapillary using the identifiers in data/pairs_v2.1_45.csv.
"""
import argparse, glob, re
import numpy as np, cv2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TREATED = {10, 11, 12, 20, 21, 22, 25, 26}
SHARED_PANORAMA = {11: 10}          # c10 and c11 come from one 2023 panorama
NAMES = ["laplacian variance", "contrast", "edge density", "high-frequency energy"]


def features(path):
    g = cv2.imread(path, 0)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1)
    return [cv2.Laplacian(g, cv2.CV_64F).var(),
            g.std(),
            float(np.mean(np.hypot(gx, gy) > 40)),
            float(np.abs(np.diff(g[::8, :].astype(float), axis=1)).mean())]


def main(frames):
    paths = sorted(glob.glob(f"{frames}/*_20*.jpg"))
    if not paths:
        raise SystemExit(f"no frames in {frames}")
    cluster = np.array([int(re.search(r"_c(\d+)_", p).group(1)) for p in paths])
    y = np.array([int(re.search(r"_(\d{4})\.jpg$", p).group(1)) == 2023
                  for p in paths]).astype(int)
    groups = np.array([SHARED_PANORAMA.get(c, c) for c in cluster])
    treated = np.isin(cluster, list(TREATED))
    X = np.array([features(p) for p in paths])
    X = X[:, X.std(0) > 1e-9]

    print(f"frames {len(paths)} | pairs {len(set(cluster))} | folds {len(set(groups))} | "
          f"treated {treated.sum()} | control {(~treated).sum()}")

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pred = cross_val_predict(model, X, y, cv=LeaveOneGroupOut(), groups=groups)

    print("\none model, folds by pair (same predictions throughout):")
    for label, mask in (("overall", np.ones(len(y), bool)),
                        ("treated", treated), ("control", ~treated)):
        acc = (pred[mask] == y[mask]).mean()
        print(f"  {label:8s} {acc:5.1%}  ({int((pred[mask] == y[mask]).sum())}/{int(mask.sum())})")

    print("\nsingle features:")
    for i in range(X.shape[1]):
        p1 = cross_val_predict(model, X[:, [i]], y, cv=LeaveOneGroupOut(), groups=groups)
        print(f"  {NAMES[i]:22s} {(p1 == y).mean():5.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    main(ap.parse_args().frames)
