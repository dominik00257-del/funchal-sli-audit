#!/usr/bin/env python3
"""Gnomonic reprojection of 2023 spherical panoramas onto 2018 frame geometry.

For each pair the 2023 equirectangular panorama is resampled to the yaw and
horizontal field of view of its 2018 perspective counterpart, so that both
epochs are coded in a common geometry. Bilinear interpolation; no pitch
correction was applied in the published renders.

Viewing angle:  rel = (cam18 - cam23 + BIT) % 360
where cam23 is taken directly from pairs_v2.1_45.csv (already corrected for
mounting geometry), and BIT = 0. The platform-level constant
PANO_YAW_OFFSET was evaluated during the azimuth audit and set to zero in the
renders used for coding; both constants are exposed below so the choice can be
inspected rather than assumed.

Images are not redistributed. Set MAPILLARY_TOKEN and run:
    python reproject.py --pairs ../data/pairs_v2.1_45.csv --out ./renders
"""
import argparse, math, os
import numpy as np, pandas as pd, requests
from PIL import Image

GRAPH = "https://graph.mapillary.com"
OUT_W, OUT_H = 900, 620
HFOV_FALLBACK = 90.0
PANO_YAW_OFFSET = 0.0
# UWAGA: BIT i PANO_YAW_OFFSET sa zerowe celowo. Kolumna cam23 w
# data/pairs_v2.1_45.csv jest juz skorygowana o geometrie montazu,
# wiec NIE dodawaj do niej +90 po raz drugi.
BIT = 0.0


def equirect_to_persp(eq, yaw_deg, hfov_deg, out_w=OUT_W, out_h=OUT_H):
    H, W = eq.shape[:2]
    f = (out_w / 2) / math.tan(math.radians(hfov_deg) / 2)
    xx, yy = np.meshgrid(np.arange(out_w) - out_w / 2 + .5,
                         np.arange(out_h) - out_h / 2 + .5)
    zz = np.full_like(xx, f)
    n = np.sqrt(xx ** 2 + yy ** 2 + zz ** 2)
    xc, yc, zc = xx / n, yy / n, zz / n
    a = math.radians(yaw_deg)
    xw = xc * math.cos(a) + zc * math.sin(a)
    zw = -xc * math.sin(a) + zc * math.cos(a)
    lon = np.arctan2(xw, zw)
    lat = np.arcsin(np.clip(yc, -1, 1))
    u = ((lon / (2 * np.pi) + .5) * W) % W
    v = np.clip((lat / np.pi + .5) * H, 0, H - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = (u0 + 1) % W, np.clip(v0 + 1, 0, H - 1)
    du, dv = (u - u0)[..., None], (v - v0)[..., None]
    q = (eq[v0, u0] * (1 - du) * (1 - dv) + eq[v0, u1] * du * (1 - dv)
         + eq[v1, u0] * (1 - du) * dv + eq[v1, u1] * du * dv)
    return q.astype(np.uint8)


def fetch(image_id, token, cache):
    path = os.path.join(cache, f"{int(image_id)}.jpg")
    if not os.path.exists(path):
        url = requests.get(f"{GRAPH}/{int(image_id)}",
                           params={"fields": "thumb_original_url",
                                   "access_token": token},
                           timeout=60).json()["thumb_original_url"]
        with open(path, "wb") as fh:
            fh.write(requests.get(url, timeout=180).content)
    return np.asarray(Image.open(path).convert("RGB"))


def main(pairs_csv, out_dir):
    token = os.environ.get("MAPILLARY_TOKEN")
    if not token:
        raise SystemExit("set MAPILLARY_TOKEN in the environment")
    cache = os.path.join(out_dir, "cache")
    os.makedirs(cache, exist_ok=True)

    pairs = pd.read_csv(pairs_csv)
    for _, r in pairs.iterrows():
        if pd.isna(r.get("pano23")) or pd.isna(r.get("cam18")):
            continue
        rel = (float(r.cam18) - float(r.cam23) + BIT + PANO_YAW_OFFSET) % 360.0
        eq = fetch(r.pano23, token, cache)
        view = equirect_to_persp(eq, rel, HFOV_FALLBACK)
        name = f"2023_c{int(r.cluster)}_{int(r.pano23)}_y{rel:.0f}.jpg"
        Image.fromarray(view).save(os.path.join(out_dir, name), quality=92)
        print(f"c{int(r.cluster):<5} rel={rel:6.1f}  -> {name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="../data/pairs_v2.1_45.csv")
    ap.add_argument("--out", default="./renders")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    main(a.pairs, a.out)
