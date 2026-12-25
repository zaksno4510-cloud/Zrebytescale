# 元：長編制作デスク v2.14 anime/hardup.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""二値・色数の決まった絵を、その色のまま拡大する (独立 1, 2026-12-20).

A cel painted in a few flat colours (a line made 二値, a paint to be filled or keyed by its exact colour) must come out in the same
colours: one grey pixel beside a line, and the paint tool's fill stops short of it. Each colour's own place is enlarged by itself, as a
smooth share (0–1), and each new pixel takes the colour that has the most of it. Nothing is mixed, so no new colour can appear; a slope
comes out smoother than the stairs of the original. A thin line is kept whole: a colour that is thin where it stands weighs more there."""
from __future__ import annotations

import cv2
import numpy as np

ROUND = .55            # px of the original: how far the stairs are rounded
KEPT = .75             # what the middle of a thin line is brought back to: 1 px of it comes out .8–1.0 of its width, at any slope
MOST = 2.8             # times: what a thin place weighs at most
THIN = 1.6             # px from its middle to its edge: a line this thin would lose to what is on both its sides


def enlarge(rgba: np.ndarray, size: tuple[int, int], colours: np.ndarray) -> np.ndarray:
    h, w = rgba.shape[:2]
    W, H = size
    best, out = np.full((H, W), -1, np.float32), np.zeros((H, W, 4), np.uint8)
    pad = 4
    k = W / w
    for c in colours:
        here = (rgba == c).all(-1)
        if not here.any():
            continue
        share = cv2.copyMakeBorder(here.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        middle = cv2.distanceTransform((share > 0).astype(np.uint8), cv2.DIST_L2, 3)
        thick = cv2.dilate(middle, np.ones((3, 3), np.uint8)) * share
        soft = cv2.GaussianBlur(share, (0, 0), ROUND)
        # what the rounding took from a thin line is given back along it
        line = (share > 0) & (thick <= THIN)
        if line.any():
            peak = cv2.dilate(np.where(line, soft, 0).astype(np.float32), np.ones((3, 3), np.uint8))
            soft = soft * np.where(peak > 0, np.clip(KEPT / np.maximum(peak, .05), 1, MOST), 1)
        m = np.float32([[1 / k, 0, pad + .5 / k - .5], [0, h / H, pad + .5 * h / H - .5]])
        big = cv2.warpAffine(soft, m, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        more = big > best
        best[more], out[more] = big[more], c
    return out
