"""見やすい版：直した絵の、輪郭と明暗をはっきりさせる。人が見るための絵で、確かめるための絵ではない。

輪郭：「くっきり」（kukkiri）で描き直す。写っている細かさに近い大きさまで縮めてから描くので、拡大のにじみが残らない。
      線の込み入った所（番号・字・細い縞）は、線のつなぎ方を読み違えると別の字に見えるので、直した絵のまま残す。
明暗：暗い絵だけ、見える明るさまで持ち上げる。昼の絵は変えない。
字の読み取りはしない。読めない番号は、読めないまま。"""
from __future__ import annotations

import cv2
import numpy as np

from . import kukkiri

LUMA = np.float32((.299, .587, .114))
FINE = 1.25                # 元の画素の何倍の細かさから描き直すか（1.25・1.5・2 のうち、13 枚の平均で、答えにいちばん近い）
KNOT = .10, .22            # 線の込み入り具合：これより少なければ描き直し、これより多ければ直した絵のまま（これより広く描き直すと、暗い所に、無い形が出た）
NEAR = 1.2, 2.5            # 込み入り具合を見る広さと、ならす広さ（元の画素）
MIDDLE = 70.               # 絵のまん中の明るさがこれより暗ければ、持ち上げる
LIFT = .7                  # その指数の下限
TINT = .4                  # 持ち上げた時に、色味を強める割合（1 なら明るさと同じだけ）


def tangled(a: np.ndarray, k: float) -> np.ndarray:
    """いろいろな向きの縁がつまった所（0〜1）。まっすぐな輪郭では 0"""
    g = cv2.GaussianBlur(np.float32(a), (0, 0), .4 * k)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8 * k, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8 * k
    xx, yy, xy = (cv2.GaussianBlur((q).sum(2), (0, 0), NEAR[0] * k) for q in (x * x, y * y, x * y))
    whole = xx + yy
    many = cv2.GaussianBlur(whole - np.sqrt((xx - yy) ** 2 + 4 * xy * xy), (0, 0), .6 * k) / (cv2.GaussianBlur(whole, (0, 0), .6 * k) + 60.)
    much = np.clip((many - KNOT[0]) / (KNOT[1] - KNOT[0]), 0, 1)
    return np.clip(cv2.GaussianBlur(cv2.dilate(much, np.ones((2 * k + 1, 2 * k + 1), np.uint8)), (0, 0), .8 * k), 0, 1)


def drawn(a: np.ndarray, k: int) -> np.ndarray:
    h, w = a.shape[:2]
    size = max(8, round(w / k * FINE)), max(8, round(h / k * FINE))
    small = np.uint8(np.clip(np.rint(cv2.resize(np.float32(a), size, interpolation=cv2.INTER_AREA)), 0, 255))
    return np.float32(kukkiri.enlarge(np.dstack([small, np.full(small.shape[:2], 255, np.uint8)]), (w, h), text=False)[0][..., :3])


def brighter(a: np.ndarray) -> np.ndarray:
    y = a @ LUMA
    middle = max(float(np.median(y)), 2.)
    if middle >= MIDDLE:
        return a
    power = max(LIFT, float(np.log(MIDDLE / 255) / np.log(middle / 255)))
    b = 255 * (np.clip(y, 0, 255) / 255) ** power
    out = b[..., None] + (a - y[..., None]) * (1 + TINT * (b / np.maximum(y, 1.) - 1))[..., None]
    return np.clip(out, 0, 255)


def easier(a: np.ndarray, k: int) -> np.ndarray:
    """a：k 倍に直した絵（0〜255、h × w × 3）"""
    t = tangled(a, k)[..., None]
    return brighter(np.clip(drawn(a, k) * (1 - t) + np.float32(a) * t, 0, 255))
