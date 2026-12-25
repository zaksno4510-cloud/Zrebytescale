"""絵を、小数の px だけ正確にずらす。

OpenCV の INTER_CUBIC は、まっすぐな坂を最大 0.048 px、LANCZOS4 も 0.01〜0.03 px 読み違える。重ねでは、これがそのまま輪郭のぼけになるので、
「重みの合計は 1」「坂は坂のまま読む」の二つを必ず守る 8 点の重みを作って使う。
"""
from __future__ import annotations

import cv2
import numpy as np

REACH = 4      # 片側に読む画素の数


def taps(f: float) -> np.ndarray:
    """0 ≤ f < 1 だけ先を読む、8 点の重み。"""
    j = np.arange(1 - REACH, REACH + 1) - f
    w = np.sinc(j) * np.sinc(j / REACH)
    must = np.stack([np.ones_like(j), j])
    return (w + np.linalg.lstsq(must, np.array([1., 0.]) - must @ w, rcond=None)[0]).astype(np.float32)


def _row(v: float) -> np.ndarray:
    i = int(np.floor(-v))
    m = abs(i) + REACH + 1
    k = np.zeros(2 * m + 1, np.float32)
    k[m + i + 1 - REACH:m + i + 1 + REACH] = taps(-v - i)
    return k


def slide(pic: np.ndarray, right: float, down: float) -> np.ndarray:
    """中身を右へ right px、下へ down px 動かした絵。形（チャンネル 1 つの時も）は変えない。端は折り返しで埋める。"""
    if not right and not down:
        return pic.copy()
    return cv2.sepFilter2D(pic, -1, _row(right), _row(down), borderType=cv2.BORDER_REFLECT_101).reshape(pic.shape)
