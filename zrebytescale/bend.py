"""場所ごとに違う動き（視差）の道。カメラが動くと、手前は大きく、奥は小さくずれる。絵ぜんたいで一つの動きでは合わない所のためのもの。"""
from __future__ import annotations

import cv2
import numpy as np

WINDOW = 3.          # px：動きを読む窓（ガウスの σ）
REFINE = 6           # 小さな直しの回数
HELD = 25.           # 模様の無い所で、まわりの動きに合わせる強さ


def _at(a, x, y, how=cv2.INTER_CUBIC):
    return cv2.remap(a, np.float32(x), np.float32(y), how, borderMode=cv2.BORDER_REFLECT_101)


def flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(h, w, 2)：a の (x, y) が、b の (x + 右, y + 下) に写っている。a・b：灰色、0〜255"""
    blur = lambda q, s: cv2.GaussianBlur(q, (0, 0), s)                    # noqa: E731
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    u8 = lambda q: np.uint8(np.clip(np.rint(q), 0, 255))                  # noqa: E731
    g = dis.calc(u8(a), u8(b), None)
    h, w = a.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a, b = blur(np.float32(a), .7), blur(np.float32(b), .7)
    ax, ay = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=1 / 8)
    for _ in range(REFINE):                                               # 窓ごとの最小二乗で、1 px より細かく直す
        c = _at(b, X + g[..., 0], Y + g[..., 1])
        gx, gy = (ax + cv2.Sobel(c, cv2.CV_32F, 1, 0, scale=1 / 8)) / 2, (ay + cv2.Sobel(c, cv2.CV_32F, 0, 1, scale=1 / 8)) / 2
        d = a - c
        q = 1 / (1 + (d / 12) ** 2)                                       # 大きく食い違う px（隠れた所）は、弱く
        xx, xy, yy, xd, yd = (blur(q * v, WINDOW) for v in (gx * gx, gx * gy, gy * gy, gx * d, gy * d))
        xx, yy = xx + .5, yy + .5
        det = xx * yy - xy * xy
        step = np.dstack([(yy * xd - xy * yd) / det, (xx * yd - xy * xd) / det])
        sure = (xx + yy) / (xx + yy + HELD)                               # 模様の無い所は、まわりから
        g = g + np.clip(step, -.5, .5)
        near = np.dstack([blur(g[..., i] * sure, WINDOW) for i in (0, 1)]) / np.maximum(blur(sure, WINDOW), 1e-3)[..., None]
        g = np.float32(near + (g - near) * sure[..., None])
    return g


class Bend:
    """基準の絵（k 倍）→ 一枚の写真。と、その逆向き。first：先に合わせた、絵ぜんたいの動き（stack._Road）"""
    plain = False

    def __init__(self, ref: np.ndarray, f: np.ndarray, first, size: tuple, k: int):
        (h, w), self.k, self.size = size, k, size
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        P = first.photo                                                   # 基準の場所 → 写真の場所（2×3）
        x0, y0 = P[0, 0] * X + P[0, 1] * Y + P[0, 2], P[1, 0] * X + P[1, 1] * Y + P[1, 2]
        g = flow(ref, _at(f, x0, y0))
        u, v = X + g[..., 0], Y + g[..., 1]
        there = np.dstack([P[0, 0] * u + P[0, 1] * v + P[0, 2] - X, P[1, 0] * u + P[1, 1] * v + P[1, 2] - Y])       # 基準の px ごとの、写真への動き
        back = -there                                                     # 写真の px ごとの、基準への動き（there(x) を、行き先で読み直して解く）
        for _ in range(12):
            back = -_at(there, X + back[..., 0], Y + back[..., 1], cv2.INTER_LINEAR)
        self.shift = np.float64([np.median(there[..., 0]), np.median(there[..., 1])])
        x, y = X + back[..., 0], Y + back[..., 1]
        see = np.float32((x >= 1) & (y >= 1) & (x <= w - 2) & (y <= h - 2))
        self.see = cv2.erode(np.pad(see, 1), np.ones((5, 5)))[1:-1, 1:-1]
        big = np.meshgrid(np.arange(w * k, dtype=np.float32), np.arange(h * k, dtype=np.float32))
        up = lambda q: cv2.resize(q, (w * k, h * k), interpolation=cv2.INTER_LINEAR) * k      # noqa: E731
        self.on, self.off = ([big[i] + up(q[..., i]) for i in (0, 1)] for q in (back, there))

    def go(self, big: np.ndarray, back: bool = False) -> np.ndarray:
        return _at(big, *(self.off if back else self.on), cv2.INTER_LANCZOS4).reshape(big.shape)

    def shoot(self, big: np.ndarray) -> np.ndarray:
        return cv2.resize(self.go(big), self.size[::-1], interpolation=cv2.INTER_AREA).reshape(*self.size, -1)

    def spread(self, small: np.ndarray) -> np.ndarray:
        return self.go(np.repeat(np.repeat(small, self.k, 0), self.k, 1), back=True)

    def inside(self) -> np.ndarray:
        return self.see
