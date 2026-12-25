"""パースの強い背景の素材を、計算で描く（自作。だれの絵も使っていない）。

箱を並べた街を、画素ごとに視線を飛ばして描く。カメラを動かせば、手前と奥で動く量の違う連番になり、どの大きさの答えも作れる。
    python bench/perspective.py <出力フォルダ> [場面 …]
場面ごとに <場面>.png（1920 の答え）と、連番 <場面>.dolly/（480 の 8 コマ、x2.png が 0 コマ目の 960 の答え）を書く。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

C = lambda s: np.float32([int(s[i:i + 2], 16) for i in (0, 2, 4)])      # noqa: E731
LINE = C("2a2433")


def _hash(a, b, seed=0):
    v = np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453
    return (v - np.floor(v)).astype(np.float32)


def _mix(a, b, t):
    return a + (b - a) * t[..., None]


def _frame(u, v, w, h, wide):
    """w×h のます目の、線からの内側なら 1"""
    a, b = np.mod(u, w), np.mod(v, h)
    return (np.minimum(a, w - a) > wide / 2) & (np.minimum(b, h - b) > wide / 2)


def stones(u, v, base, w=.55, h=.32):
    row = np.floor(v / h)
    u = u + (np.mod(row, 2) * .5 + _hash(row, 0 * row) * .2) * w
    tone = _hash(np.floor(u / w), row)
    c = _mix(C(base) * .86, C(base) * 1.08, tone)
    return np.where(_frame(u, v, w, h, .022)[..., None], c, C(base) * .45)


def tiles(u, v, one, two, w=.6):
    odd = np.mod(np.floor(u / w) + np.floor(v / w), 2)
    return np.where(_frame(u, v, w, w, .014)[..., None], _mix(C(one), C(two), odd), LINE)


def windows(u, v, wall, w=1.5, h=1.9):
    a, b = np.mod(u, w), np.mod(v, h)
    c = np.broadcast_to(C(wall), u.shape + (3,)).copy()
    sill = (np.abs(b - .42) < .05) & (np.abs(a - w / 2) < .5)
    c[sill] = C(wall) * 1.15
    hole = (np.abs(a - w / 2) < .42) & (b > .5) & (b < 1.55)
    inside = (np.abs(a - w / 2) < .38) & (b > .54) & (b < 1.51)
    lit = _hash(np.floor(u / w), np.floor(v / h), 3) > .7
    c[hole] = LINE
    c[inside] = np.where(lit[inside, None], C("f6d58a"), C("6f93b8"))
    c[inside & ((np.abs(a - w / 2) < .02) | (np.abs(b - 1.02) < .02))] = LINE
    c[np.abs(b) < .03] = C(wall) * .6
    c[(np.mod(v, .16) < .012) & ~hole & ~sill] = C(wall) * .86
    return c


def panels(u, v, wall):
    c = np.where(_frame(u, v, 1.1, 1.4, .03)[..., None], C(wall), C(wall) * .5)
    a, b = np.mod(u, 1.1), np.mod(v, 1.4)
    edge = np.maximum(np.abs(a - .55) / .4, np.abs(b - .7) / .55)
    return np.where((np.abs(edge - 1) < .03)[..., None], C(wall) * .62, c)


def flat(u, v, col):
    return np.broadcast_to(C(col), u.shape + (3,))


# 箱：(小さい角, 大きい角, 塗り方, 色 …)。x 右・y 上・z 奥
def _street():
    r = np.random.default_rng(4)
    out = [((-9, -.2, -6), (9, 0, 90), stones, "b9ad9c")]
    for side in (-1, 1):
        z = -5.
        while z < 70:
            d, h = r.uniform(5, 8), r.uniform(6, 13)
            x = sorted((side * r.uniform(3, 3.5), side * 9))
            out.append(((x[0], 0, z), (x[1], h, z + d - .15), windows, ("c9b49a", "d8c7a8", "a7b0b8", "c79f86", "bfa7a0")[r.integers(5)]))
            z += d
        out += [((side * 2.6 - .06, 0, q - .06), (side * 2.6 + .06, 3.6, q + .06), flat, "33303c") for q in range(3, 50, 5)]
        out += [((side * 2.6 - .16, 3.6, q - .16), (side * 2.6 + .16, 4.05, q + .16), flat, "f3e2b0") for q in range(3, 50, 5)]
    return out + [((-3, 0, 78), (3, 9, 80), windows, "b59a8a")]


def _hall():
    out = [((-3, -.2, -6), (3, 0, 45), tiles, "e6dcc8", "7e4a44"), ((-3, 4.4, -6), (3, 4.6, 45), panels, "d8cdbb"), ((-3.4, 0, -6), (-3, 4.4, 45), panels, "c7a98a"),
           ((3, 0, -6), (3.4, 4.4, 45), windows, "cdb79c"), ((-3, 0, 45), (3, 4.4, 46), windows, "b99f85")]
    return out + [((s * 2.55 - .18, 0, q - .18), (s * 2.55 + .18, 4.4, q + .18), stones, "d9d2c6") for q in range(2, 44, 3) for s in (-1, 1)]


def _terrace():
    out = [((-30, -.2, -6), (30, 0, 60), stones, "c2b8aa"), ((-30, 1., 9), (30, 1.16, 9.35), flat, "d6cec2"), ((-30, 0, 9), (30, .14, 9.35), flat, "cfc6b9")]
    out += [((q * .42 - .07, .14, 9.1), (q * .42 + .07, 1., 9.25), flat, "ddd6ca") for q in range(-30, 60)]
    return out + [((q, 0, 26), (q + 5, h, 32), windows, w) for q, h, w in ((-12, 9, "c9b49a"), (-6.5, 12, "a7b0b8"), (1, 8, "d8c7a8"), (8, 14, "c79f86"), (15, 10, "bfa7a0"), (22, 12, "c9b49a"))]


#          箱        目の位置          左右° 上下° 傾き° 画角°
SCENES = {"street": (_street, (.5, 1.5, 0), 4, 2, 0, 84), "lookup": (_street, (-.6, 1.4, 6), -12, 42, 4, 92), "hall": (_hall, (-.8, 1.1, 0), 6, -2, 0, 88), "terrace": (_terrace, (0, 1.7, 0), 38, -8, 0, 86)}


def shoot(name: str, size: int, move=(0., 0., 0.), turn: float = 0., fine: int = 3) -> np.ndarray:
    """RGB float32。move：カメラの動き（右・上・前、場面の単位）　fine：画素の中を fine×fine 回見て平均する"""
    make, eye, yaw, pitch, roll, fov = SCENES[name]
    y, p, r = np.radians([yaw + turn, pitch, roll])
    Y = np.float64([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    P = np.float64([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    R = np.float64([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    turnit = (Y @ P @ R).astype(np.float32)
    o = np.float32(np.float64(eye) + Y @ np.float64(move))
    f, boxes = np.float32(1 / np.tan(np.radians(fov) / 2)), make()
    out = np.zeros((size, size, 3), np.float32)
    for part in np.array_split(np.arange(size), max(1, size // 240)):
        for sy in range(fine):
            for sx in range(fine):
                gx = (np.arange(size) + (sx + .5) / fine) / size * 2 - 1
                gy = 1 - (part + (sy + .5) / fine) / size * 2
                d = np.stack(np.broadcast_arrays(gx[None], gy[:, None], f), -1).astype(np.float32) @ turnit.T
                d = np.where(np.abs(d) < 1e-6, np.float32(1e-6), d)
                near, who, face = np.full(d.shape[:2], 1e9, np.float32), np.full(d.shape[:2], -1), np.zeros(d.shape[:2], np.int8)
                for i, (lo, hi, *_) in enumerate(boxes):
                    a, b = (np.float32(lo) - o) / d, (np.float32(hi) - o) / d
                    t0, t1 = np.minimum(a, b), np.maximum(a, b)
                    enter = t0.max(-1)
                    hit = (enter < t1.min(-1)) & (enter > .05) & (enter < near)
                    near[hit], who[hit], face[hit] = enter[hit], i, t0.argmax(-1)[hit]
                up = np.clip(d[..., 1] / np.linalg.norm(d, axis=-1), 0, 1)
                c = _mix(C("dcecf6"), C("4f8fd6"), up ** .6)
                at = o + d * np.where(who < 0, 0, near)[..., None]
                for i in np.unique(who[who >= 0]):
                    lo, hi, paint, *col = boxes[i]
                    for ax, (p0, p1), shade in ((0, (2, 1), .84), (1, (0, 2), 1.), (2, (0, 1), .94)):
                        m = (who == i) & (face == ax)
                        if m.any():
                            q = at[m]
                            edge = np.min([np.minimum(q[:, e] - lo[e], hi[e] - q[:, e]) for e in (p0, p1)], axis=0)
                            c[m] = np.where((edge < .018)[:, None], LINE, paint(q[:, p0], q[:, p1], *col) * shade)
                far = np.where(who < 0, 0, 1 - np.exp(-near / 70))
                out[part] += _mix(c, C("cfe0ee"), far)
    return np.clip(out / fine ** 2, 0, 255)


# カメラの動き：右・上・前・左右の向き。手前の床は数 px、奥はほとんど動かない
WALK = [(0, 0, 0, 0), (.012, .004, .02, .05), (.021, -.006, .045, -.04), (.034, .005, .07, .09), (.04, -.003, .09, .02), (.055, .006, .115, -.07), (.063, 0, .14, .06), (.077, .005, .16, -.02)]


def write(name: str, out: Path) -> None:
    small = lambda a, n: cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)      # noqa: E731
    save = lambda p, a: cv2.imwrite(str(p), np.uint8(np.clip(np.rint(a), 0, 255))[..., ::-1])      # noqa: E731
    d, r = out / f"{name}.dolly", np.random.default_rng(7)
    d.mkdir(parents=True, exist_ok=True)
    big = shoot(name, 1920)
    save(out / f"{name}.png", big)
    save(d / "x2.png", small(big, 960))
    for i, (*move, turn) in enumerate(WALK):
        a = small(big, 480) if i == 0 else shoot(name, 480, move, turn, 8)
        save(d / f"{i:04d}.png", a + r.normal(0, 2, a.shape))


if __name__ == "__main__":
    for n in sys.argv[2:] or SCENES:
        write(n, Path(sys.argv[1]))
