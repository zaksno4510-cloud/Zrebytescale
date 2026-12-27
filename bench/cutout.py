"""半透明の無い、1 px の段々の切り抜き（答えつき）：外枠の試験と測り用。人の形の絵を、ここで曲線から描く（自作。著作物は使わない）。

使い方：python bench/cutout.py [倍率 …]                    方式ごとに、外枠が答えからどれだけ外れているか（元の画素の何 px か）を測る
        python bench/cutout.py --draw フォルダ             入力と答えの PNG を書き出す

  ずれ   外枠と、答えの外枠との間の距離（平均・大きい方から 5 % の所）
  波     そのうち、外枠に沿って細かく行き来する分（段々の残り）
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
U = 16                                   # 答えは、入力の何倍の細かさで持つか


def _curve(p, n=40):
    """点をなめらかにつないだ、閉じていない線"""
    p = np.float64(p)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])]
    return np.vstack([*out, p[-1:]])


def _lock(root, tip, wide, bow, r):
    """髪の束：根元が太く、先がとがる"""
    a, b = np.float64(root), np.float64(tip)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.float64([-d[1], d[0]])
    m = (a + b) / 2 + n * bow
    return np.vstack([_curve([a - n * wide / 2, m - n * wide * .33, b]), _curve([b, m + n * wide * .33, a + n * wide / 2])])


def paint(seed: int = 0, size: int = 160):
    """(size*U の RGB, size*U の外枠 0/255)。髪・顔・肩・まっすぐな板（ゆるい坂と角）"""
    r = np.random.default_rng((seed, 71))
    N, s = size * U, size / 160
    shapes = []
    hair, skin, cloth, board = [tuple(int(v) for v in c) for c in ((r.integers(40, 200), r.integers(40, 120), r.integers(60, 220)), (250, 222, 202), r.integers(60, 230, 3), (236, 214, 120))]
    cx, cy = 66 + r.uniform(-4, 4), 62 + r.uniform(-3, 3)
    t = np.linspace(0, 2 * np.pi, 200)
    turn = np.deg2rad(r.uniform(2, 7) * r.choice([-1, 1]))               # ゆるい坂：数 px に 1 段
    b = np.float64([[-23, -44], [23, -44], [23, 44], [-23, 44]]) @ np.float64([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]) + (128, 72)
    for i in range(9):                                                   # 後ろ髪
        a = np.pi * (.02 + i / 8.4) + r.uniform(-.05, .05)
        end = (cx + np.cos(a) * r.uniform(40, 58), cy + np.sin(a) * r.uniform(46, 66))
        shapes.append((hair, _lock((cx + np.cos(a) * 22, cy + np.sin(a) * 18), end, r.uniform(7, 15), r.uniform(-7, 7), r)))
    shapes.append((cloth, np.vstack([_curve([(cx - 52, 172), (cx - 44, 128), (cx - 12, 108)]), _curve([(cx + 12, 108), (cx + 44, 128), (cx + 52, 172)])])))
    shapes.append((board, b))
    shapes.append((hair, np.column_stack([cx + 33 * np.cos(t), cy - 6 + 34 * np.sin(t)])))
    shapes.append((skin, np.column_stack([cx + 26 * np.cos(t), cy + 6 + 30 * np.sin(t) * (1 + .12 * np.sin(t))])))
    for i in range(6):                                                   # 前髪と、はねた毛
        x = cx - 28 + i * 11
        shapes.append((hair, _lock((x, cy - 28), (x + r.uniform(-6, 6), cy + r.uniform(-4, 10)), r.uniform(9, 13), r.uniform(-3, 3), r)))
    for i in range(3):
        a = -np.pi * r.uniform(.2, .8)
        shapes.append((hair, _lock((cx + np.cos(a) * 28, cy - 8 + np.sin(a) * 28), (cx + np.cos(a) * 52, cy - 4 + np.sin(a) * 50), r.uniform(4, 7), r.uniform(-9, 9), r)))
    img, mask = np.full((N, N, 3), 255, np.uint8), np.zeros((N, N), np.uint8)
    for c, p in shapes:
        q = [np.int32(np.rint(p * s * U * 16))]
        cv2.fillPoly(img, q, c, cv2.LINE_AA, 4)
        cv2.fillPoly(mask, q, 255, shift=4)
        cv2.polylines(img, q, True, (42, 30, 38), int(1.7 * U * s), cv2.LINE_AA, 4)
        cv2.polylines(mask, q, True, 255, int(1.7 * U * s), shift=4)
    for sx in (-10, 10):
        cv2.ellipse(img, (int((cx + sx) * s * U), int((cy + 9) * s * U)), (int(4.2 * s * U), int(6 * s * U)), 0, 0, 360, (60, 40, 60), -1, cv2.LINE_AA)
    return img, mask


def cut(img, mask, u: int = U) -> np.ndarray:
    """1/u に縮めて、外枠は半分より多い画素だけを残す（RGBA）"""
    h, w = mask.shape[0] // u, mask.shape[1] // u
    a = cv2.resize(np.float32(mask) / 255, (w, h), interpolation=cv2.INTER_AREA)
    c = cv2.resize(np.float32(img) * (np.float32(mask) / 255)[..., None], (w, h), interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-3)[..., None]
    on = a >= .5
    return np.dstack([np.uint8(np.clip(np.rint(c), 0, 255)) * on[..., None], np.uint8(on) * 255])


def off(alpha, mask) -> tuple[float, float, float]:
    """(ずれの平均, 大きい方から 5 % の所, 波)。元の画素の何 px か"""
    m = mask > 127
    far = cv2.distanceTransform(np.uint8(m), cv2.DIST_L2, 5) - cv2.distanceTransform(np.uint8(~m), cv2.DIST_L2, 5)
    k = alpha.shape[0] * U / mask.shape[0]                               # 出力の、入力に対する倍率
    big = cv2.copyMakeBorder(alpha, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    lines = cv2.findContours(np.uint8(big > 127), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    all_, wave = [], []
    f = np.float32(alpha)
    gy, gx = cv2.Sobel(f, cv2.CV_32F, 0, 1, scale=1 / 8), cv2.Sobel(f, cv2.CV_32F, 1, 0, scale=1 / 8)
    for p in lines:
        p = p[:, 0].astype(np.float64) - 1
        p = p[(p.min(1) > 2 * k) & (p[:, 0] < alpha.shape[1] - 1 - 2 * k) & (p[:, 1] < alpha.shape[0] - 1 - 2 * k)]
        if len(p) < 12 * k:
            continue
        x, y = p[:, 0].astype(int), p[:, 1].astype(int)
        g = np.stack([gx[y, x], gy[y, x]], 1)
        n = np.maximum(np.linalg.norm(g, axis=1), 1.)
        p = p - (g / n[:, None]) * np.clip((f[y, x] - 127.5) / n, -1, 1)[:, None]                       # 画素より細かい、縁の場所
        q = (p + .5) * (U / k) - .5
        d = map_coordinates(far, [q[:, 1], q[:, 0]], order=1) / U
        all_.append(d)
        w = int(6 * k) | 1                                               # 6 px より細かい行き来
        wave.append(d - np.convolve(np.pad(d, w // 2, mode="edge"), np.ones(w) / w, "valid"))
    d, v = np.abs(np.concatenate(all_)), np.concatenate(wave)
    return float(d.mean()), float(np.quantile(d, .95)), float(np.sqrt(np.mean(np.minimum(np.abs(v), .8) ** 2)))


def main(a) -> None:
    from zrebytescale.draw.enlargefolder import one
    if a[:1] == ["--draw"]:
        out = Path(a[1])
        out.mkdir(parents=True, exist_ok=True)
        for seed in range(3):
            img, mask = paint(seed)
            for name, p in (("入力", cut(img, mask)), ("答え", np.dstack([img, mask]))):
                cv2.imencode(".png", cv2.cvtColor(p, cv2.COLOR_RGBA2BGRA))[1].tofile(out / f"{seed}_{name}.png")
        return
    for k in [int(v) for v in a] or (2, 4):
        for way in ("補間", "auto", "kirei", "kukkiri"):
            got = []
            for seed in range(3):
                img, mask = paint(seed)
                x = cut(img, mask)
                y = cv2.resize(x, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if way == "補間" else one(x, k, way)[0]
                got.append(off(y[..., 3], mask))
            print(f"{k} 倍　{way:8}　ずれ {np.mean([g[0] for g in got]):.3f}　大きい所 {np.mean([g[1] for g in got]):.3f}　波 {np.mean([g[2] for g in got]):.3f} px", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
