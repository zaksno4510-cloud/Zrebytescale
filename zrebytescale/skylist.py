"""仕上がった空から、星の表を作る（場所・明るさ・確かさ。近い組は一緒に当てはめる）。`sky` の最後の段。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from .skyread import FIND


def catalogue(pic: np.ndarray, err: np.ndarray, score: np.ndarray, used: np.ndarray, faint: np.ndarray, fwhm: float, k: int, level_: float = FIND, cover: np.ndarray | None = None) -> np.ndarray:
    """(x, y, 明るさ, 明るさの誤差, 雑音の何倍, 形の合い具合)。x・y は基準の写真の座標（左上の画素の真ん中が 0, 0）"""
    n = _near(fwhm, k)
    flat = score
    edge = int(np.ceil(fwhm * k))                                        # 端と、写真の足りない所では、星を数えない
    if cover is not None:                                                # 広い空：写真の端で切れた星は、その写真には写っていないとみなす
        cover = cv2.erode(np.float32(cover), np.ones((2 * edge + 1,) * 2, np.uint8))
    safe = np.zeros(pic.shape, np.uint8)
    safe[edge:-edge, edge:-edge] = used[edge:-edge, edge:-edge] >= (.4 * np.median(used) if cover is None else np.maximum(.4 * cover, 2)[edge:-edge, edge:-edge])          # 1 枚しか写っていない所では、宇宙線と見分けられない
    flat = np.where(cv2.erode(cv2.medianBlur(safe, 5), np.ones((3, 3), np.uint8)) > 0, flat, 0)
    s = fwhm / 2.3548 * k
    found = np.zeros((0, 2))
    fit = np.zeros((0, 6))
    left = np.float32(pic)
    for turn in range(3):
        if turn == 0:
            size = max(3, int(np.ceil(.9 * fwhm * k)) | 1)
            y, x = np.nonzero((flat == maximum_filter(flat, size)) & (flat > level_))
        else:                                                            # 見つけた星を引いた残りから、すぐ隣の星と、暗い星を探す
            r = left - _soft(left, n)
            r = cv2.GaussianBlur(r, (0, 0), .5 * s)
            model = pic - left
            bar = 1.2 * level_ * err + .06 * cv2.dilate(np.float32(model), np.ones((int(2 * fwhm * k) | 1,) * 2, np.uint8))
            y, x = np.nonzero((r == maximum_filter(r, 3)) & (r > bar) & (flat > level_))
        if not len(x):
            break
        new = np.column_stack([x, y]).astype(float)
        if len(found):
            new = new[cKDTree(found).query(new)[0] > .45 * fwhm * k]
        if not len(new) and turn:
            break
        found = np.vstack([found, new])
        for _ in range(6):                                               # 弱すぎる物・遠くへ動いた物を捨てたら、残りを当てはめ直す（打ち消し合う組を残さない）
            fit = _joint(pic, found, s)
            y, x = np.clip(np.rint(fit[:, 1]).astype(int), 0, pic.shape[0] - 1), np.clip(np.rint(fit[:, 0]).astype(int), 0, pic.shape[1] - 1)
            good = (fit[:, 2] / k ** 2 > .8 * level_ * faint[y, x]) & (fit[:, 3] < 1.4 * s)
            if good.all():
                break
            found = found[good]
        fit = fit[good]
        found = fit[:, :2]
        if not len(found):
            break
        left = np.float32(pic - _paint(pic.shape, fit, s))
    if not len(fit):
        return np.zeros((0, 6))
    y, x = np.clip(np.rint(fit[:, 1]).astype(int), 0, pic.shape[0] - 1), np.clip(np.rint(fit[:, 0]).astype(int), 0, pic.shape[1] - 1)
    light, wrong = fit[:, 2] / k ** 2, faint[y, x] / np.sqrt(.9)
    out = np.column_stack([(fit[:, 0] + .5) / k - .5, (fit[:, 1] + .5) / k - .5, light, wrong, light / wrong, fit[:, 4]])
    out = out[(flat[y, x] > level_) & (light > level_ * wrong) & (fit[:, 3] < s) & (fit[:, 4] < .5)]           # どちらの測り方でも、確かな物だけ
    return out[np.argsort(-out[:, 2], kind="stable")]


def _near(fwhm: float, k: int) -> int:
    """空の明るさを読む、まわりの広さ（仕上げの画素）"""
    return max(15, int(8 * fwhm * k) | 1)


def _soft(a: np.ndarray, n: int) -> np.ndarray:
    """まわりの、星を除いた明るさ"""
    q = max(1, n // 12)
    small = cv2.resize(a, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA) if q > 1 else np.float32(a)
    from scipy.ndimage import percentile_filter
    return cv2.resize(cv2.GaussianBlur(np.float32(percentile_filter(small, 45, max(5, n // q) | 1)), (0, 0), 1.5), a.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _dot(p, s, y0, y1, x0, x1):
    y, x = np.mgrid[y0:y1, x0:x1]
    return np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / (2 * s * s)) / (2 * np.pi * s * s)


def _box(p, s, shape, wide):
    x, y = int(round(p[0])), int(round(p[1]))
    return max(0, y - wide), min(shape[0], y + wide + 1), max(0, x - wide), min(shape[1], x + wide + 1)


def _paint(shape, fit, s) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    wide = int(np.ceil(4.5 * s))
    for q in fit:
        a, b, c, d = _box(q, s, shape, wide)
        if b > a and d > c:
            out[a:b, c:d] += np.float32(q[2] * _dot(q, s, a, b, c, d))
    return out


def _joint(pic, at, s) -> np.ndarray:
    """近い星どうしは、いっしょに当てはめる：(x, y, 量, はじめの場所からの動き, 合い具合, 0)"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    near = cKDTree(at).query_pairs(3.2 * s, output_type="ndarray")
    g = connected_components(csr_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])), (len(at), len(at))), directed=False)[1] if len(near) else np.arange(len(at))
    out = np.zeros((len(at), 6))
    out[:, :2] = at
    wide = int(np.ceil(2.6 * s))
    for name in np.unique(g):
        me = np.flatnonzero(g == name)
        p = at[me].copy()
        lo, hi = np.floor(p.min(0)).astype(int) - wide, np.ceil(p.max(0)).astype(int) + wide + 1
        y0, y1, x0, x1 = max(lo[1], 0), min(hi[1], pic.shape[0]), max(lo[0], 0), min(hi[0], pic.shape[1])
        if len(me) > 60 or y1 - y0 < 3 or x1 - x0 < 3:                   # 込み入りすぎた所は、1 つずつ
            continue
        v = np.float64(pic[y0:y1, x0:x1])
        y, x = np.mgrid[y0:y1, x0:x1]
        near_ = np.min([(x - q[0]) ** 2 + (y - q[1]) ** 2 for q in p], axis=0) < wide ** 2
        first, f = p.copy(), np.zeros(len(me))
        for turn in range(7):
            D = np.stack([_dot(q, s, y0, y1, x0, x1) for q in p])
            J = [*D, np.ones_like(v)]
            if turn:
                J += [f[i] * D[i] * (x - p[i, 0]) / s ** 2 for i in range(len(me))] + [f[i] * D[i] * (y - p[i, 1]) / s ** 2 for i in range(len(me))]
            J = np.stack([q[near_] for q in J], 1)
            c = np.linalg.lstsq(J.T @ J + np.eye(J.shape[1]) * 1e-12 * np.trace(J.T @ J), J.T @ v[near_], rcond=None)[0]
            f = c[:len(me)]
            if turn:
                n = len(me)
                p = first + np.clip(p + np.clip(np.column_stack([c[n + 1:2 * n + 1], c[2 * n + 1:]]), -.4 * s, .4 * s) - first, -1.5 * s, 1.5 * s)
        r = v - sum(f[i] * _dot(p[i], s, y0, y1, x0, x1) for i in range(len(me))) - c[len(me)]
        out[me, :2], out[me, 2] = p, f
        out[me, 3] = np.linalg.norm(p - first, axis=1)
        out[me, 4] = float(np.sqrt((r[near_] ** 2).mean()) / max(np.abs(f).max() / (2 * np.pi * s * s), 1e-30))
    return out
