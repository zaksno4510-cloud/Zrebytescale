# 元：長編制作デスク v2.14 anime/reink.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Re-ink: the drawn lines of a picture traced and drawn again with the brush, smooth and even — the clean-up
pass an animator's tracer does. Wobbly, ragged, flickering edges of generated lines (fast motion in H3
clips, the kind `stabilize` could not steady) are replaced by clean strokes along the same paths.

1. The line art comes from `lines.strength` (darker than both sides, narrower than `widest`).
2. Its one-pixel skeleton (`lines.thin`) is traced into strokes: from every end and every junction along
   the skeleton until the next end or junction; closed loops too.
3. Each stroke's path is smoothed (a moving average over `smooth` px, the ends kept), and its width (twice
   the distance to the line's edge along the skeleton) is smoothed along it and capped by the median, so a
   line does not swell where it touched a dark fill; free ends taper like a lifted pen.
4. The strokes are drawn with the brush's polygon fill (crisp, anti-aliased) into a new line strength, and
   the picture is repainted from the old line strength to the new one (`lines._paint`: line colour from the
   nearest line, fill from the nearest fill), so only the lines change.

For a video every frame is re-inked on its own (the same input gives the same strokes); `--keep` blends a
share of the old lines back where wanted.
"""
from __future__ import annotations

import cv2
import numpy as np

_NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _counts(skel: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    return np.rint(cv2.filter2D(skel.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)).astype(np.int32) * skel


def trace(skel: np.ndarray, least: int = 3) -> list[np.ndarray]:
    """Strokes ((n, 2) x, y float arrays) along a one-pixel skeleton; strokes shorter than `least` px that
    hang free at both ends (specks) are dropped."""
    skel = skel.astype(bool)
    h, w = skel.shape
    cnt = _counts(skel)
    node = skel & (cnt != 2)                       # ends (1), junctions (3+), lone pixels (0)
    used = set()                                   # walked edges, as (pixel, pixel) pairs
    strokes = []

    def nbrs(y, x):
        for dy, dx in _NEIGH:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and skel[yy, xx]:
                yield yy, xx

    def walk(start, first):
        path = [start, first]
        used.add((start, first))
        used.add((first, start))
        prev, cur = start, first
        while not node[cur] and cur != start:
            nxt = None
            for q in nbrs(*cur):
                if q != prev and (cur, q) not in used:
                    # prefer the 4-neighbour step so diagonals are not doubled up
                    if nxt is None or (abs(q[0] - cur[0]) + abs(q[1] - cur[1])) < (abs(nxt[0] - cur[0]) + abs(nxt[1] - cur[1])):
                        nxt = q
            if nxt is None:
                break
            used.add((cur, nxt))
            used.add((nxt, cur))
            path.append(nxt)
            prev, cur = cur, nxt
        return path

    ys, xs = np.nonzero(node)
    for y, x in zip(ys.tolist(), xs.tolist()):
        for q in nbrs(y, x):
            if ((y, x), q) not in used:
                strokes.append(walk((y, x), q))
    # loops with no node on them
    left = skel.copy()
    for s in strokes:
        for y, x in s:
            left[y, x] = False
    ys, xs = np.nonzero(left & (cnt == 2))
    for y, x in zip(ys.tolist(), xs.tolist()):
        if not left[y, x]:
            continue
        first = next(nbrs(y, x), None)
        if first is None:
            continue
        node[y, x] = True                          # cut the loop here
        s = walk((y, x), first)
        node[y, x] = False
        for p in s:
            left[p] = False
        strokes.append(s)
    out = []
    for s in strokes:
        a = np.array([(x, y) for y, x in s], np.float64)
        free = cnt[s[0]] <= 1 and cnt[s[-1]] <= 1
        if len(a) < least and free:
            continue
        out.append(a)
    return out


def _smooth(a: np.ndarray, r: int, keep_ends: bool = True) -> np.ndarray:
    if r < 1 or len(a) < 3:
        return a
    pad = np.pad(a, ((r, r),) + ((0, 0),) * (a.ndim - 1), mode="edge")
    k = np.ones(2 * r + 1) / (2 * r + 1)
    if a.ndim == 1:
        out = np.convolve(pad, k, mode="valid")
    else:
        out = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(a.shape[1])], axis=1)
    if keep_ends:
        out[0], out[-1] = a[0], a[-1]
    return out
