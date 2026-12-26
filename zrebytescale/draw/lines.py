# 元：長編制作デスク v2.14 anime/lines.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Line art: the drawn lines of an anime picture taken apart from its fills, small breaks in them closed,
and their width changed — the base for fixing fills that leak through a broken line, for steadying lines
that flicker between generated frames, and for matching line weight between cuts.

A line is what is darker than what lies on both sides of it and narrower than `widest` px: the picture's
lightness is "closed" (a grey closing with a disc wider than any line), which paints every thin dark mark
over with its surroundings; how much darker the picture is than that is the line's strength (0–1, soft at
the anti-aliased edges). Wide dark areas (black hair, a dark coat, cel shade) are not lines. A transparent
picture counts as standing on white, so its outline is a line too.

Breaks: the strong line is thinned to a one-pixel skeleton; where a skeleton stroke ends, its direction is
read back along the stroke, and the end is joined to the nearest line pixel (another end preferred) lying
ahead of it within `gap` px, with a stroke as wide and as dark as the line at that end. Line pixels that
the end can already reach along its own stroke are not candidates, so a stroke does not join itself.

Width: the line strength is grown or shrunk by `px` (signed, fractions allowed) with distance transforms;
the colour of a grown line is the nearest line pixel's, where a line shrinks the nearest fill comes back.
A line is never thinned away: its skeleton stays."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy import ndimage

WIDEST = 8          # px: marks wider than this are fills, not lines
DARK = (6.0, 26.0)  # L (0–100) darker than the surroundings where strength starts / is full
SURE = 0.5          # strength from which a pixel counts as line for skeleton, gaps and width
GAP = 12            # px: breaks up to this long are closed
AHEAD = 50.0        # degrees: how far off the stroke's own direction a join may go
BACK = 7            # px read back along a stroke for its direction
STROKE = 12         # px: a stroke shorter than this has no end worth joining
TAPER = 0.7         # an end narrower than this share of its stroke tapers off: an intended end, not a break


class LineError(ValueError):
    pass


@dataclass
class Join:
    start: tuple[int, int]   # (x, y): the stroke end
    end: tuple[int, int]     # (x, y): where it was joined to
    width: float


def _split(picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RGB (uint8, on white where transparent) and alpha (0–1)."""
    if picture.ndim == 2:
        picture = np.repeat(picture[..., None], 3, axis=2)
    rgb = picture[..., :3].astype(np.float32)
    alpha = picture[..., 3].astype(np.float32) / 255 if picture.shape[2] == 4 else np.ones(picture.shape[:2], np.float32)
    on_white = rgb * alpha[..., None] + 255 * (1 - alpha[..., None])
    return np.clip(on_white + 0.5, 0, 255).astype(np.uint8), alpha


def _light(picture: np.ndarray) -> np.ndarray:
    """Lab lightness 0–100 (float32), on white where transparent."""
    rgb, _ = _split(picture)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) * (100 / 255)


def strength(picture: np.ndarray, widest: int = WIDEST, dark=DARK) -> np.ndarray:
    """How much each pixel is line, 0–1 (float32)."""
    if widest < 1:
        raise LineError("widest は 1 以上にしてください")
    light = _light(picture)
    size = 2 * int(widest) + 3
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    around = cv2.morphologyEx(light, cv2.MORPH_CLOSE, disc, borderType=cv2.BORDER_REPLICATE)
    # the line's own darkness: the darkest pixel within a line's width; how far a pixel goes from its
    # surroundings toward that is how much of it the line covers (so anti-aliased edges are partial)
    core_disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(widest) + 1 | 1,) * 2)
    core = cv2.erode(light, core_disc, borderType=cv2.BORDER_REPLICATE)
    depth = around - core
    lo, hi = dark
    sure_line = np.clip((depth - lo) / max(hi - lo, 1e-3), 0, 1)
    cover = np.clip((around - light) / np.maximum(depth, 1e-3), 0, 1)
    return (cover * sure_line).astype(np.float32)


@lru_cache(1)
def _peel() -> tuple[np.ndarray, np.ndarray]:
    """Zhang–Suen's two passes as tables: the eight neighbours as bits (N, NE, E, SE, S, SW, W, NW) → may the pixel go."""
    b = np.arange(256)[:, None] >> np.arange(8) & 1
    many = b.sum(1)
    ok = (many >= 2) & (many <= 6) & (((b == 0) & (np.roll(b, -1, 1) == 1)).sum(1) == 1)
    n, e, s, w = (b[:, i] for i in (0, 2, 4, 6))
    return ok & (n * e * s == 0) & (e * s * w == 0), ok & (n * e * w == 0) & (n * s * w == 0)


def thin(mask: np.ndarray) -> np.ndarray:
    """One-pixel skeleton of a boolean mask (Zhang–Suen). Only the pixels still set are looked at."""
    img = np.pad(mask.astype(np.uint8), 1)
    w, flat = img.shape[1], img.reshape(-1)
    at, near = np.flatnonzero(flat), (-w, 1 - w, 1, w + 1, w, w - 1, -1, -w - 1)
    while True:
        had = len(at)
        for table in _peel():
            code = np.zeros(len(at), np.uint8)
            for i, o in enumerate(near):
                code |= flat[at + o] << i
            gone = table[code]
            flat[at[gone]] = 0
            at = at[~gone]
        if len(at) == had:
            return img[1:-1, 1:-1].astype(bool)


_NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _ends(skel: np.ndarray) -> list[tuple[int, int]]:
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    count = cv2.filter2D(skel.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
    ys, xs = np.nonzero(skel & (np.abs(count - 1) < 0.5))
    return list(zip(ys.tolist(), xs.tolist()))


def _walk(skel: np.ndarray, start: tuple[int, int], steps: int) -> dict[tuple[int, int], int]:
    """Skeleton pixels reachable from start within `steps` (pixel → steps taken)."""
    h, w = skel.shape
    seen = {start: 0}
    front = [start]
    for d in range(1, steps + 1):
        nxt = []
        for y, x in front:
            for dy, dx in _NEIGH:
                q = (y + dy, x + dx)
                if 0 <= q[0] < h and 0 <= q[1] < w and skel[q] and q not in seen:
                    seen[q] = d
                    nxt.append(q)
        front = nxt
        if not front:
            break
    return seen


def find_gaps(line: np.ndarray, gap: float = GAP, ahead: float = AHEAD, light: np.ndarray | None = None,
              stroke: int = STROKE) -> list[Join]:
    """Where to join stroke ends across breaks, for a line strength map. Only the ends of strokes at least
    `stroke` px long (shorter bits are texture and noise); with the picture's lightness `light`, a break
    that is already nearly as dark as the line (a line running into a dark fill) is not a break."""
    sure = line >= SURE
    skel = thin(sure)
    width = 2 * ndimage.distance_transform_edt(sure)
    ends = _ends(skel)
    end_set = set(ends)
    ys, xs = np.nonzero(skel)
    pts = np.stack([ys, xs], axis=1)
    cos_ahead = math.cos(math.radians(ahead))
    joins: list[Join] = []
    done = set()
    reach = int(math.ceil(gap)) * 3 + BACK
    for e in ends:
        own = _walk(skel, e, reach)
        far = max(own.values())
        if far < max(2, stroke):
            continue                                   # a dot or a short bit: texture, not a stroke
        body = max((width[q] for q, d in own.items() if 3 <= d <= 3 * BACK), default=width[e])
        if width[e] < TAPER * body:
            continue                                   # the line thins out to its end: drawn that way on purpose
        back = [q for q, d in own.items() if d == min(BACK, far)]
        by, bx = np.mean(back, axis=0)
        dy, dx = e[0] - by, e[1] - bx
        n = math.hypot(dy, dx)
        if n < 1e-6:
            continue
        dy, dx = dy / n, dx / n
        near = pts[(np.abs(pts[:, 0] - e[0]) <= gap) & (np.abs(pts[:, 1] - e[1]) <= gap)]
        best = None
        for q in map(tuple, near):
            if q in own:
                continue
            vy, vx = q[0] - e[0], q[1] - e[1]
            dist = math.hypot(vy, vx)
            if dist > gap or dist < 1:
                continue
            cos = (vy * dy + vx * dx) / dist
            if cos < cos_ahead:
                continue
            score = dist * (2 - cos) * (0.8 if q in end_set else 1.0)
            if best is None or score < best[0]:
                best = (score, q)
        if best is None:
            continue
        q = best[1]
        if light is not None:
            n_s = max(3, int(math.hypot(q[0] - e[0], q[1] - e[1])))
            ts = np.linspace(0, 1, n_s + 2)[1:-1]
            along = light[np.round(e[0] + (q[0] - e[0]) * ts).astype(int), np.round(e[1] + (q[1] - e[1]) * ts).astype(int)]
            ink = (light[e] + light[q]) / 2
            if along.max() - ink < DARK[1]:
                continue                               # no light gap between them: nothing shows through
        key = frozenset((e, q))
        if key in done:
            continue
        done.add(key)
        wd = float(max(width[e], width[q], 1.0))
        joins.append(Join((e[1], e[0]), (q[1], q[0]), wd))
    return joins


def _nearest(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest True pixel and its (y, x) index, for every pixel."""
    if not mask.any():
        h, w = mask.shape
        return np.full((h, w), np.inf, np.float32), np.indices((h, w))
    dist, idx = ndimage.distance_transform_edt(~mask, return_indices=True)
    return dist.astype(np.float32), idx


def _paint(picture: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The picture with its line strength changed from `before` to `after`: line colour from the nearest
    strong line pixel, fill from the nearest pixel with no line."""
    has_alpha = picture.ndim == 3 and picture.shape[2] == 4
    src = picture.astype(np.float32)
    _, li = _nearest(before >= 0.8 if (before >= 0.8).any() else before >= SURE)
    fill = before < 0.1
    if has_alpha and (fill & (picture[..., 3] > 127)).any():
        fill &= picture[..., 3] > 127                       # a fill comes back from inside, not the empty outside
    _, fi = _nearest(fill)
    line_col = src[li[0], li[1]]
    fill_col = src[fi[0], fi[1]]
    s0, s1 = before[..., None], after[..., None]
    # where the line did not change keep the picture exactly; elsewhere repaint from fill and line colours
    base = np.where(s0 < 0.1, src, fill_col)
    out = base * (1 - s1) + line_col * s1
    if has_alpha:
        a = src[..., 3:4]
        grown = np.maximum(a, line_col[..., 3:4] * s1)          # a grown outline also covers the outside
        out[..., 3:4] = np.where(after[..., None] > before[..., None], grown, a)
        out[..., :3] = np.where(a > 0, out[..., :3], line_col[..., :3])
    same = np.abs(after - before) < 1e-4
    out[same] = src[same]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def close_gaps(picture: np.ndarray, gap: float = GAP, widest: int = WIDEST, line: np.ndarray | None = None,
               enclosing: bool = True, paint: bool = True) -> tuple[np.ndarray, list[Join], np.ndarray]:
    """The picture with its line breaks closed; the joins made; the new line strength (the line with the
    joins, which is what fills should stop at). enclosing: only joins that shut an area off (the free
    pixels on its two sides end up in different areas). paint=False: the joins go only into the returned
    line strength and the picture comes back as it was — on clean drawn art, where open ends are meant,
    closing is for keeping fills in, not for changing the drawing."""
    line = strength(picture, widest) if line is None else line
    joins = find_gaps(line, gap, light=_light(picture))

    def draw(js):
        drawn = np.zeros(line.shape, np.uint8)
        for j in js:                                     # shift 4: sub-pixel, anti-aliased strokes
            cv2.line(drawn, (j.start[0] * 16, j.start[1] * 16), (j.end[0] * 16, j.end[1] * 16), 255,
                     max(1, int(round(j.width))), cv2.LINE_AA, 4)
        return np.maximum(line, drawn.astype(np.float32) / 255)

    if enclosing:
        after = draw(joins)
        areas, _ = ndimage.label(after < SURE)
        h, w = line.shape
        kept = []
        for j in joins:
            (x0, y0), (x1, y1) = j.start, j.end
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            n = math.hypot(x1 - x0, y1 - y0) or 1.0
            nx, ny = -(y1 - y0) / n, (x1 - x0) / n
            sides = []
            for sgn in (1, -1):
                for off in np.arange(j.width / 2 + 1.5, j.width / 2 + 6):   # first free pixel on each side
                    x, y = int(round(mx + sgn * nx * off)), int(round(my + sgn * ny * off))
                    if 0 <= x < w and 0 <= y < h and areas[y, x]:
                        sides.append(areas[y, x])
                        break
            if len(sides) == 2 and sides[0] != sides[1]:
                kept.append(j)
        joins = kept
    after = draw(joins)
    return (_paint(picture, line, after) if paint else picture), joins, after
