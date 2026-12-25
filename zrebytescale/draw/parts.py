# 元：長編制作デスク v2.14 anime/parts.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Parts by rough lines: a person draws a few rough lines over the picture (a layer of its own, never in the
finished picture) where one part ends and the next begins — hair / face, jacket / arm, eye / eyelid — and
every range those lines close, with the picture's own lines and the figure's edge, becomes a part of its own.

Why: the shade and texture find parts by colour and by the drawn lines alone, so
- the same colour on two parts counts as one part (an orange jacket and orange eyes),
- a busy drawing whose lines close few large ranges gets little shade or sheen,
- thin parts (an arm, a ribbon) are dropped as "a drawn line".
A rough line says "split here" where the picture cannot say it.

The layer (`rough.png`, the size of the picture): on a transparent layer what is drawn counts (alpha); on an
opaque one the dark strokes count. Lines may be left open: an end within `gap` (a share of the picture's
size) of another line, the picture's lines or the figure's edge is joined to it. The rough lines are walls
the shade's relief cannot cross and parts the texture works on one by one; the picture itself is not
changed by them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

GAP = 0.012            # share of the picture's long side: open ends this close to a line are joined to it
LINE = 0.45            # line strength from which a pixel of the picture is a line (shade.LINE_WALL)
SNAP = 0.008           # share of the long side: a rough line this close to an edge of the picture goes onto it
COLOUR_EDGE = 60.0     # summed Lab gradient (Sobel) from which a colour change is an edge


def _edges(picture: np.ndarray | None, fig: np.ndarray, line: np.ndarray | None) -> np.ndarray:
    """Where the picture itself has an edge: its lines, a sharp colour change, the figure's outline."""
    e = np.zeros(fig.shape, bool) if line is None else line >= LINE
    if picture is not None:
        from .palette import to_lab
        lab = to_lab(np.ascontiguousarray(picture[..., :3])).astype(np.float32)
        g = sum(np.hypot(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3))
                for c in range(3))
        e |= g > COLOUR_EDGE
    outline = fig & (cv2.dilate((~fig).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    return (e & fig) | outline


def _snapped(path: np.ndarray, near_x, near_y, dist, reach: float) -> np.ndarray:
    """A rough stroke moved onto the edge the picture has next to it: each point toward its nearest edge
    within `reach`, the moves smoothed along the stroke so it follows one edge, not every speck."""
    ix = np.clip(np.round(path).astype(int), 0, [dist.shape[1] - 1, dist.shape[0] - 1])
    d = dist[ix[:, 1], ix[:, 0]]
    hit = d <= reach
    if hit.mean() < 0.5:                                  # mostly no edge near: drawn where the person meant it
        return path
    move = np.stack([near_x[ix[:, 1], ix[:, 0]] - path[:, 0], near_y[ix[:, 1], ix[:, 0]] - path[:, 1]], axis=1)
    move[~hit] = np.nan
    n, k = len(path), max(2, int(round(reach)))
    out = np.zeros_like(move)
    for i in range(n):                                    # the median move nearby: one edge, not a jump to each speck
        seg = move[max(0, i - k):i + k + 1]
        seg = seg[~np.isnan(seg[:, 0])]
        out[i] = np.median(seg, axis=0) if len(seg) else 0.0
    from .reink import _smooth
    return path + _smooth(out, max(1, k // 2), keep_ends=False)


def rough_walls(rough: np.ndarray, fig: np.ndarray, line: np.ndarray | None = None, gap: float = GAP,
                picture: np.ndarray | None = None, snap: float = SNAP) -> np.ndarray:
    """The rough lines as walls (bool, the size of `rough`). With the picture, each rough line is first moved
    onto the edge the picture has beside it (within `snap`, a share of the long side) — a hasty line drawn a
    little off the face's outline goes onto the outline, so no false shadow is made beside it. Then the
    open ends (only the ends) are joined to the nearest line, edge or other rough line within `gap`; the
    walls stay as thin as the strokes."""
    from scipy import ndimage

    from .lines import thin
    from .reink import trace
    h, w = rough.shape
    strokes = rough > 0.3
    if not strokes.any():
        return np.zeros((h, w), bool)
    side = max(h, w)
    skel = thin(strokes)
    paths = trace(skel, least=2)
    edges = _edges(picture, fig, line) if snap > 0 else None
    if edges is not None and edges.any():
        dist, (ny, nx) = ndimage.distance_transform_edt(~edges, return_indices=True)
        paths = [_snapped(p, nx, ny, dist, snap * side) for p in paths]
    drawn = np.zeros((h, w), np.uint8)
    for p in paths:
        cv2.polylines(drawn, [np.round(p).astype(np.int32)], False, 1, 1)
    # open ends joined to the nearest other wall within gap (a short straight bridge)
    others = ~fig if line is None else (~fig | (line >= LINE))
    r = max(1.0, gap * side)
    for i, p in enumerate(paths):
        own = np.zeros((h, w), np.uint8)
        cv2.polylines(own, [np.round(p).astype(np.int32)], False, 1, 3)
        target = others | ((drawn > 0) & (own == 0))
        if not target.any():
            continue
        dt, (ty, tx) = ndimage.distance_transform_edt(~target, return_indices=True)
        for end in (p[0], p[-1]):
            ex, ey = int(np.clip(round(end[0]), 0, w - 1)), int(np.clip(round(end[1]), 0, h - 1))
            if 1.5 < dt[ey, ex] <= r:
                cv2.line(drawn, (ex, ey), (int(tx[ey, ex]), int(ty[ey, ex])), 1, 1)
    walls = cv2.dilate(drawn, np.ones((3, 3), np.uint8)) > 0       # 4-connected ranges stay apart
    return fig & walls


def part_ids(rgba: np.ndarray, rough, inside: np.ndarray | None = None,
             line: np.ndarray | None = None, gap: float = GAP) -> np.ndarray:
    """int32 labels (h×w, the size of rgba): every range the figure's edge, the picture's lines, the rough
    lines and the paint's borders close is a part (1, 2, …); 0 is a line, a wall or outside. rough: a
    rough-line array or Guides (inside a pattern the marks are not lines)."""
    from .lines import strength
    h, w = rgba.shape[:2]
    if inside is None:
        fig = rgba[..., 3] > 127 if rgba.shape[2] == 4 else np.ones((h, w), bool)
    else:
        fig = inside > 0.5
    if line is None:
        line = strength(rgba)
    g = as_guides(rough)
    g = g.fit((h, w)) if g else None
    if g is not None and g.pattern is not None:
        line = line * (1 - np.clip(g.pattern * 2, 0, 1))
    walls = line >= LINE
    if g is not None and g.rough is not None:
        walls = walls | rough_walls(g.rough, fig, line, gap, rgba)
    if g is not None and g.paint is not None:
        walls = walls | paint_walls(g.paint_ids(), fig)
    _, lab = cv2.connectedComponents((fig & ~walls).astype(np.uint8), connectivity=4)
    return lab.astype(np.int32)


def _fit(a: np.ndarray, shape) -> np.ndarray:
    if a.shape[:2] == tuple(shape):
        return a
    return cv2.resize(a.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


PAINT_LEAST = 0.0003   # share of the picture: a paint colour covering less than this is a stray (anti-aliasing)


@dataclass
class Guides:
    rough: np.ndarray | None = None            # 0–1
    paint: np.ndarray | None = None            # uint8 RGBA, the flat part colours (alpha 0: not painted)
    names: dict = field(default_factory=dict)  # "#rrggbb" -> name
    pattern: np.ndarray | None = None          # 0–1
    fix_add: np.ndarray | None = None          # 0–1: shadow wanted
    fix_remove: np.ndarray | None = None       # 0–1: no shadow wanted
    pair: np.ndarray | None = None             # uint8 RGBA: same colour = same line in two keys (linetween)

    def __bool__(self):
        return any(v is not None for v in (self.rough, self.paint, self.pattern, self.fix_add, self.fix_remove,
                                           self.pair))

    def fit(self, shape) -> "Guides":
        """The same guides at another size (paint by nearest pixel, so its colours stay exact)."""
        shape = tuple(shape[:2])
        f = lambda a: None if a is None else _fit(a, shape)
        paint = self.paint
        if paint is not None and paint.shape[:2] != shape:
            paint = cv2.resize(paint, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        pair = self.pair
        if pair is not None and pair.shape[:2] != shape:
            pair = cv2.resize(pair, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return Guides(f(self.rough), paint, self.names, f(self.pattern), f(self.fix_add), f(self.fix_remove), pair)

    def colours(self) -> list:
        """The paint's part colours (strays from soft edges left out)."""
        if self.paint is None:
            return []
        on = self.paint[..., 3] > 127
        if not on.any():
            return []
        rgb = self.paint[..., :3][on].astype(np.int64)
        key = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        vals, counts = np.unique(key, return_counts=True)
        least = max(8, int(PAINT_LEAST * self.paint.shape[0] * self.paint.shape[1]))
        return [(int(v >> 16) & 255, int(v >> 8) & 255, int(v) & 255) for v, c in zip(vals, counts) if c >= least]

    def paint_ids(self, colours=None):
        """int32 labels (h×w): 1 + the index of the nearest part colour where painted, 0 where not."""
        if self.paint is None:
            return None
        colours = colours if colours is not None else self.colours()
        if not colours:
            return np.zeros(self.paint.shape[:2], np.int32)
        c = np.array(colours, np.float32)
        rgb = self.paint[..., :3].astype(np.float32)
        d = ((rgb[..., None, :] - c[None, None]) ** 2).sum(axis=-1)
        ids = np.argmin(d, axis=-1).astype(np.int32) + 1
        return np.where(self.paint[..., 3] > 127, ids, 0)

    def named(self, name: str):
        """The paint colour a name stands for (parts.json), or None."""
        for k, v in self.names.items():
            if v == name:
                k = k.lstrip("#")
                return tuple(int(k[i:i + 2], 16) for i in (0, 2, 4))
        return None


def as_guides(g):
    """Guides from a Guides, a bare rough-line array (older calls) or None."""
    if g is None or isinstance(g, Guides):
        return g if g else None
    return Guides(rough=np.asarray(g, np.float32))


PAINT_REACH = 0.02     # share of the long side: unpainted spots this close to a painted part belong to it
PAINT_SMOOTH = 0.004   # share of the long side: ragged paint borders are evened out over this
PAINT_SNAP = 0.006     # share of the long side: a paint border this near a drawn edge is moved onto it


def tidy_paint(ids: np.ndarray, fig: np.ndarray) -> np.ndarray:
    """The paint as a person means it: spots left unpainted inside the figure (trims, lace, a missed corner)
    go to the nearest painted part within PAINT_REACH, and ragged borders are evened out (each pixel takes
    the part most of its neighbourhood has)."""
    from scipy import ndimage
    if ids is None or not (ids > 0).any():
        return ids
    side = max(ids.shape)
    dist, (iy, ix) = ndimage.distance_transform_edt(ids == 0, return_indices=True)
    out = np.where(fig & (ids == 0) & (dist <= PAINT_REACH * side), ids[iy, ix], ids)
    out = np.where(fig, out, 0)
    r = max(1.0, PAINT_SMOOTH * side)
    labels = [v for v in np.unique(out) if v > 0]
    if len(labels) > 1:
        votes = np.stack([cv2.GaussianBlur((out == v).astype(np.float32), (0, 0), r) for v in labels])
        best = np.array(labels, np.int32)[np.argmax(votes, axis=0)]
        out = np.where(out > 0, best, 0)
    return out.astype(np.int32)


def snap_paint(ids: np.ndarray, fig: np.ndarray, picture=None, line=None, reach: float = PAINT_SNAP) -> np.ndarray:
    """Paint borders moved onto the picture's own edges nearby: a bucket fill or a quick brush stops a little
    short of the drawn line or spills over it, and a border off the line would put a shadow edge where the
    picture has none. Near each border (within `reach` of the long side) the picture's edges cut the strip into
    pieces; each piece takes the part most of it was painted. Where no edge is near, the paint stays."""
    if ids is None or picture is None or not (ids > 0).any():
        return ids
    lab = np.where(fig, ids, -1).astype(np.float32)
    k3 = np.ones((3, 3), np.uint8)
    border = fig & (cv2.dilate(lab, k3) != cv2.erode(lab, k3))
    if not border.any():
        return ids
    rr = max(1, int(round(reach * max(ids.shape))))
    band = cv2.dilate(border.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
    band &= fig
    edges = _edges(picture, fig, line)
    n, pieces = cv2.connectedComponents((band & ~edges).astype(np.uint8), connectivity=4)
    if n < 2:
        return ids
    labels = np.unique(ids[band])
    sel = pieces > 0
    best = np.zeros(n, np.int64)
    top = np.zeros(n, np.int64) - 1
    for v in labels:                                     # the part most of each piece was painted
        c = np.bincount(pieces[sel & (ids == v)], minlength=n)
        win = c > top
        best[win], top[win] = v, c[win]
    out = ids.copy()
    # a piece is moved only where an edge closes it off: it touches an edge and is mostly one part (with no edge
    # near, the strip is one piece split about half and half, and the paint stays)
    size = np.bincount(pieces[sel], minlength=n)
    near = cv2.dilate(edges.astype(np.uint8), k3) > 0
    touches = np.bincount(pieces[sel & near], minlength=n) > 0
    leaky = ~touches | (top < 0.65 * np.maximum(size, 1))
    leaky[0] = True
    # crumbs between close-set lines (strands, lace) are left as painted: moving them only makes specks
    leaky |= size < 2 * rr * rr
    ok = sel & ~leaky[pieces]
    out[ok] = best[pieces[ok]]
    return out.astype(np.int32)


def paint_walls(ids: np.ndarray, fig: np.ndarray, picture=None, line=None) -> np.ndarray:
    """Borders between two painted parts, and between painted and unpainted, inside the figure (the paint
    tidied first: tidy_paint; and with the picture, its borders moved onto the drawn edges: snap_paint)."""
    ids = snap_paint(tidy_paint(ids, fig), fig, picture, line)
    lab = np.where(fig, ids, -1).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    hi, lo = cv2.dilate(lab, k), cv2.erode(lab, k)
    return fig & (hi != lo) & (lo >= 0)
