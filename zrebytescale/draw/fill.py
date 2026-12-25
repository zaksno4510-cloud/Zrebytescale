# 元：長編制作デスク v2.14 anime/fill.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Fills: unpainted slivers and fill that spilled over a line put right, a closed area painted another
colour, and stair-stepped edges smoothed — on top of the palette (palette.py) and the line art (lines.py).

Areas are what the line art closes off: the line strength with its small breaks joined (lines.close_gaps,
joins only in the mask) is the wall, everything else falls apart into areas (4-connected, so a diagonal
step of the line still holds). Each area has a fill: its most common palette colour.

What is put right, inside each area, are "slivers": patches that are not the area's fill (nor a shade of
it, nor what it is the shade of), at most `speck` pixels, at most `thin` px thick (an iris highlight or a
button is round and thicker; what a brush missed or pushed over a line is a thin strip along it), and lying
against the wall. Such a patch is
  - a hole when it is transparent, "between" (no palette colour), or the paper colour (`paper`, for
    pictures on white) — the paint did not reach the line;
  - a spill when its colour is the fill of an area just across the wall — paint went over the line.
Both are painted with the area's own fill colour (the mean of that area's fill pixels, so a slightly
textured fill keeps its own tone). Nothing else is touched.

Painting an area another colour moves its fill colour, and its shades with it, by the same Lab step; the
soft edge against the line moves by how little line is in it, so the anti-aliasing stays.

Anti-aliasing: pixels on a hard step (a colour jump with nothing between, as in nearest-neighbour or
thresholded pictures) are blended toward a small blur of the picture."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from . import lines as L
from .palette import BETWEEN, NONE, Palette, extract, label, to_lab

WALL = 0.35       # line strength from which a pixel is wall between areas
SPECK = 60        # px: the largest patch that is put right
THIN = 2.0        # px: the thickest (half the width: the largest distance to its own edge) a sliver may be
PAPER_DE = 6.0    # ΔE from the paper colour that counts as paper
SOFT_EDGE = 0.02  # a "between" pixel with this much line strength is the line's anti-aliased edge
SPILL_DE = 10.0   # ΔE: a spill is (nearly) the very colour of the fill across the line
OWN_USE = 3.0    # a colour found in its own area more than this × the patch is that area's own colour


class FillError(ValueError):
    pass


@dataclass
class Areas:
    labels: np.ndarray            # int32, 0 = wall, 1.. = areas
    wall: np.ndarray              # bool
    line: np.ndarray              # line strength with joins (0–1)
    index: np.ndarray             # palette colour of every pixel (palette.label)
    fill: np.ndarray              # per area: its fill colour index (NONE: an empty / transparent area)
    tone: np.ndarray              # per area: mean RGB of its fill pixels (float32, (n, 3))
    palette: Palette
    joins: list = field(default_factory=list)

    def at(self, x: int, y: int) -> int:
        return int(self.labels[y, x])


def _related(palette: Palette) -> np.ndarray:
    """related[a, b]: a and b are the same colour, or one is a shade (or the shade of a shade) of the other."""
    n = len(palette.swatches)
    up = list(range(n))
    rel = np.eye(n, dtype=bool)
    for i, s in enumerate(palette.swatches):
        j, seen = s.shade_of, {i}
        while j is not None and j not in seen:
            rel[i, j] = rel[j, i] = True
            seen.add(j)
            j = palette.swatches[j].shade_of
    # shades of one fill are related to each other too
    for i in range(n):
        rel[i] |= rel[rel[i]].any(axis=0)
    return rel


def find_areas(picture: np.ndarray, palette: Palette | None = None, close: float = L.GAP,
               widest: int = L.WIDEST) -> Areas:
    if picture.ndim != 3 or picture.shape[2] not in (3, 4):
        raise FillError("絵は RGB か RGBA にしてください")
    palette = palette or extract([picture], source="")
    line = L.strength(picture, widest)
    joins = []
    if close:
        _, joins, line = L.close_gaps(picture, close, widest, line, paint=False)
    wall = line >= WALL
    n, labels = cv2.connectedComponents((~wall).astype(np.uint8), connectivity=4)
    index, _ = label(picture, palette)
    k = len(palette.swatches)
    bucket = np.where(index >= 0, index, np.where(index == NONE, k, k + 1)).astype(np.int64)
    counts = np.bincount((labels.astype(np.int64) * (k + 2) + bucket).ravel(), minlength=n * (k + 2)).reshape(n, k + 2)
    counts[:, k + 1] = 0                                     # "between" is never an area's fill
    best = counts.argmax(axis=1)
    fill = np.where(best == k, NONE, best).astype(np.int32)
    fill[counts.sum(axis=1) == 0] = NONE
    rgb = picture[..., :3].astype(np.float64)
    tone = np.zeros((n, 3), np.float32)
    is_fill = index == fill[labels]
    sel = labels[is_fill].astype(np.int64)
    cnt = np.bincount(sel, minlength=n).astype(np.float64)
    for c in range(3):
        tone[:, c] = np.bincount(sel, weights=rgb[..., c][is_fill], minlength=n) / np.maximum(cnt, 1)
    fill[0] = NONE                                           # the wall itself
    return Areas(labels.astype(np.int32), wall, line, index, fill, tone, palette, joins)


@dataclass
class Report:
    holes: int = 0       # patches
    spills: int = 0
    pixels: int = 0
    changed: np.ndarray | None = None
    boxes: list = field(default_factory=list)   # (x0, y0, x1, y1, kind)


def fix(picture: np.ndarray, areas: Areas | None = None, holes: bool = True, spills: bool = True,
        speck: int = SPECK, thin: float = THIN, paper=None, widest: int = L.WIDEST) -> tuple[np.ndarray, Report]:
    """The picture with holes and spills along its lines painted with their area's fill."""
    a = areas or find_areas(picture)
    pal = a.palette
    k = len(pal.swatches)
    rel = _related(pal)
    lab_cols = pal.lab
    paper_cols = set()
    if paper is not None:
        p_lab = to_lab(np.uint8([[paper]]))[0, 0]
        paper_cols = {i for i in range(k) if np.linalg.norm(lab_cols[i] - p_lab) <= PAPER_DE}
    idx = a.index
    fill_here = a.fill[a.labels]
    open_ = (a.labels > 0) & (fill_here >= 0)
    same = np.zeros(idx.shape, bool)
    ok = (idx >= 0) & open_
    same[ok] = rel[idx[ok], fill_here[ok]]
    # the soft edge of a line (fill mixed with ink, a little line strength) is anti-aliasing, not a hole;
    # paint that did not reach the line is lighter than the fill around it and has no line strength
    soft_edge = (idx == BETWEEN) & (a.line > SOFT_EDGE)
    off = open_ & ~same & ~soft_edge
    n, comp, stats, _ = cv2.connectedComponentsWithStats(off.astype(np.uint8), connectivity=4)
    n_areas = int(a.labels.max()) + 1
    colour_of = np.where(idx >= 0, idx, k).astype(np.int64)
    used = np.bincount((a.labels.astype(np.int64) * (k + 1) + colour_of).ravel(),
                       minlength=n_areas * (k + 1)).reshape(n_areas, k + 1)
    out = picture.copy()
    rep = Report(changed=np.zeros(idx.shape, bool))
    wall_u8 = a.wall.astype(np.uint8)
    reach = max(2, widest // 2 + 3)
    h, w = idx.shape
    for c in range(1, n):
        x, y, cw, ch, area = (int(v) for v in stats[c])
        if area > speck:
            continue
        x0, y0, x1, y1 = max(0, x - reach), max(0, y - reach), min(w, x + cw + reach), min(h, y + ch + reach)
        mine = comp[y0:y1, x0:x1] == c
        grown1 = cv2.dilate(mine.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if not (grown1 & a.wall[y0:y1, x0:x1]).any():
            continue                                         # not against a line
        if ndimage.distance_transform_edt(np.pad(mine, 1))[1:-1, 1:-1].max() > thin:
            continue                                         # round and thick: drawn on purpose
        own = int(a.labels[y0:y1, x0:x1][mine][0])
        colours = idx[y0:y1, x0:x1][mine]
        kind = None
        if holes and ((colours == NONE).mean() > 0.5
                      or (paper_cols and np.isin(colours, list(paper_cols)).mean() > 0.5)):
            kind = "hole"
        elif spills and (colours >= 0).mean() > 0.5:
            main = int(np.bincount(colours[colours >= 0], minlength=k).argmax())
            # a colour this area uses elsewhere too (trim, highlights, fold lines) is part of its design
            if used[own, main] <= OWN_USE * area:
                disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
                near = cv2.dilate(mine.astype(np.uint8), disc).astype(bool)
                others = np.unique(a.labels[y0:y1, x0:x1][near])
                mean = picture[y0:y1, x0:x1, :3][mine].mean(axis=0)
                for o in others:
                    if o in (0, own) or a.fill[o] < 0 or not rel[main, a.fill[o]]:
                        continue
                    if np.linalg.norm(to_lab(np.uint8([[mean]]))[0, 0] - to_lab(np.uint8([[a.tone[o]]]))[0, 0]) <= SPILL_DE:
                        kind = "spill"
                        break
        if kind is None:
            continue
        region = out[y0:y1, x0:x1]
        region[..., :3][mine] = np.clip(a.tone[own] + 0.5, 0, 255).astype(np.uint8)
        if region.shape[2] == 4:
            region[..., 3][mine] = 255
        rep.changed[y0:y1, x0:x1] |= mine
        rep.pixels += area
        rep.boxes.append((x, y, x + cw, y + ch, kind))
        if kind == "hole":
            rep.holes += 1
        else:
            rep.spills += 1
    return out, rep
