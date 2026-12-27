# 元：長編制作デスク v2.14 anime/bokeume.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""ぼけ埋め・直しながら拡大（2026-12-13）.

Why (ユーザー 12-13「ボケてるのをグラデーションで埋めたり線を描いたりして埋める仕組み作れそう？」「直しながらアップスケール
って項目に追加って形ですかね　これなら元絵と若干変わりますが綺麗にアップスケール出来る？」): the self-made enlarger (split)
draws a picture again but keeps to the original — it is made small again and its colours put right against the
original — so a blurred original stays blurred, only larger. Here the picture is drawn again from what it is
drawn of, and the blur is not kept:

  lines   the lines found as curves (vecline.take). A blurred line is paler and wider than it was drawn: its ink
          is kept (the darkness across it), so it is drawn as dark as the picture's darkest lines and as much
          thinner (only where it is blurred: a sharp line keeps its colour and width).
  areas   each area closed by lines is measured and filled again:
            一色            its colours vary little: its middle colour
            二色            two colours with a band between them (a cel shadow blurred): the two colours, the
                            border cut sharp in the middle of the band
            グラデーション  a smooth change (brush shadow, sky, a cheek): a smooth gradation fitted to it
                            (the noise and the blotches go)
            そのまま        anything else (a pattern, fine detail): the faithful enlargement (split)
  outline the picture's clear outside as the faithful enlargement cuts it

A line that is not found is left as it was (its area is not filled over it). Inside a lasso only. The result
differs a little from the original: `changed` is the mean difference of the result made small again from the
original (0–255).

    mend(rgba, k=2.0, mask=None, base="split") -> (rgba k times as large, report)
"""
from __future__ import annotations

import cv2
import numpy as np

LINE = 0.35          # ink share counted as a line
LEAST = 8            # alpha counted as drawn
SMALL = 12           # px: an area smaller than this is left as it is
FLAT_RANGE = 14.0    # an area whose colours spread less than this (along their main direction) is one colour
MIDDLE = 0.3         # an area with fewer than this share of its colours in the middle half is two colours
GRAD_FIT = 6.0       # a gradation is used when it fits the area's colours this closely (rms, 0–255)
BLURRED = 1.3        # a line whose edge takes more than this many px to rise is blurred
LEAST_RATIO = 0.4    # a blurred line is drawn at least this share of its measured width
LIGHT = 32.0         # a line must be this much darker than the darkest lines to be drawn darker
INKY = 40.0          # a line is ink (drawn darker when blurred) only when its colour is this grey (max−min of r,g,b);
                     # a coloured line (a hair strand, a skin-coloured profile) keeps its colour (12-13: a trial face's hair
                     # strands came out black)
INK_LUMA = 140.0     # and darker than this
WIDE_INK = 4.0       # and at most this wide (px of the original): a wider dark mark is a filled shape (12-13: a trial face's
INK_TRUE = 55.0      # an ink line's own lightness at the most (when the picture's darkest lines are paler, blurred)
ON_LINES = 0.6       # share of a stroke's middle that must lie on the drawing's lines
LONG = 3.0           # lashes at 6x came out as one thick stroke) — and at least LONG widths long
TWO_FIT = 9.0       # two colours are used when the area's pixels outside the band are this near one of them (rms)
KINDS = ("一色", "二色", "グラデーション", "そのまま")


def _rgba(pic: np.ndarray) -> np.ndarray:
    if pic.ndim == 3 and pic.shape[2] == 4:
        return np.ascontiguousarray(pic)
    rgb = pic if pic.ndim == 3 else np.dstack([pic] * 3)
    return np.dstack([rgb[..., :3], np.full(rgb.shape[:2], 255, np.uint8)])


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _base(rgba: np.ndarray, size, base: str) -> np.ndarray:
    if size == (rgba.shape[1], rgba.shape[0]):
        return rgba.copy()
    if base == "split":
        from .enlarge_set import split_picture
        return split_picture(rgba, size, "cel")
    return np.clip(cv2.resize(rgba, size, interpolation=cv2.INTER_LANCZOS4), 0, 255).astype(np.uint8)


def _stroke_mask(s: dict, shape, grow: float = 0.0) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    pts = np.round(np.asarray(s["points"], np.float32) * 4).astype(np.int32)
    w = max(1, int(round((float(np.median(s["width"])) + 2 * grow) * 4)))
    if len(pts) == 1:
        cv2.circle(m, tuple(int(v) for v in pts[0]), max(1, w // 2), 1, -1, cv2.LINE_8, shift=2)
    else:
        cv2.polylines(m, [pts], bool(s["closed"]), 1, max(1, w // 4), cv2.LINE_8, shift=2)
    return m > 0


def _restore(vec: dict, rgb: np.ndarray, lines: np.ndarray) -> int:
    """Blurred lines drawn as dark as they were drawn and as much thinner (their ink kept). Returns how many."""
    lum = _luma(rgb.astype(np.float32))
    if not lines.any():
        return 0
    ink_l = min(float(np.percentile(lum[lines], 2)), INK_TRUE)   # when every line is blurred, the darkest are too
    gy, gx = np.gradient(cv2.GaussianBlur(lum, (0, 0), 0.6))
    grad = np.hypot(gx, gy)
    done = 0
    for s in vec["strokes"]:
        core = _stroke_mask(s, lum.shape)
        if not core.any():
            continue
        wid = float(np.median(s["width"]))
        ring = _stroke_mask(s, lum.shape, grow=2.5) & ~_stroke_mask(s, lum.shape, grow=1.0) & ~lines
        if ring.sum() < 3:
            continue
        centre_c = np.median(rgb[core].astype(np.float32), 0)
        fill_c = np.median(rgb[ring].astype(np.float32), 0)
        fill_l, centre_l = float(_luma(fill_c)), float(_luma(centre_c))
        rise = fill_l - centre_l
        if rise <= 1.0:
            continue
        near = _stroke_mask(s, lum.shape, grow=1.5)
        steep = float(np.percentile(grad[near], 90)) if near.any() else rise
        if float(centre_c.max() - centre_c.min()) > INKY or centre_l > 0.8 * fill_l:
            continue                              # a coloured line, or a pale one: kept as it is
        if rise / max(steep, 1e-3) < BLURRED or centre_l - ink_l < LIGHT:
            continue                              # a sharp line, or one already as dark as the darkest
        ratio = float(np.clip(rise / max(fill_l - ink_l, 1e-3), LEAST_RATIO, 1.0))
        s["colour"] = [int(v) for v in np.clip(fill_c + (centre_c - fill_c) / ratio, 0, 255)]
        s["width"] = [round(max(0.8, float(v) * ratio), 2) for v in s["width"]]
        done += 1
    return done


def _inky(s: dict, rgb: np.ndarray | None = None, lines: np.ndarray | None = None) -> bool:
    """An ink line (drawn again): grey and dark under it in the original, and lying on the drawing's lines. A
    coloured line (a hair strand, a skin-coloured profile, a highlight) and a dark filled shape (lashes, a pupil)
    are left to the faithful enlargement (12-13: a trial face's strands came out as blobs, her lashes at 6x as one thick
    olive stroke — the line finder's colour was not the colour under the line)."""
    c = np.asarray(s["colour"], np.float32)
    if rgb is not None:
        core = _stroke_mask(s, rgb.shape[:2])
        if not core.any():
            return False
        c = np.median(rgb[core].astype(np.float32), 0)
        if lines is not None and float(lines[core].mean()) < ON_LINES:
            return False                                  # it runs across what is not a line
        s["colour"] = [int(v) for v in c]
    if not (float(c.max() - c.min()) <= INKY and float(_luma(c)) < INK_LUMA):
        return False
    wid = float(np.median(s["width"]))
    pts = np.asarray(s["points"], np.float32)
    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
    return wid <= WIDE_INK and length >= LONG * wid      # a dark filled shape (lashes, a pupil) is not a line


def _kind(cols: np.ndarray, xy: np.ndarray):
    """(kind, how to paint it) of one area's colours (n×3) at their places (n×2, original px)."""
    mean = cols.mean(0)
    d = cols - mean
    if len(cols) < 3:
        return "一色", mean
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    axis = vt[0]
    t = d @ axis
    lo, hi = np.percentile(t, 5), np.percentile(t, 95)
    if hi - lo < FLAT_RANGE:
        return "一色", np.median(cols, 0)
    q = (t - lo) / (hi - lo)
    middle = float(((q > 0.25) & (q < 0.75)).mean())
    if middle < MIDDLE:
        cut = (lo + hi) / 2
        a, b = np.median(cols[t < cut], 0), np.median(cols[t >= cut], 0)
        side = (q <= 0.25) | (q >= 0.75)                  # off the band: each pixel must be near its colour
        pred = np.where((t < cut)[:, None], a, b)
        low, high = side & (t < cut), side & (t >= cut)
        # each colour must hold its own side (12-13: a frame read as one area, mostly paper, hid the figure's
        # skin and jacket under the paper's good fit, and they were painted the trousers' blue)
        if all(not m.any() or float(np.sqrt(((pred[m] - cols[m]) ** 2).mean())) < TWO_FIT for m in (low, high)):
            return "二色", (mean, axis, cut, a, b)
        return "そのまま", None
    x, y = xy[:, 0], xy[:, 1]
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    coef, *_ = np.linalg.lstsq(A, cols, rcond=None)
    rms = float(np.sqrt(((A @ coef - cols) ** 2).mean()))
    if float((A @ coef).std(0).max()) < FLAT_RANGE / 4 and rms < TWO_FIT:
        return "一色", np.median(cols, 0)                      # the gradation hardly changes: noise on one colour
    if rms < GRAD_FIT:
        return "グラデーション", coef
    return "そのまま", None


def mend(rgba: np.ndarray, k: float = 2.0, mask: np.ndarray | None = None, base: str = "split"):
    """The picture drawn again k times as large (k = 1: the same size) with its blur filled (see the module).
    mask: only inside it (the original's size). Returns (rgba, report)."""
    from . import vecline as V
    rgba = _rgba(rgba)
    h, w = rgba.shape[:2]
    W, H = int(round(w * k)), int(round(h * k))
    out = _base(rgba, (W, H), base)
    rgb = rgba[..., :3]
    cover, _ = V.ink_of(rgba)
    lines = cover >= LINE
    drawn = rgba[..., 3] > LEAST
    vec = V.tidy(V.take(rgba), reach=0.0)
    every = len(vec["strokes"])
    vec["strokes"] = [st for st in vec["strokes"] if _inky(st, rgb, lines & drawn)]   # coloured strokes (hair strands) stay as drawn
    restored = _restore(vec, rgb, lines & drawn)
    drawn_lines = V.draw(vec, size=(w, h))[..., 3]
    lines = lines | (drawn_lines > 100)          # a blurred line too faint for the ink share still parts the areas
    found = cv2.dilate((drawn_lines > 40).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # the areas closed by lines; each reaches under the lines that were found (its colour goes under the new line)
    open_ = drawn & ~lines
    n, lab = cv2.connectedComponents(open_.astype(np.uint8), connectivity=4)
    if n > 1:
        _, (iy, ix) = __import__("scipy.ndimage", fromlist=["x"]).distance_transform_edt(lab == 0, return_indices=True)
        reach = lab[iy, ix]
        lab = np.where(open_, lab, np.where(lines & found & drawn, reach, 0))
    near_line = cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lab_hi = cv2.resize(lab.astype(np.int32).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    ox, oy = (xs + 0.5) / k - 0.5, (ys + 0.5) / k - 0.5          # each new pixel's place in the original
    smooth = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    count = {kd: 0 for kd in KINDS}
    for i in range(1, n):
        sel = lab == i
        fit = sel & open_ & ~near_line
        if fit.sum() < SMALL:
            fit = sel & open_
        if fit.sum() < SMALL:
            continue
        py, px = np.nonzero(fit)
        kind, how = _kind(rgb[fit].astype(np.float32), np.stack([px, py], 1).astype(np.float32))
        count[kind] += 1
        if kind == "そのまま":
            continue
        bx = np.nonzero(sel.any(0))[0]
        by = np.nonzero(sel.any(1))[0]
        x0, x1 = int(np.floor(bx[0] * k)), int(np.ceil((bx[-1] + 1) * k))
        y0, y1 = int(np.floor(by[0] * k)), int(np.ceil((by[-1] + 1) * k))
        box = (slice(y0, y1), slice(x0, x1))
        here = lab_hi[box] == i
        if kind == "一色":
            paint = np.broadcast_to(how.astype(np.float32), here.shape + (3,))
        elif kind == "二色":
            mean, axis, cut, a, b = how
            t = cv2.GaussianBlur((smooth[box] - mean) @ axis.astype(np.float32), (0, 0), max(0.5, 0.35 * k))
            share = np.clip((t - cut) / 2.0 + 0.5, 0, 1)[..., None]   # about one new pixel of edge
            paint = a * (1 - share) + b * share
        else:
            x, y = ox[box], oy[box]
            A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
            paint = A @ how.astype(np.float32)
        tile = out[box][..., :3].astype(np.float32)
        tile[here] = paint[here]
        out[box][..., :3] = np.clip(np.rint(tile), 0, 255).astype(np.uint8)
    strokes = V.draw(vec, scale=k, size=(W, H)).astype(np.float32)
    a = strokes[..., 3:4] / 255
    out[..., :3] = np.clip(np.rint(strokes[..., :3] * a + out[..., :3] * (1 - a)), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.rint(strokes[..., 3] + out[..., 3] * (1 - a[..., 0])), 0, 255).astype(np.uint8)
    if mask is not None:
        keep = _base(rgba, (W, H), base)
        inside = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        out = np.where(inside[..., None], out, keep)
    small = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA) if (W, H) != (w, h) else out
    diff = np.abs(small[..., :3].astype(np.float32) - rgb.astype(np.float32)).mean(-1)
    changed = float(diff[drawn].mean()) if drawn.any() else 0.0
    return out, {"lines": len(vec["strokes"]), "coloured_left": every - len(vec["strokes"]), "restored": restored, "areas": count,
                 "changed": round(changed, 2), "size": [W, H]}
