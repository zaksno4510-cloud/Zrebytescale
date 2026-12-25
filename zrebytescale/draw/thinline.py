# 元：長編制作デスク v2.14 anime/thinline.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Thin lines kept as lines when a picture is enlarged (細い線の保護, 2026-12-07, ユーザー提案「細線保護」:
細い線を「中心の座標・幅・濃さ・つながり」で表して、拡大後に描き直す).

Why: the layers' lines (layered.render_layers) are the ink enlarged and cut at half its own peak. A line of
1 px or less has a low, wobbly peak (its ink is spread over two pixels by the anti-aliasing), so the cut
makes it thinner, fainter, and broken into dashes. Here a thin line is read as a line, not as pixels:

  1. read     the ink share (layered.take_apart's cover) is thinned to a one-pixel skeleton (linetween.thin8);
              at each skeleton point the ink is read across the line (its normal from the structure tensor),
              only as far as the ink goes on without a break (lines side by side are kept apart: a pixel
              under APART of the darkest ink nearby is between them, and two peaks across are not one thin
              line): its sum is the line's width (px of the
              original: a 1 px line spread over two pixels at ½ is still 1), its centroid the centre to a
              fraction of a pixel. Points narrower than THIN_WIDE are thin (not a fleck shorter than SHORTEST,
              not within reach of the sheet's edge, not beside a thick line); the centres are evened along
              the line; neighbours are joined into segments, and a line's end is joined to another line
              ahead of it within GAP (a break the original's anti-aliasing made)
  2. draw     at the new size each segment is drawn with its own width × the enlargement (never narrower than
              LEAST_NEW px: a thinner line is drawn that wide and lighter, so its ink is kept), its edge
              EDGE_NEW px soft, in the ink colour of the original
  3. joined   only where the layers' line came out weak (broken, faded or narrow: under WEAK of what the
              original's line gives) is the line drawn, and there the darker of the drawn line and the
              layers' line is taken at each pixel: only ink is added, so a
              thin line's breaks and faded stretches are filled and nothing the layers drew is taken away
              (replacing the layers' line in the thin lines' places cut notches where a line's width wavers
              about THIN_WIDE, 12-07 trial)
  4. checked  the enlargement read again: the width across each thin line against the original × the
              enlargement (width ratio), the share of the thin lines' length where the line is broken
              (continuity), and where the rays of the 9-anchor net (raynet) cross the thin lines, against
              where they cross them in the original (in 1/1000 of each ray: ray crossing)
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

THIN_WIDE = 2.0     # px of the original: a line whose ink across it is less than this is thin
LEAST = 0.08        # ink share from which a pixel belongs to a line
SURE = 0.25         # ... a line must reach this somewhere (a faint smudge is not a line)
APART = 0.4         # share of the darkest ink nearby under which two lines side by side are apart
DOUBLE = 0.35       # a dip across a line this deep (share of its peak) between two peaks: two lines, not one
SIDE = 1.5          # px of the original past a line's edge where the fill on each side is read
BORDER_STEP = 25.0  # 0–255 lightness: ink this close to the fill on one side is that side's edge, not a line
ACROSS = 2.5        # px of the original read on either side of a centre
STEP_ACROSS = 0.25  # px between the readings across
EVEN = 2            # times the centres are evened with their neighbours along the line (each time a step in and
                    # a step back out, Taubin's way: a small circle keeps its size)
EVEN_IN, EVEN_OUT = 0.5, -0.53
GAP = 3.0           # px of the original: a line's end joined to another line this close ahead of it
AHEAD = 0.7         # cos of the angle within which the other line lies ahead of the end
LEAST_NEW = 1.0     # px of the new size: the narrowest a thin line is drawn
EDGE_NEW = 1.0      # px of the new size over which a drawn line's edge goes from off to on
NEAR_THICK = 2      # px of the original: thin points this close to a thick line's centre are left to it
SHORTEST = 4        # skeleton points: a thin piece shorter than this is a fleck of texture, left to the layers
WEAK = 0.7          # a thin line is drawn again only where the layers' line is under this share of what it
                    # should be (its darkest point across, or its width): the rest is left as the layers drew it


def _luma(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _normals(cover: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normal (across the line) at each pixel: the main direction of the ink's change, evened."""
    soft = cv2.GaussianBlur(cover.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jxy, jyy = (cv2.GaussianBlur(j, (0, 0), 1.5) for j in (gx * gx, gx * gy, gy * gy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    return np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)


def across(cover: np.ndarray, x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray,
           reach: float = ACROSS, step: float = STEP_ACROSS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the ink across a line at points (x, y) along their normals, only as far as it goes on without a
    break: (width = the ink's sum, shift of its centroid along the normal, its peak)."""
    offs = np.arange(-reach, reach + 1e-6, step, dtype=np.float32)
    X = x[:, None] + nx[:, None] * offs
    Y = y[:, None] + ny[:, None] * offs
    c = ndimage.map_coordinates(cover.astype(np.float32), [Y.ravel(), X.ravel()], order=1,
                                mode="constant").reshape(X.shape)
    mid = len(offs) // 2
    on = c >= LEAST * 0.5
    right = np.cumprod(on[:, mid:], axis=1).astype(bool)
    left = np.cumprod(on[:, :mid + 1][:, ::-1], axis=1)[:, ::-1].astype(bool)
    run = np.concatenate([left[:, :-1], right], axis=1) | (np.arange(len(offs)) == mid)[None, :]
    cc = c * run
    total = cc.sum(1)
    width = total * step
    shift = (cc * offs[None, :]).sum(1) / np.maximum(total, 1e-6)
    return width.astype(np.float32), shift.astype(np.float32), cc.max(1).astype(np.float32)


def doubled(cover: np.ndarray, x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray,
            reach: float = ACROSS, step: float = STEP_ACROSS) -> np.ndarray:
    """Whether the ink across a point has two peaks with a dip between them (two lines side by side)."""
    offs = np.arange(-reach, reach + 1e-6, step, dtype=np.float32)
    X = x[:, None] + nx[:, None] * offs
    Y = y[:, None] + ny[:, None] * offs
    c = ndimage.map_coordinates(cover.astype(np.float32), [Y.ravel(), X.ravel()], order=1,
                                mode="constant").reshape(X.shape)
    left = np.maximum.accumulate(c, axis=1)
    right = np.maximum.accumulate(c[:, ::-1], axis=1)[:, ::-1]
    walls = np.minimum(left, right)
    dip = (walls - c).max(1)
    return (dip > DOUBLE * c.max(1)) & (walls.max(1) >= SURE)


def bordered(fill: np.ndarray, ink: np.ndarray, x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray,
             width: np.ndarray) -> np.ndarray:
    """Whether a 'line' is the edge of a dark area: its ink is as light as the fill on one side of it."""
    li = _luma(ink)
    reach = width / 2 + SIDE
    lf = _luma(np.asarray(fill, np.float32))
    a = ndimage.map_coordinates(lf, [y + ny * reach, x + nx * reach], order=1, mode="nearest")
    b = ndimage.map_coordinates(lf, [y - ny * reach, x - nx * reach], order=1, mode="nearest")
    return (np.abs(a - li) < BORDER_STEP) | (np.abs(b - li) < BORDER_STEP)


def read(cover: np.ndarray, ink: np.ndarray | None = None, wide: float = THIN_WIDE,
         fill: np.ndarray | None = None) -> dict:
    """The thin lines of a picture from its ink share (h, w, 0–1) and ink colour (h, w, 3) (fill: the colour
    with the lines taken out; given, the edge of a dark area is left to the borders): per point the
    centre x, y (px of the original, float), normal, width, peak, colour, thin or not; the segments joining
    them (pairs of point numbers); the points' pixels."""
    from .linetween import thin8
    cover = np.asarray(cover, np.float32)
    h, w = cover.shape
    lo = (cover >= LEAST) & (cover >= APART * ndimage.maximum_filter(cover, 5))   # lines side by side kept apart
    lab, n = ndimage.label(lo, structure=np.ones((3, 3)))
    empty = {"shape": (h, w), "x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32),
             "nx": np.zeros(0, np.float32), "ny": np.zeros(0, np.float32), "width": np.zeros(0, np.float32),
             "peak": np.zeros(0, np.float32), "colour": np.zeros((0, 3), np.float32),
             "thin": np.zeros(0, bool), "px": np.zeros((0, 2), np.int32), "segments": np.zeros((0, 2), np.int32),
             "joined": 0}
    if n == 0:
        return empty
    peak = ndimage.maximum(cover, lab, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], np.asarray(peak) >= SURE])[lab]
    if not keep.any():
        return empty
    skel = thin8(keep)
    ys, xs = np.nonzero(skel)
    if not len(ys):
        return empty
    NX, NY = _normals(cover)
    nx, ny = NX[ys, xs], NY[ys, xs]
    width, shift, pk = across(cover, xs.astype(np.float32), ys.astype(np.float32), nx, ny)
    shift = np.clip(shift, -0.75, 0.75)
    cx, cy = xs + nx * shift, ys + ny * shift
    thin = (width > 0) & (width < wide)
    if thin.any():
        sel = np.nonzero(thin)[0]
        thin[sel] &= ~doubled(cover, xs[sel].astype(np.float32), ys[sel].astype(np.float32), nx[sel], ny[sel])
    if fill is not None and ink is not None and thin.any():      # the edge of a dark area is a border
        sel = np.nonzero(thin)[0]
        thin[sel] &= ~bordered(fill, np.asarray(ink, np.float32)[ys[sel], xs[sel]], cx[sel], cy[sel],
                               nx[sel], ny[sel], width[sel])
    edge = int(math.ceil(ACROSS + wide)) + 1             # read across past the sheet's edge: not known
    thin &= (xs >= edge) & (xs < w - edge) & (ys >= edge) & (ys < h - edge)
    if thin.any():                                       # flecks of texture are not lines
        plab, pn = ndimage.label(_thin_mask(h, w, ys, xs, thin), structure=np.ones((3, 3)))
        size = np.bincount(plab[ys, xs], minlength=pn + 1)
        thin &= size[plab[ys, xs]] >= SHORTEST
    thick_px = np.zeros((h, w), np.uint8)
    thick_px[ys[~thin], xs[~thin]] = 1
    if thick_px.any():
        r = 2 * NEAR_THICK + 1
        near = cv2.dilate(thick_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0
        thin &= ~near[ys, xs]
    col = (np.asarray(ink, np.float32)[ys, xs] if ink is not None else np.zeros((len(ys), 3), np.float32))
    # neighbours along the skeleton (both thin)
    idx = np.full((h + 2, w + 2), -1, np.int64)
    idx[ys + 1, xs + 1] = np.arange(len(ys))
    segs = []
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1)):
        j = idx[ys + 1 + dy, xs + 1 + dx]
        ok = (j >= 0) & thin
        ok[ok] &= thin[j[ok]]
        segs.append(np.stack([np.nonzero(ok)[0], j[ok]], 1))
    segs = np.concatenate(segs) if segs else np.zeros((0, 2), np.int64)
    # the centres evened along the line
    for f in (EVEN_IN, EVEN_OUT) * EVEN:
        sx, sy, cnt = np.zeros(len(cx)), np.zeros(len(cx)), np.zeros(len(cx))
        for a, b in ((segs[:, 0], segs[:, 1]), (segs[:, 1], segs[:, 0])):
            np.add.at(sx, a, cx[b])
            np.add.at(sy, a, cy[b])
            np.add.at(cnt, a, 1)
        has = thin & (cnt >= 2)                         # a line's ends stay: the line keeps its length
        cx = np.where(has, cx + f * (sx / np.maximum(cnt, 1) - cx), cx)
        cy = np.where(has, cy + f * (sy / np.maximum(cnt, 1) - cy), cy)
    # a line's end joined to another line ahead of it (a break in the original)
    deg = np.zeros(len(cx), np.int64)
    np.add.at(deg, segs[:, 0], 1)
    np.add.at(deg, segs[:, 1], 1)
    joined = 0
    ends = np.nonzero(thin & (deg == 1))[0]
    if len(ends) and thin.sum() > 1:
        from scipy.spatial import cKDTree
        other = np.nonzero(thin)[0]
        tree = cKDTree(np.stack([cx[other], cy[other]], 1))
        # the piece each point is on (so an end is not joined back onto its own line)
        plab, _ = ndimage.label(_thin_mask(h, w, ys, xs, thin), structure=np.ones((3, 3)))
        piece = plab[ys, xs]
        nb = np.full(len(cx), -1, np.int64)
        nb[segs[:, 0]] = segs[:, 1]
        nb[segs[:, 1]] = segs[:, 0]
        new = []
        for e in ends:
            o = nb[e]
            dvec = np.array([cx[e] - cx[o], cy[e] - cy[o]])
            dn = np.linalg.norm(dvec)
            if dn < 1e-6:
                continue
            dvec /= dn
            best, bd = -1, GAP + 1
            for k in tree.query_ball_point([cx[e], cy[e]], GAP):
                j = other[k]
                if piece[j] == piece[e]:
                    continue
                v = np.array([cx[j] - cx[e], cy[j] - cy[e]])
                dist = np.linalg.norm(v)
                if dist < 1e-6 or (v @ dvec) / dist < AHEAD:
                    continue
                if dist < bd:
                    best, bd = j, dist
            if best >= 0:
                new.append((e, best))
        if new:
            segs = np.concatenate([segs, np.array(new, np.int64)])
            joined = len(new)
    # a thin point with no thin neighbour is a dot
    alone = thin & (deg == 0)
    if alone.any():
        a = np.nonzero(alone)[0]
        segs = np.concatenate([segs, np.stack([a, a], 1)])
    return {"shape": (h, w), "x": cx.astype(np.float32), "y": cy.astype(np.float32), "nx": nx, "ny": ny,
            "width": width, "peak": pk, "colour": col, "thin": thin, "px": np.stack([xs, ys], 1).astype(np.int32),
            "segments": segs.astype(np.int32), "joined": joined}


def _thin_mask(h: int, w: int, ys: np.ndarray, xs: np.ndarray, thin: np.ndarray) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[ys[thin], xs[thin]] = True
    return m


def _to_new(lines: dict, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = lines["shape"]
    W, H = size
    kx, ky = W / w, H / h
    return (lines["x"] + 0.5) * kx - 0.5, (lines["y"] + 0.5) * ky - 0.5, math.sqrt(kx * ky)


def draw(lines: dict, size: tuple[int, int], only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The thin lines drawn at size (W, H): (how much of each pixel is ink 0–1, the ink colour (H, W, 3)).
    only: per point, the points whose segments are drawn (a segment with either end in it)."""
    W, H = size
    alpha = np.zeros((H, W), np.float32)
    colour = np.zeros((H, W, 3), np.float32)
    segs = lines["segments"]
    if only is not None and len(segs):
        segs = segs[only[segs[:, 0]] | only[segs[:, 1]]]
    if not len(segs):
        return alpha, colour
    X, Y, k = _to_new(lines, size)
    wn = np.maximum(lines["width"] * k, LEAST_NEW)
    dens = np.clip(lines["width"] * k / wn, 0, 1)
    a, b = segs[:, 0], segs[:, 1]
    # each segment is drawn into the pixels of a box around it, by the exact distance to the segment; a
    # pixel keeps the darkest of the segments near it (and that one's colour)
    reach = wn.max() / 2 + EDGE_NEW
    lo_x = np.floor(np.minimum(X[a], X[b]) - reach).astype(np.int64)
    lo_y = np.floor(np.minimum(Y[a], Y[b]) - reach).astype(np.int64)
    box = int(np.ceil(max(np.abs(X[b] - X[a]).max(), np.abs(Y[b] - Y[a]).max()) + 2 * reach)) + 2
    gy, gx = np.mgrid[0:box, 0:box]
    gy, gx = gy.ravel(), gx.ravel()
    best = np.full(H * W, -1.0, np.float32)
    col_at = np.zeros((H * W, 3), np.float32)
    chunk = max(1, 4_000_000 // (box * box))
    for lo in range(0, len(segs), chunk):
        sl = slice(lo, lo + chunk)
        sa, sb = a[sl], b[sl]
        px = (lo_x[sl, None] + gx[None, :]).astype(np.float32)
        py = (lo_y[sl, None] + gy[None, :]).astype(np.float32)
        ax, ay = X[sa][:, None], Y[sa][:, None]
        vx, vy = (X[sb] - X[sa])[:, None], (Y[sb] - Y[sa])[:, None]
        vv = vx * vx + vy * vy
        u = np.where(vv > 1e-9, np.clip(((px - ax) * vx + (py - ay) * vy) / np.maximum(vv, 1e-9), 0, 1), 0)
        d = np.hypot(px - (ax + u * vx), py - (ay + u * vy))
        half = (wn[sa][:, None] * (1 - u) + wn[sb][:, None] * u) / 2
        de = dens[sa][:, None] * (1 - u) + dens[sb][:, None] * u
        on = (np.clip((half - d) / EDGE_NEW + 0.5, 0, 1) * de).astype(np.float32)
        inside = (on > 0) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if not inside.any():
            continue
        flat = (py[inside].astype(np.int64) * W + px[inside].astype(np.int64))
        val = on[inside]
        uu = u[inside]
        rows = np.nonzero(inside)[0]
        col = (lines["colour"][sa][rows] * (1 - uu[:, None]) + lines["colour"][sb][rows] * uu[:, None])
        order = np.argsort(val, kind="stable")             # the darkest written last wins
        flat, val, col = flat[order], val[order], col[order]
        better = val > best[flat]
        flat, val, col = flat[better], val[better], col[better]
        best[flat] = val
        col_at[flat] = col
    alpha = np.maximum(best, 0).reshape(H, W)
    colour = col_at.reshape(H, W, 3)
    return alpha, colour


def protect(lines_layer: np.ndarray, cover: np.ndarray, ink: np.ndarray, outline: np.ndarray | None = None,
            read_lines: dict | None = None, fill: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """The layers' lines (H, W, 4: ink colour, how much is ink as alpha) with the thin lines drawn again as
    lines. cover, ink: the original's ink share and ink colour (layered.take_apart). outline: the new size's
    alpha 0–1 (the lines are cut by it). Returns (the lines layer, the thin lines read)."""
    H, W = lines_layer.shape[:2]
    tl = read_lines if read_lines is not None else read(cover, ink, fill=fill)
    if not tl["thin"].any():
        return lines_layer, tl
    old = lines_layer[..., 3].astype(np.float32) / 255
    weak = weak_points(tl, old)
    tl["weak"] = weak
    if not weak.any():
        return lines_layer, tl
    a_t, c_t = draw(tl, (W, H), only=weak)
    if outline is not None:
        a_t = a_t * outline
    new = np.maximum(old, a_t)                 # only ink is added: a break is filled, nothing is taken away
    use = a_t > old
    rgb = np.where(use[..., None], c_t, lines_layer[..., :3].astype(np.float32))
    return np.dstack([rgb, new * 255]).astype(np.float32), tl


def weak_points(lines: dict, old: np.ndarray) -> np.ndarray:
    """The thin points where the layers' line (old: how much is ink at the new size) came out broken, faded or
    narrow: its darkest point across, or its width, under WEAK of what the original's line should give."""
    t = lines["thin"]
    weak = np.zeros(len(t), bool)
    if not t.any():
        return weak
    H, W = old.shape
    X, Y, k = _to_new(lines, (W, H))
    sel = np.nonzero(t)[0]
    w1, _, pk = across(old, X[sel], Y[sel], lines["nx"][sel], lines["ny"][sel], reach=ACROSS * k, step=0.5)
    w0 = lines["width"][sel]
    expect = np.minimum(w0 * k, 1.0)
    weak[sel] = (pk < WEAK * expect) | (w1 / k < WEAK * w0)
    return weak
