# 元：長編制作デスク v2.14 anime/vecline.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""線の正本 (2026-12-13, ユーザー提案「ベクターの情報を元の絵と分けて持つ」と「先に線を抜き出して、かすれを埋めて、
書き直してからベクターに」): a drawing's lines kept as curves beside the drawing, which stays as it is
(the drawing = the look's master, the curves = the shape's master, the bones and books = the motion's master).

    python -m anime vec-lines <絵> -o <線.vec.json> [--parts 部位の地図.png] [--sheet 比べ.png] [--svg 線.svg]

In this order (the user's 12-13 order: take the lines out, fill the faded breaks, draw them clean, then curves):
  1. take out  the ink share of each pixel (layered.take_apart: lines told from fills and shading); a line is where
               the share is over LEAST and reaches SURE somewhere (a faint smudge is not a line)
  2. centre    the lines thinned to a one-pixel skeleton (linetween.thin8), spurs shorter than the line is wide
               taken off; at each skeleton point the ink is read across the line (thinline.across, as far as the
               line is wide): the centre to a fraction of a pixel and the width (the ink's sum across)
  3. strokes   the skeleton cut at its junctions into strokes; a stroke with no ends is closed (a ring)
  4. fill      a stroke's end joined to another end when the two face each other (each end's way within AHEAD of
               the gap) and the gap is short (JOIN px, or JOIN_WIDE × the line's width): a break where the line
               faded. Ends that do not face each other, or are further apart, are lines meant apart (a line's
               tip, two lines). Every place filled is written down (filled: where, how wide the gap was)
  5. clean     the centres and widths evened along the stroke, then cut down to the points a curve needs
               (Douglas–Peucker, TOL px): a curve through them (Catmull–Rom) is the stroke
  6. compared  the curves drawn back (draw) and set against the drawing's own lines (compare): how far the
               drawing's line centres are from the curves (px: mean and 95%), the share of the drawing's line
               pixels the curves cover (found), the share of the curves' ink on the drawing's lines (true), the
               line area drawn against the line area there was (ink ratio: both read at LINE; a clean line is solid
               where the drawing's was a graded tone, so the area, not the sum of shares, 12-13). Filled places are left out of these. CRITERIA says
               what passes (decided before the trials, 12-13).

The record (<name>.vec.json): every stroke's points (px of the drawing), width at each point, closed or not, ink
colour, the part it lies on (given a part map), and the places filled. No learned model, nothing downloaded:
numpy, scipy and OpenCV (Apache 2.0). The SVG written is a plain W3C SVG 1.1 file (an open standard).
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

VERSION = "vecline-1 (2026-12-13)"
LEAST = 0.08        # ink share from which a pixel belongs to a line (as thinline)
SURE = 0.25         # ... a line must reach this somewhere
LINE = 0.35         # ink share from which a pixel counts as line when compared
JOIN = 5.0          # px of missing ink: a break this short between two ends facing each other is filled
JOIN_WIDE = 1.2     # ... or this many times the line's width, if more
AHEAD = 0.8         # cos: each end's way must point this near the other end
TOL = 0.35          # px: the most a curve's points may leave out (Douglas–Peucker)
EVEN = 3            # times the centres and widths are evened along a stroke
NEAR = 1.0          # px: a line pixel this near the other's line counts as covered (compare)
DRAW_SS = 4         # the curves are drawn this many times larger and made small (smooth edges)
CRITERIA = {"version": "vec-pass-1 (2026-12-13)", "off_mean_px": 0.5, "off_p95_px": 1.2, "found": 0.95,
            "true": 0.95, "ink_ratio": (0.8, 1.25)}
N8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


class VecError(ValueError):
    pass


def _rgba(pic) -> np.ndarray:
    if isinstance(pic, (str, Path)):
        from PIL import Image
        try:
            with Image.open(pic) as im:
                return np.asarray(im.convert("RGBA")).copy()
        except OSError as error:
            raise VecError(f"絵が読めません: {pic}（{error}）") from error
    a = np.asarray(pic)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    if a.shape[2] == 3:
        a = np.dstack([a, np.full(a.shape[:2], 255, a.dtype)])
    return a.astype(np.uint8)


WIDE = 4.0          # px from a mark's middle to its edge from which it is an area (a dark tone), not a line
TONE = 0.3          # line strength under which a pixel is tone (shading, left to the drawing's own pixels)


def ink_of(pic, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(the line share of each pixel 0–1, the picture's colour on white). The line finder's strength
    (lines.strength: dark and narrow against what lies round it — the pencil picture of tween-sketch, which the
    user found clean on 12-09) with its pale tones (under TONE) cut off and its wide dark areas (WIDE) taken out:
    coloured lines (a face's profile in skin colour, hair strands) are lines too, shading is not. scale: how much
    larger than the drawing the picture is (a picture redrawn twice as large has lines twice as wide, so WIDE
    grows with it; 12-13: at 2x a 3 px outline was taken for a dark area and lost)."""
    from .lines import strength
    rgba = _rgba(pic)
    a = rgba[..., 3:4].astype(np.float32) / 255
    rgb = rgba[..., :3].astype(np.float32) * a + 255 * (1 - a)
    on_white = np.dstack([np.clip(np.rint(rgb), 0, 255).astype(np.uint8), np.full(rgb.shape[:2], 255, np.uint8)])
    s = np.clip(strength(on_white), 0, 1)       # on white: a line at the figure's edge is a narrow dark mark too
    cover = np.clip((s - TONE) / (1 - TONE), 0, 1).astype(np.float32)
    core = cover >= 0.5
    if core.any():
        wide = WIDE * scale
        seed = ndimage.distance_transform_edt(core) >= wide
        if seed.any():
            r = int(math.ceil(wide)) + 1
            area = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
            cover[area > 0] = 0
    return cover, rgb


def _line_mask(cover: np.ndarray) -> np.ndarray:
    lo = cover >= LEAST
    lab, n = ndimage.label(lo, structure=np.ones((3, 3)))
    if not n:
        return lo
    peak = ndimage.maximum(cover, lab, index=np.arange(1, n + 1))
    return np.concatenate([[False], np.asarray(peak) >= SURE])[lab]


RIDGE_LEAST = 0.3     # ridge mode: a centre is where the line share peaks across the line and is at least this
RIDGE_REACH = 6.0     # px each side read across a ridge for its width


def _ridge_mask(cover: np.ndarray, normals) -> np.ndarray:
    """Ridge mode (12-13 原画化): the line centres where the line share is highest across the line (its value at
    least that a step to either side along the normal), not the middle of every area over LEAST — in a dense
    drawing (a mass of hair strands, a belt) those areas run together and their middle is no line of the drawing.
    A flat top (a solid line) is thinned to its middle afterwards; pieces kept where they reach SURE."""
    NX, NY = normals
    h, w = cover.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    plus = ndimage.map_coordinates(cover, [yy + NY, xx + NX], order=1, mode="constant")
    minus = ndimage.map_coordinates(cover, [yy - NY, xx - NX], order=1, mode="constant")
    r = (cover >= plus - 1e-4) & (cover >= minus - 1e-4) & (cover >= RIDGE_LEAST)
    lab, n = ndimage.label(r, structure=np.ones((3, 3)))
    if not n:
        return r
    peak = ndimage.maximum(cover, lab, index=np.arange(1, n + 1))
    return np.concatenate([[False], np.asarray(peak) >= SURE])[lab]


def _fwhm(cover: np.ndarray, x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray,
          reach: float = RIDGE_REACH, step: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Across a ridge: the width where the line share stays over half its peak (unbroken round the centre), and
    the shift of that run's middle along the normal."""
    offs = np.arange(-reach, reach + 1e-6, step, dtype=np.float32)
    X = x[:, None] + nx[:, None] * offs
    Y = y[:, None] + ny[:, None] * offs
    c = ndimage.map_coordinates(cover.astype(np.float32), [Y.ravel(), X.ravel()], order=1,
                                mode="constant").reshape(X.shape)
    mid = len(offs) // 2
    k = int(round(1.0 / step))
    peak = c[:, mid - k:mid + k + 1].max(1)
    on = c >= 0.5 * peak[:, None]
    right = np.cumprod(on[:, mid:], axis=1).sum(1)
    left = np.cumprod(on[:, :mid + 1][:, ::-1], axis=1).sum(1)
    width = (left + right - 1) * step
    shift = (right - left) * step / 2
    return np.maximum(width, step).astype(np.float32), shift.astype(np.float32)


def _graph(sk: np.ndarray) -> dict:
    """The skeleton's pixels joined to their neighbours, a diagonal step left out where two straight steps make
    it (so a staircase is a line, not a row of junctions): {(y, x): {neighbours}}."""
    on = set(zip(*map(lambda v: v.tolist(), np.nonzero(sk))))
    adj = {p: set() for p in on}
    for (y, x) in on:
        for dy, dx in N8:
            q = (y + dy, x + dx)
            if q not in on:
                continue
            if dy and dx and ((y, x + dx) in on or (y + dy, x) in on):
                continue
            adj[(y, x)].add(q)
    return adj


def _prune(sk: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Spurs (an end to a junction, shorter than twice the line's half width + 1) taken off, twice."""
    sk = sk.copy()
    for _ in range(2):
        adj = _graph(sk)
        for p, nb in adj.items():
            if len(nb) != 1:
                continue
            path, prev, cur = [p], None, p
            while True:
                nxt = [q for q in adj[cur] if q != prev]
                if len(adj[cur]) >= 3 or len(nxt) != 1 and cur != p:
                    break
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                if len(adj[cur]) >= 3:
                    break
                path.append(cur)
            if len(adj[cur]) >= 3 and len(path) < 2.0 * (float(half[p]) + 1.0):
                for q in path:
                    sk[q] = False
    return sk


def _trace(sk: np.ndarray) -> list[tuple[list, bool]]:
    """The skeleton cut at its junctions: [(pixels (y, x) in order, closed)]."""
    adj = _graph(sk)
    node = {p for p, nb in adj.items() if len(nb) != 2}
    done = set()
    out = []
    for p in node:
        for n in adj[p]:
            if frozenset((p, n)) in done:
                continue
            path, prev, cur = [p], p, n
            done.add(frozenset((p, n)))
            while True:
                path.append(cur)
                if cur in node:
                    break
                nxt = [q for q in adj[cur] if q != prev]
                if not nxt:
                    break
                done.add(frozenset((cur, nxt[0])))
                prev, cur = cur, nxt[0]
            if len(path) == 2 and path[0] in node and path[1] in node and len(adj[path[0]]) >= 3 \
                    and len(adj[path[1]]) >= 3:
                continue                                       # two pixels of one junction
            out.append((path, False))
    for p in adj:                                              # rings: no node on them
        if p in node or any(frozenset((p, q)) in done for q in adj[p]):
            continue
        path, prev, cur = [p], None, p
        while True:
            nxt = [q for q in adj[cur] if q != prev and frozenset((cur, q)) not in done]
            if not nxt:
                break
            done.add(frozenset((cur, nxt[0])))
            prev, cur = cur, nxt[0]
            if cur == p:
                break
            path.append(cur)
        if len(path) >= 3:
            out.append((path, True))
    return out


def _centres(cover: np.ndarray, pix: list, half: np.ndarray, normals=None) -> tuple[np.ndarray, np.ndarray]:
    """Each skeleton pixel's centre (to a fraction of a px) and width. normals: thinline._normals(cover), made
    once per picture (made here when not given)."""
    from .thinline import _normals, across
    ys = np.array([p[0] for p in pix], np.float32)
    xs = np.array([p[1] for p in pix], np.float32)
    NX, NY = normals if normals is not None else _normals(cover)
    iy, ix = ys.astype(int), xs.astype(int)
    nx, ny = NX[iy, ix], NY[iy, ix]
    reach = float(max(2.5, np.median(half[iy, ix]) * 1.6 + 1.0))
    width, shift, _ = across(cover, xs, ys, nx, ny, reach=reach)
    shift = np.clip(shift, -0.75, 0.75)
    # strands side by side: the reading across runs on into the next one; no wider than the line's own mark here
    width = np.minimum(width, 2.0 * half[iy, ix] + 0.5)
    return np.stack([xs + nx * shift, ys + ny * shift], 1), width


def _end(pts: np.ndarray, at_start: bool) -> tuple[np.ndarray, np.ndarray]:
    k = min(len(pts) - 1, 5)
    if k < 1:
        return pts[0], np.zeros(2)
    a, b = (pts[0], pts[k]) if at_start else (pts[-1], pts[-1 - k])
    d = a - b
    n = np.linalg.norm(d)
    return a, (d / n if n > 1e-6 else d)


def _missing(cover: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """px along a → b where the ink is gone (under LINE): the break itself, not the skeleton's gap (a skeleton
    stops about half a line's width short of the ink's end)."""
    n = max(2, int(np.ceil(np.linalg.norm(b - a) * 4)))
    t = np.linspace(0, 1, n)
    xy = a[None] * (1 - t[:, None]) + b[None] * t[:, None]
    c = ndimage.map_coordinates(cover, [xy[:, 1], xy[:, 0]], order=1, mode="constant")
    return float((c < LINE).mean() * np.linalg.norm(b - a))


def _fill(strokes: list[dict], junction_ends: set, cover: np.ndarray) -> list[dict]:
    """Ends facing each other across a short break joined (strokes changed in place); returns the places filled.
    Each round joins every pair it can whose lines no other pair of the round touches, the least missing ink
    first (12-13: one pair a round, every end looked at again each time, took minutes on a dense drawing)."""
    from scipy.spatial import cKDTree
    filled = []
    while True:
        ends = []
        for i, s in enumerate(strokes):
            if s["closed"] or s.get("gone"):
                continue
            for at_start in (True, False):
                if (i, at_start) in junction_ends:
                    continue
                p, d = _end(s["pts"], at_start)
                ends.append((i, at_start, p, d, float(np.median(s["w"]))))
        if len(ends) < 2:
            return filled
        widths = np.array([e[4] for e in ends])
        wfar = float(np.percentile(widths, 95))
        reach = max(JOIN, JOIN_WIDE * wfar) + 3.0 * wfar + 2
        found = []
        for a, b in cKDTree(np.array([e[2] for e in ends])).query_pairs(reach):
            i, sa, pa, da, wa = ends[a]
            j, sb, pb, db, wb = ends[b]
            if i == j and len(strokes[i]["pts"]) < 12:
                continue
            v = pb - pa
            dist = float(np.hypot(v[0], v[1]))
            limit = max(JOIN, JOIN_WIDE * max(wa, wb))
            if dist < 1e-6 or dist > limit + 1.5 * (wa + wb) + 2:
                continue
            v = v / dist
            if float(da @ v) < AHEAD or float(db @ -v) < AHEAD:
                continue
            gone = _missing(cover, pa, pb)
            if gone > limit:
                continue
            found.append((gone, a, b))
        if not found:
            return filled
        used = set()
        for gone, a, b in sorted(found):
            (i, sa, pa, _, _), (j, sb, pb, _, _) = ends[a], ends[b]
            if i in used or j in used:
                continue
            used.update((i, j))
            filled.append({"at": [round(float((pa[0] + pb[0]) / 2), 2), round(float((pa[1] + pb[1]) / 2), 2)],
                           "gap_px": round(gone, 2), "from": [round(float(v), 2) for v in pa],
                           "to": [round(float(v), 2) for v in pb]})
            _join(strokes, junction_ends, i, sa, j, sb)


def _join(strokes: list[dict], junction_ends: set, i: int, sa: bool, j: int, sb: bool) -> None:
    if i == j:
        strokes[i]["closed"] = True
        return
    A, B = strokes[i], strokes[j]
    pa_, wa_ = (A["pts"][::-1], A["w"][::-1]) if sa else (A["pts"], A["w"])     # A ends at the gap
    pb_, wb_ = (B["pts"], B["w"]) if sb else (B["pts"][::-1], B["w"][::-1])     # B starts at the gap
    A["pts"], A["w"] = np.concatenate([pa_, pb_]), np.concatenate([wa_, wb_])
    A.setdefault("filled_at", []).append(len(pa_))
    B["gone"] = True
    # B's ends at junctions now belong to A's end
    jb_end = (j, not sb) in junction_ends
    junction_ends.discard((j, True))
    junction_ends.discard((j, False))
    ja_start = (i, not sa) in junction_ends
    junction_ends.discard((i, True))
    junction_ends.discard((i, False))
    if ja_start:
        junction_ends.add((i, True))
    if jb_end:
        junction_ends.add((i, False))


def _even(a: np.ndarray, closed: bool, times: int = EVEN) -> np.ndarray:
    a = a.astype(np.float64).copy()
    for _ in range(times):
        if closed:
            a = (np.roll(a, 1, 0) + 2 * a + np.roll(a, -1, 0)) / 4
        elif len(a) > 2:
            a[1:-1] = (a[:-2] + 2 * a[1:-1] + a[2:]) / 4
    return a


def _dp(pts: np.ndarray, tol: float) -> list[int]:
    """Douglas–Peucker: the indexes kept."""
    keep = [0, len(pts) - 1]
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = pts[b] - pts[a]
        L = np.linalg.norm(seg)
        mid = pts[a + 1:b]
        if L < 1e-9:
            d = np.linalg.norm(mid - pts[a], axis=1)
        else:
            q = mid - pts[a]
            d = np.abs(seg[0] * q[:, 1] - seg[1] * q[:, 0]) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            keep.append(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(set(keep))


def _clean(pts: np.ndarray, w: np.ndarray, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    pts, w = _even(pts, closed), _even(w[:, None], closed)[:, 0]
    if closed:
        cut = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))      # two halves, each kept by D–P
        a = _dp(pts[:cut + 1], TOL)
        b = [cut + i for i in _dp(np.concatenate([pts[cut:], pts[:1]]), TOL)]
        idx = sorted(set(a + [i for i in b if i < len(pts)]))
    else:
        idx = _dp(pts, TOL)
    # a curve through the points must not swing out: where Catmull–Rom leaves the line by over TOL, add points
    for _ in range(4):
        sp, owner = _spline(pts[idx], closed, step=0.5, owner=True)
        add = []
        for k in range(len(idx) - (0 if closed else 1)):
            a, b = idx[k], idx[(k + 1) % len(idx)]
            seg = pts[a:b + 1] if b > a else np.concatenate([pts[a:], pts[:b + 1]])
            if len(seg) < 3:
                continue
            mine = sp[owner == k]
            if not len(mine):
                continue
            d = np.min(np.linalg.norm(seg[:, None] - mine[None], axis=2), axis=1)
            if d.max() > TOL:
                add.append((a + int(np.argmax(d))) % len(pts))
        if not add:
            break
        idx = sorted(set(idx + add))
    return pts[idx], w[idx]


def _spline(pts: np.ndarray, closed: bool, step: float = 0.5, owner: bool = False):
    """Points along the Catmull–Rom curve through pts, about `step` px apart (owner: which span each is on)."""
    pts = np.asarray(pts, np.float64)
    n = len(pts)
    if n == 1:
        return (pts.copy(), np.zeros(1, int)) if owner else pts.copy()
    P = np.concatenate([pts[-1:], pts, pts[:2]]) if closed else np.concatenate([2 * pts[:1] - pts[1:2], pts,
                                                                                 2 * pts[-1:] - pts[-2:-1]])
    out, who = [], []
    for k in range(n if closed else n - 1):
        p0, p1, p2, p3 = P[k], P[k + 1], P[k + 2], P[k + 3]
        m = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / step)))
        t = np.linspace(0, 1, m, endpoint=False)[:, None]
        c = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 +
                   (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
        out.append(c)
        who.append(np.full(len(c), k))
    if not closed:
        out.append(pts[-1:])
        who.append(np.array([n - 2]))
    sp, ow = np.concatenate(out), np.concatenate(who)
    return (sp, ow) if owner else sp


def _spline_w(w: np.ndarray, pts: np.ndarray, closed: bool, step: float):
    """The widths along the curve (linear between the points, matched to _spline's samples)."""
    sp, ow = _spline(pts, closed, step, owner=True)
    n = len(pts)
    out = np.empty(len(sp))
    for k in range(n if closed else n - 1):
        sel = np.nonzero(ow == k)[0]
        if not len(sel):
            continue
        t = np.linspace(0, 1, len(sel), endpoint=False) if (closed or k < n - 2) else np.linspace(0, 1, len(sel))
        out[sel] = w[k] * (1 - t) + w[(k + 1) % n] * t
    return sp, out


def prepare(pic, outline: bool = True) -> np.ndarray:
    """The drawing made ready to be read (step 1's "fill"): a cut-out figure gets its outer edge drawn as a line
    where it has none (tweensketch.frame: the silhouette and a face's profile against the background are lines in
    a drawing). A picture with no clear background is left as it is."""
    rgba = _rgba(pic)
    if outline and (rgba[..., 3] < 128).mean() > 0.01:
        from .tweensketch import frame
        rgba = frame(rgba)[0]
    return rgba


def take(pic, labels: np.ndarray | None = None, names: dict | None = None, outline: bool = True,
         ridge: bool = False, scale: float = 1.0) -> dict:
    """The drawing's lines as strokes (see the module's notes); labels / names: a part map (each pixel's part
    number) and the parts' names, given to tell each stroke's part. outline: the figure's edge drawn first
    where it has no line (prepare). ridge: the centres from the line share's ridges and the widths at half its
    peak (_ridge_mask, _fwhm; for dense painted drawings, 12-13). scale: how much larger than the drawing pic is
    (ink_of)."""
    rgba = prepare(pic, outline)
    cover, ink = ink_of(rgba, scale)
    h, w = cover.shape
    from .linetween import thin8
    from .thinline import _normals
    normals = _normals(cover)
    if ridge:
        mask = _ridge_mask(cover, normals)
        half = np.full(cover.shape, 1.5, np.float32)
    else:
        mask = _line_mask(cover)
        half = ndimage.distance_transform_edt(mask)
    sk = _prune(thin8(mask), half)
    paths = _trace(sk)
    adj = _graph(sk)
    strokes, junction_ends = [], set()
    for path, closed in paths:
        if ridge:
            ys = np.array([q[0] for q in path], np.float32)
            xs = np.array([q[1] for q in path], np.float32)
            iy, ix = ys.astype(int), xs.astype(int)
            nx, ny = normals[0][iy, ix], normals[1][iy, ix]
            wid, shift = _fwhm(cover, xs, ys, nx, ny, reach=RIDGE_REACH * scale)
            shift = np.clip(shift, -0.75, 0.75)
            pts = np.stack([xs + nx * shift, ys + ny * shift], 1)
        else:
            pts, wid = _centres(cover, path, half, normals)
        i = len(strokes)
        strokes.append({"pts": pts, "w": wid, "closed": closed, "pix": path})
        if not closed:
            if len(adj[path[0]]) >= 3:
                junction_ends.add((i, True))
            if len(adj[path[-1]]) >= 3:
                junction_ends.add((i, False))
    filled = _fill(strokes, junction_ends, cover)
    out = []
    for s in strokes:
        if s.get("gone") or len(s["pts"]) < 2:
            continue
        pts, wid = _clean(s["pts"], np.maximum(s["w"], 0.3), s["closed"])
        iy = np.clip(np.round(s["pts"][:, 1]).astype(int), 0, h - 1)
        ix = np.clip(np.round(s["pts"][:, 0]).astype(int), 0, w - 1)
        colour = [int(round(float(v))) for v in np.median(ink[iy, ix], axis=0)]
        part = None
        if labels is not None:
            got = np.asarray(labels)[iy, ix]
            got = got[got > 0]
            if len(got):
                num = int(np.bincount(got).argmax())
                part = (names or {}).get(num, num)
        out.append({"id": len(out) + 1, "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
                    "width": [round(float(v), 2) for v in wid], "closed": bool(s["closed"]), "colour": colour,
                    "part": part, "curve": "catmull-rom"})
    return {"version": VERSION, "size": [w, h], "strokes": out, "filled": filled, "outline": bool(outline),
            "made": datetime.now().isoformat(timespec="seconds")}


def _stroke_cover(s: dict, scale: float, W: int, H: int):
    """One stroke drawn in its own box: (x0, y0, the box's ink share) or None when it lies outside the picture."""
    ss = DRAW_SS
    pts = np.asarray(s["points"], np.float64)
    wid = np.asarray(s["width"], np.float64)
    if len(pts) == 1:
        sp, sw = pts, wid
    else:
        sp, sw = _spline_w(wid, pts, s["closed"], step=0.5 / max(scale, 1e-6))
    if s["closed"] and len(sp) > 1:
        sp, sw = np.concatenate([sp, sp[:1]]), np.concatenate([sw, sw[:1]])
    pad = float(sw.max()) * scale / 2 + 2
    x0 = max(0, int(math.floor(sp[:, 0].min() * scale - pad)))
    y0 = max(0, int(math.floor(sp[:, 1].min() * scale - pad)))
    x1 = min(W, int(math.ceil(sp[:, 0].max() * scale + pad)) + 1)
    y1 = min(H, int(math.ceil(sp[:, 1].max() * scale + pad)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    big = np.zeros(((y1 - y0) * ss, (x1 - x0) * ss), np.uint8)
    f = scale * ss
    q = np.round((sp * scale - [x0, y0]) * ss * 16).astype(np.int64)
    for k in range(len(q)):
        r = max(1, int(round(sw[k] * f / 2)))
        cv2.circle(big, (int(q[k][0]), int(q[k][1])), r * 16, 255, -1, cv2.LINE_8, shift=4)
        if k:
            t = max(1, int(round(min(sw[k], sw[k - 1]) * f)))
            cv2.line(big, (int(q[k - 1][0]), int(q[k - 1][1])), (int(q[k][0]), int(q[k][1])), 255, t,
                     cv2.LINE_8, shift=4)
    c = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return x0, y0, c


def cover_of(vec: dict, scale: float = 1.0, size: tuple[int, int] | None = None) -> np.ndarray:
    """The curves drawn: each pixel's ink share 0–1 (scale: how many times larger than the drawing). Each stroke
    is drawn in its own box (a picture of a thousand strokes in seconds, not minutes)."""
    W, H = size or (int(round(vec["size"][0] * scale)), int(round(vec["size"][1] * scale)))
    out = np.zeros((H, W), np.float32)
    for s in vec["strokes"]:
        got = _stroke_cover(s, scale, W, H)
        if got is None:
            continue
        x0, y0, c = got
        region = out[y0:y0 + c.shape[0], x0:x0 + c.shape[1]]
        np.maximum(region, c, out=region)
    return out


def draw(vec: dict, scale: float = 1.0, size: tuple[int, int] | None = None) -> np.ndarray:
    """The curves drawn as an RGBA picture (each stroke in its ink colour, clear elsewhere)."""
    W, H = size or (int(round(vec["size"][0] * scale)), int(round(vec["size"][1] * scale)))
    rgb = np.zeros((H, W, 3), np.float32)        # premultiplied by alpha
    alpha = np.zeros((H, W), np.float32)
    for s in vec["strokes"]:
        got = _stroke_cover(s, scale, W, H)
        if got is None:
            continue
        x0, y0, c = got
        ys, xs = slice(y0, y0 + c.shape[0]), slice(x0, x0 + c.shape[1])
        rgb[ys, xs] = rgb[ys, xs] * (1 - c[..., None]) + np.asarray(s["colour"], np.float32) * c[..., None]
        alpha[ys, xs] = alpha[ys, xs] * (1 - c) + c
    colour = rgb / np.maximum(alpha, 1e-4)[..., None]
    out = np.dstack([colour * (alpha[..., None] > 0), alpha * 255])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def compare(pic, vec: dict) -> dict:
    """The curves set against the drawing's own lines, read the same way (prepare; filled places left out):
    see CRITERIA."""
    cover, _ = ink_of(prepare(pic, vec.get("outline", True)))
    h, w = cover.shape
    drawn = cover_of(vec, 1.0, (w, h))
    o, r = cover >= LINE, drawn >= LINE
    skip = np.zeros((h, w), np.uint8)
    for f in vec.get("filled", []):
        a, b = np.asarray(f["from"]), np.asarray(f["to"])
        cv2.line(skip, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), 1,
                 max(3, int(round(f["gap_px"] / 2)) + 4))
    keep = skip == 0
    d_to_r = ndimage.distance_transform_edt(~r)
    d_to_o = ndimage.distance_transform_edt(~o)
    found = float((d_to_r[o & keep] <= NEAR).mean()) if (o & keep).any() else 1.0
    true = float((d_to_o[r & keep] <= NEAR).mean()) if (r & keep).any() else 1.0
    ink_ratio = float((r & keep).sum() / max((o & keep).sum(), 1))    # line area drawn / line area there was
    # the drawing's line centres against the curves
    from .linetween import thin8
    mask = _line_mask(cover)
    half = ndimage.distance_transform_edt(mask)
    sk = thin8(mask) & keep
    ys, xs = np.nonzero(sk)
    offs = np.zeros(0)
    if len(ys):
        pts, _ = _centres(cover, list(zip(ys, xs)), half)
        curve = [_spline(np.asarray(s["points"]), s["closed"], 0.25) for s in vec["strokes"] if len(s["points"]) > 1]
        if curve:
            from scipy.spatial import cKDTree
            # line ends: the skeleton stops short of the ink's tip, the curve with it — left out (2 px)
            offs, _ = cKDTree(np.concatenate(curve)).query(pts)
    c = CRITERIA
    got = {"off_mean_px": round(float(offs.mean()) if len(offs) else 0.0, 3),
           "off_p95_px": round(float(np.percentile(offs, 95)) if len(offs) else 0.0, 3),
           "found": round(found, 4), "true": round(true, 4), "ink_ratio": round(ink_ratio, 3),
           "strokes": len(vec["strokes"]), "points": sum(len(s["points"]) for s in vec["strokes"]),
           "filled": len(vec.get("filled", [])), "criteria": c["version"]}
    got["pass"] = bool(got["off_mean_px"] <= c["off_mean_px"] and got["off_p95_px"] <= c["off_p95_px"]
                       and got["found"] >= c["found"] and got["true"] >= c["true"]
                       and c["ink_ratio"][0] <= got["ink_ratio"] <= c["ink_ratio"][1])
    return got


TIDY_JOIN = 10.0      # px: ends at most this far apart, facing each other, are one line
TIDY_FACE = 0.85      # cos: how straight on the two ends must face across the gap
TIDY_LEAST = 4.0      # px: an open stroke shorter than this (and than two widths) is a speck
BRIDGE_REACH = 6.0    # px: an open end is carried onto another line at most this far (C25 F239: 92 % of ends
                      # have a line within 6 px, 12-13)
BRIDGE_FACE = 0.8     # cos: the end must point at the place it goes to (a strand beside a strand points past it)
BRIDGE_INK = 0.25     # ink share under which a px of the gap counts as bare, when the drawing is given
BRIDGE_GONE = 1.0     # px: at most this much of the gap bare (the drawing's line goes on across it)
BRIDGE_TOUCH = 0.75   # px: an end this near another line already meets it


def _length(pts: np.ndarray) -> float:
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def _bridge(strokes: list[dict], reach: float, face: float, ink: np.ndarray | None) -> int:
    """Open ends carried onto the nearest other line they point at (an end short of a line: a T, or an end
    short of another end); with `ink`, only where the drawing goes on across the gap. In place; how many."""
    from scipy.spatial import cKDTree
    pts, owner, at = [], [], []
    for i, s in enumerate(strokes):
        p = np.asarray(s["points"], float)
        if len(p) == 0:
            continue
        seg = [p[:1]]
        for a, b in zip(p[:-1], p[1:]):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) * 2)))
            t = np.linspace(0, 1, n + 1)[1:, None]
            seg.append(a + (b - a) * t)
        q = np.concatenate(seg)
        pts.append(q)
        owner += [i] * len(q)
        at += list(range(len(q)))
    if not pts:
        return 0
    cloud = np.concatenate(pts)
    owner = np.asarray(owner)
    tree = cKDTree(cloud)
    todo = []
    for i, s in enumerate(strokes):
        if s["closed"] or len(s["points"]) < 2:
            continue
        p = np.asarray(s["points"], float)
        for e in (0, 1):
            end, d = _end(p, e == 0)
            if not d.any():
                continue
            near = [k for k in tree.query_ball_point(end, reach) if owner[k] != i]
            if not near:
                continue
            gaps = np.hypot(*(cloud[near] - end).T)
            if gaps.min() <= BRIDGE_TOUCH:
                continue                                           # it already meets a line
            best = None
            for k, g in zip(near, gaps):
                o = strokes[owner[k]]
                if o.get("part") != s.get("part"):
                    continue
                if float(d @ ((cloud[k] - end) / g)) < face:
                    continue
                if ink is not None:
                    n = max(2, int(np.ceil(g * 2)))
                    t = np.linspace(0, 1, n)
                    xy = end[None] * (1 - t[:, None]) + cloud[k][None] * t[:, None]
                    c = ndimage.map_coordinates(ink, [xy[:, 1], xy[:, 0]], order=1, mode="constant")
                    if float((c < BRIDGE_INK).mean() * g) > BRIDGE_GONE:
                        continue
                if best is None or g < best[0]:
                    best = (float(g), k)
            if best is not None:
                todo.append((best[0], i, e, best[1]))
    done, met = 0, set()
    for g, i, e, k in sorted(todo):
        j = int(owner[k])
        if (i, e) in met:
            continue
        q = [round(float(v), 2) for v in cloud[k]]
        s = strokes[i]
        w = s["width"][0] if e == 0 else s["width"][-1]
        if e == 0:
            s["points"] = [q] + list(s["points"])
            s["width"] = [w] + list(s["width"])
        else:
            s["points"] = list(s["points"]) + [q]
            s["width"] = list(s["width"]) + [w]
        met.add((i, e))
        o = np.asarray(strokes[j]["points"], float)                # the other line's end it reached meets too
        for oe, op in ((0, o[0]), (1, o[-1])):
            if np.hypot(*(op - cloud[k])) <= 1.5:
                met.add((j, oe))
        done += 1
    return done


def tidy(vec: dict, join: float = TIDY_JOIN, face: float = TIDY_FACE, least: float = TIDY_LEAST,
         reach: float = BRIDGE_REACH, ink: np.ndarray | None = None) -> dict:
    """The line master made fewer, longer lines for a 原画 (12-13 ユーザー「レイヤー重ねてキャラクターおいてそのまま
    原画化」): open strokes whose ends face each other across a gap of at most `join` px (each end's direction and
    the gap within cos `face`; the same part) become one; open strokes shorter than `least` px and two widths are
    dropped. Closed strokes (eyes, rings) are kept as they are. Then 近い線とつなぐ (12-13 ユーザー「抜き出した後近い
    線と繋ぐは難しい？」): an open end at most `reach` px short of another line it points at is carried onto it
    (with `ink`, the drawing's line share in the same px, only where the ink goes on across the gap).
    Returns a new vec with "tidy": counts."""
    strokes = [dict(s) for s in vec["strokes"]]
    keep, dropped = [], 0
    for s in strokes:
        pts = np.asarray(s["points"], float)
        w = float(np.median(s["width"])) if s["width"] else 1.0
        if not s["closed"] and _length(pts) < max(least, 2 * w):
            dropped += 1
            continue
        keep.append(s)
    opened = [i for i, s in enumerate(keep) if not s["closed"] and len(s["points"]) >= 2]
    ends, dirs = [], []
    for i in opened:
        pts = np.asarray(keep[i]["points"], float)
        k = min(2, len(pts) - 1)
        for e, (p, q) in enumerate(((pts[0], pts[k]), (pts[-1], pts[-1 - k]))):
            d = p - q
            n = float(np.hypot(*d))
            ends.append((i, e, p))
            dirs.append(d / n if n else d)
    pairs = []
    if ends:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.array([p for _, _, p in ends]))
        for a, b in tree.query_pairs(join):
            (i, ea, pa), (j, eb, pb) = ends[a], ends[b]
            if i == j or keep[i].get("part") != keep[j].get("part"):
                continue
            g = pb - pa
            dist = float(np.hypot(*g))
            if dist > 0:
                g = g / dist
                if float(dirs[a] @ g) < face or float(dirs[b] @ -g) < face:
                    continue
            pairs.append((dist, a, b))
    link = {}
    root = {i: i for i in opened}

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    joined = 0
    for _, a, b in sorted(pairs):
        if a in link or b in link:
            continue
        ia, ib = find(ends[a][0]), find(ends[b][0])
        if ia == ib:
            continue                                   # would close a chain on itself: left open
        root[ia] = ib
        link[a], link[b] = b, a
        joined += 1
    end_index = {(i, e): n for n, (i, e, _) in enumerate(ends)}
    done, out = set(), []
    for i in range(len(keep)):
        if i in done:
            continue
        if i not in root or (end_index.get((i, 0)) not in link and end_index.get((i, 1)) not in link):
            done.add(i)
            out.append(keep[i])
            continue
        # walk back to the chain's free end, then gather the chain forward from there
        cur, back_end, seen = i, 0, {i}
        while True:
            b = end_index[(cur, back_end)]
            if b not in link:
                break
            j, ej, _ = ends[link[b]]
            if j in seen:
                break
            seen.add(j)
            cur, back_end = j, 1 - ej
        pts, wid, first = [], [], keep[cur]
        e_in = back_end                                # the free end we start from
        while True:
            s = keep[cur]
            done.add(cur)
            p, w = list(s["points"]), list(s["width"])
            if e_in == 1:
                p, w = p[::-1], w[::-1]
            pts += p
            wid += w
            out_end = end_index[(cur, 1 - e_in)]
            if out_end not in link:
                break
            j, ej, _ = ends[link[out_end]]
            if j in done:
                break
            cur, e_in = j, ej
        out.append({**first, "points": pts, "width": wid, "closed": False})
    bridged = _bridge(out, reach, BRIDGE_FACE, ink) if reach > 0 else 0
    return {**vec, "strokes": out, "tidy": {"joined": joined, "dropped": dropped, "bridged": bridged}}
