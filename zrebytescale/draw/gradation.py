# 元：長編制作デスク v2.14 anime/gradation.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Gradations kept as gradations when a picture is enlarged (グラデーションの保護, 2026-12-07, ユーザー提案
「グラデーション保護：始点・終点・方向・区間ごとの RGB と変化率で表し、変化率で補間する」).

Why: two things go wrong in a gradation when it is enlarged.
  - The original's 8-bit steps grow with the enlargement: a slow gradation (a glow, a sky) shows bands.
  - With Real-ESRGAN's fills (split-up --colour esrgan) the model draws strands, edges and dark blots in soft
    places that the original has not (12-07, a manga page: the fine-detail pass carried them in).
Our own fills (layers, the default) follow the original; so only the steps are theirs.

  1. read     in the original's colour with the lines taken out (layered.take_apart), a gradation is where
              the colour changes smoothly: the change per px (smoothed) between RATE_LOW and RATE_HIGH, the
              colour no rougher than ROUGH around its smooth self, no hard edge within EDGE_NEAR, no ink. Each
              connected gradation (MIN_AREA or more) is told by its direction, its rate of change (lightness
              per px), its start and end colours along the direction, and its size
  2. expected the colour the gradation should have at the new size: the original's colour inside the
              gradation evened over EVEN px (a straight ramp stays exactly as it is under the evening; the
              gradation's own pixels only, so nothing comes in across its edge), enlarged smoothly
  3. checked  the enlargement against it: drift (its broad colour off), rate off (its change along the
              gradation's direction against the expected change), blots (its middle-sized wobble the
              expected has not), and the share of the gradation that is invented: off by more than TOL plus
              the original's own roughness there
              (the allowance also takes in the original's own soft shapes, its colour off its evened self:
              an ornament the evening took out is the original's, not invented); steps (how far the
              enlargement, evened over its own px, is off the expected where the original holds nothing but
              8-bit steps)
  4. kept     where the original holds nothing but 8-bit steps (off its evened self by no more than STEPS),
              the gradation is drawn again by its rate (the expected colour); where the enlargement is
              invented it is brought back (by how far it is past the allowance, covering the stroke whole,
              softened over the new size's px so no seam shows). What is drawn again is given a half-level
              of noise, so its 8-bit steps do not show as bands. The rest is left as it was made
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

RATE_LOW = 0.15     # lightness (0–255) per px of the original: slower is flat (left to the flat parts)
RATE_HIGH = 6.0     # ... faster is an edge or a shape, not a gradation
ROUGH = 2.5         # lightness: a gradation is no rougher than this around its smooth self (texture is not one)
EDGE_STEP = 12.0    # lightness per px from which a change is a hard edge
EDGE_NEAR = 2       # px of the original: a gradation keeps this far from a hard edge and from ink
INK_LEAST = 0.05    # ink share from which a pixel is line
MIN_AREA = 100      # px of the original: a smaller smooth patch is not told as a gradation
EVEN = 1.5          # px of the original: the expected colour is the gradation's colour evened over this
TOL = 4.0           # 0–255, largest channel: the enlargement may be this far off the expected colour ...
ROUGH_ALLOW = 1.5   # ... plus this many times the original's own roughness there
DETAIL_ALLOW = 1.0  # ... plus this many times the original's own shapes there (its colour off its evened self)
STEPS = 1.0         # 0–255: where the original is off its evened self by no more than this, what is there is only
STEPS_SOFT = 0.5    # 8-bit steps; there the gradation is drawn again by its rate (no bands), softened over this


def _luma(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _roughness(L: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.0)), (0, 0), 2.0)


def read(colour: np.ndarray, cover: np.ndarray | None = None) -> dict:
    """The gradations of a picture's colour (h, w, 3, lines taken out; cover: the ink share, kept out): the
    mask, the rate (lightness per px) and direction per pixel, the original's roughness, and per gradation
    its number, size, direction (degrees, 0 = right, 90 = up: toward lighter), rate, start and end colours."""
    col = np.asarray(colour, np.float32)
    h, w = col.shape[:2]
    L = _luma(col)
    S = cv2.GaussianBlur(L, (0, 0), 2.0)
    gx = cv2.Sobel(S, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(S, cv2.CV_32F, 0, 1, ksize=3) / 8
    rate = np.hypot(gx, gy)
    rough = _roughness(L)
    hard = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8) > EDGE_STEP
    near = 2 * EDGE_NEAR + 1
    keep_off = hard
    if cover is not None:
        keep_off = keep_off | (np.asarray(cover) >= INK_LEAST)
    keep_off = cv2.dilate(keep_off.astype(np.uint8), np.ones((near, near), np.uint8)) > 0
    mask = (rate >= RATE_LOW) & (rate <= RATE_HIGH) & (rough <= ROUGH) & ~keep_off
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    regions = []
    if n:
        area = np.bincount(lab.ravel(), minlength=n + 1)
        small = area < MIN_AREA
        small[0] = False
        mask &= ~small[lab]
        lab[~mask] = 0
        ys, xs = np.nonzero(mask)
        ids = lab[ys, xs]
        order = np.argsort(ids, kind="stable")
        ys, xs, ids = ys[order], xs[order], ids[order]
        cut = np.searchsorted(ids, np.arange(1, n + 2))
        for r in range(1, n + 1):
            a, b = cut[r - 1], cut[r]
            if b - a < MIN_AREA:
                continue
            yy, xx = ys[a:b], xs[a:b]
            vx, vy = gx[yy, xx], gy[yy, xx]
            # the main direction, toward lighter (doubled angles would lose the sense; the sum keeps it)
            sx, sy = float(vx.sum()), float(vy.sum())
            norm = math.hypot(sx, sy)
            if norm < 1e-6:
                continue
            ux, uy = sx / norm, sy / norm
            t = xx * ux + yy * uy
            lo, hi = np.percentile(t, 5), np.percentile(t, 95)
            band = max((hi - lo) * 0.05, 1.0)
            start = col[yy[t <= lo + band], xx[t <= lo + band]].mean(0)
            end = col[yy[t >= hi - band], xx[t >= hi - band]].mean(0)
            regions.append({"no": len(regions) + 1, "px": int(b - a),
                            "box": [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1],
                            "angle": round(math.degrees(math.atan2(-uy, ux)) % 360, 1),
                            "rate": round(float(np.median(rate[yy, xx])), 2),
                            "length": round(float(hi - lo), 1),
                            "start": [round(float(v), 1) for v in start], "end": [round(float(v), 1) for v in end]})
    even = _even(col, mask)
    detail = np.abs(col - even).max(-1) * mask
    return {"shape": (h, w), "mask": mask, "rate": rate.astype(np.float32), "gx": gx, "gy": gy,
            "rough": rough.astype(np.float32), "regions": regions, "even": even, "detail": detail.astype(np.float32)}


def _even(col: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The colour inside the gradations evened over EVEN px (only their own pixels; past their edge their own
    colour is carried on from the nearest pixel, so the smooth enlargement at an edge reads only its own)."""
    m = mask.astype(np.float32)
    if not m.any():
        return col.copy()
    wgt = cv2.GaussianBlur(m, (0, 0), EVEN)
    even = cv2.GaussianBlur(col * m[..., None], (0, 0), EVEN) / np.maximum(wgt, 1e-6)[..., None]
    _, (iy, ix) = ndimage.distance_transform_edt(wgt < 0.3, return_indices=True)
    return np.where((wgt >= 0.3)[..., None], even, even[iy, ix]).astype(np.float32)


def expected(colour: np.ndarray, grad: dict, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(the expected colour at size (W, H) inside the gradations, the gradations' mask at that size)."""
    W, H = size
    m = grad["mask"].astype(np.float32)
    if not m.any():
        return np.zeros((H, W, 3), np.float32), np.zeros((H, W), bool)
    col = np.asarray(colour, np.float32)
    own = grad["even"] if "even" in grad else _even(col, grad["mask"])
    big = cv2.resize(own, (W, H), interpolation=cv2.INTER_CUBIC)
    lo, hi = col.reshape(-1, 3).min(0), col.reshape(-1, 3).max(0)
    big = np.clip(big, lo, hi)
    inside = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
    return big.astype(np.float32), inside


def _up(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)


def allowance(grad: dict, size: tuple[int, int]) -> np.ndarray:
    """How far an enlargement may be off the expected colour: TOL, the original's roughness and its own shapes
    (a soft ornament the evening took out is the original's, not invented)."""
    return (TOL + ROUGH_ALLOW * _up(grad["rough"], size) + DETAIL_ALLOW * _up(grad["detail"], size)).astype(np.float32)


def only_steps(grad: dict, size: tuple[int, int]) -> np.ndarray:
    """0–1 at size: how much a place of the gradations holds nothing but 8-bit steps."""
    return np.clip((STEPS + STEPS_SOFT - _up(grad["detail"], size)) / STEPS_SOFT, 0, 1).astype(np.float32)


def off_by(out: np.ndarray, exp: np.ndarray, k: float) -> np.ndarray:
    """How far an enlargement is from the expected colour, over the smallest shapes it could draw (largest
    channel, its pixel grain evened first)."""
    o = cv2.GaussianBlur(np.asarray(out, np.float32), (0, 0), max(0.5 * k, 0.5))
    e = cv2.GaussianBlur(exp, (0, 0), max(0.5 * k, 0.5))
    return np.abs(o - e).max(-1)


def check(out: np.ndarray, colour: np.ndarray, grad: dict, exp: np.ndarray | None = None,
          inside: np.ndarray | None = None) -> dict:
    """How the gradations came through an enlargement (out: H, W, 3): drift, rate off, blots and the invented
    share (see the module's text), over the gradations away from their edges."""
    H, W = out.shape[:2]
    h, w = grad["shape"]
    k = math.sqrt((W / w) * (H / h))
    if exp is None or inside is None:
        exp, inside = expected(colour, grad, (W, H))
    core = cv2.erode(inside.astype(np.uint8), np.ones((int(2 * k) + 1,) * 2, np.uint8)) > 0
    if not core.any():
        return {"gradations": len(grad["regions"]), "share": 0.0}
    o = np.asarray(out, np.float32)
    drift = np.abs(cv2.GaussianBlur(o, (0, 0), k) - cv2.GaussianBlur(exp, (0, 0), k)).max(-1)
    EL, OL = _luma(exp), _luma(o)
    ex = cv2.Sobel(EL, cv2.CV_32F, 1, 0, ksize=3) / 8
    ey = cv2.Sobel(EL, cv2.CV_32F, 0, 1, ksize=3) / 8
    em = np.hypot(ex, ey)
    S = cv2.GaussianBlur(OL, (0, 0), 0.7)
    d = (cv2.Sobel(S, cv2.CV_32F, 1, 0, ksize=3) * ex + cv2.Sobel(S, cv2.CV_32F, 0, 1, ksize=3) * ey) / 8 / np.maximum(em, 1e-6)
    band = lambda L: cv2.GaussianBlur(L, (0, 0), 0.5 * k) - cv2.GaussianBlur(L, (0, 0), 3 * k)
    blot = np.abs(band(OL) - band(EL))
    off = off_by(o, exp, k)
    invented = off > allowance(grad, (W, H))
    flat = core & (only_steps(grad, (W, H)) >= 1)
    steps = np.abs(cv2.GaussianBlur(OL, (0, 0), k) - cv2.GaussianBlur(EL, (0, 0), k))
    return {"gradations": len(grad["regions"]), "share": round(float(grad["mask"].mean()), 4),
            "steps": round(float(steps[flat].mean()), 3) if flat.any() else None,
            "drift": round(float(drift[core].mean()), 2),
            "rate_off": round(float(np.abs(d - em)[core].mean() / max(float(em[core].mean()), 1e-6)), 3),
            "blots": round(float(blot[core].mean()), 2),
            "invented": round(float(invented[core].mean()), 4)}


def protect(fills: np.ndarray, colour: np.ndarray, grad: dict | None = None, cover: np.ndarray | None = None,
            seed: int = 0) -> tuple[np.ndarray, dict]:
    """The enlarged fills (H, W, 3) with the gradations' invented places brought back to the expected colour,
    and the places that hold only 8-bit steps drawn again by their rate. colour, cover: the original's colour
    with the lines taken out and its ink share. Returns (the fills, the gradations read, with "drawn_back": the
    share of the gradations brought back for being invented, "smoothed": for holding only steps)."""
    f = np.asarray(fills, np.float32)
    H, W = f.shape[:2]
    g = grad if grad is not None else read(colour, cover)
    h, w = g["shape"]
    k = math.sqrt((W / w) * (H / h))
    exp, inside = expected(colour, g, (W, H))
    g["drawn_back"], g["smoothed"] = 0.0, 0.0
    if not inside.any():
        return f, g
    off = off_by(f, exp, k)
    allow = allowance(g, (W, H))
    wgt = np.clip((off - allow) / allow, 0, 1) * inside
    r = int(math.ceil(k))                       # an invented stroke is covered whole, then its edge softened
    wgt = cv2.dilate(wgt.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    wgt = cv2.GaussianBlur(wgt, (0, 0), max(0.5 * k, 0.5))
    soft_in = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), max(0.5 * k, 0.5))
    wgt = np.clip(wgt, 0, 1) * soft_in
    r_in = int(math.ceil(k)) + 1                # steps are evened only inside: the fringe of a shape kept out stays
    deep = cv2.erode(inside.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1,) * 2))
    smooth = only_steps(g, (W, H)) * cv2.GaussianBlur(deep.astype(np.float32), (0, 0), max(0.5 * k, 0.5))
    both = np.maximum(wgt, smooth)
    if not (both > 0.01).any():
        return f, g
    noise = (np.random.default_rng(seed).random((H, W), np.float32) - 0.5)[..., None]
    back = exp + noise
    out = f * (1 - both[..., None]) + back * both[..., None]
    g["drawn_back"] = round(float((wgt[inside] > 0.5).mean()), 4)
    g["smoothed"] = round(float((smooth[inside] > 0.5).mean()), 4)
    return out.astype(np.float32), g
