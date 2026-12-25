# 元：長編制作デスク v2.14 anime/border.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Borders drawn again at their place when a picture is enlarged (境目の描き直し, 2026-12-07, ユーザー提案
「ぼやけてるところを今の仕組みでくっきりさせる」「領域していして書き足せばいい」; first for the panel frames).

Why: split-up takes a picture apart into lines and fills (layered). Where a dark line runs along a dark area (a
panel's frame along a dark picture) the line is read as part of the dark area — a fill — and where the area
beside it turns light, as a line. The two are enlarged apart and meet half a px off: the frame shows a step,
white specks and a lost grey rim (12-07, a manga page at 2×: 67 places). Hard borders of the fills also stay
a little soft.

  1. read     a hard border of the original (the picture as it is, lines and all): the change per px is
              EDGE_HARD or more, the 3×3 around holds two colours (its darkest and lightest, CONTRAST or more
              apart, every pixel on the way between them within TWO_COLOUR), and its darkest pixel is not ink
              (the border belongs to a fill) or a fill as dark lies within 2 px (DARK_NEAR: a line along a dark
              area, read as line here and as fill there), or the place is within SEAM px of such a border (where the fill
              hands over to a line; there the two colours may be SEAM_COLOUR times farther apart, the line's
              own tint)
  2. drawn    at the new size the border is put where the original's smooth enlargement (cubic) crosses the
              middle between the two colours, and steepened to about one px of the new size; the two colours
              are those of the original (smoothly carried between pixels)
     soft     the soft borders too (12-08, ユーザー「人の目にはめちゃよくなってる　ボケてる部分が改善されてます」):
              the change per px EDGE_SOFT up to EDGE_HARD, the two colours CONTRAST_SOFT or more apart, the
              change no wider than SOFT_WIDE px of the original (soft because of the original's size, not drawn
              soft: wider ones and the gradations are left), drawn the same way
  3. checked  what is drawn again is kept only where it is as close to the original (made small again) as the
              enlargement was, or closer (MARGIN; both taken over the 3×3 around, so one border is decided
              as one and not half and half): put back only where it is better. Its edge is softened over
              half a px, so no seam shows. The soft borders are let farther (MARGIN_SOFT): made crisp they are
              by right a little off the original's softness, and the eye found them better so. The breaks (places where the enlargement made small again is much
              lighter than the original on a line or a dark area) are counted before and after
"""
from __future__ import annotations

import cv2
import numpy as np

EDGE_HARD = 12.0    # lightness (0–255) per px of the original from which a change is a hard border
CONTRAST = 60.0     # lightness between the two colours of a border, at least
TWO_COLOUR = 24.0   # RGB: every pixel of the 3×3 is within this of the way between the two colours
INK_LEAST = 0.05    # ink share from which a pixel is line
DARK_NEAR = 40.0    # lightness: a line whose darkest is within this of a dark fill 2 px away is that fill's border
SEAM = 2            # px of the original: a border this near a fill's border is drawn again too (the hand-over)
SEAM_COLOUR = 2.0   # ... its two colours may be this many times TWO_COLOUR apart (a line's own tint where it starts)
EDGE_SOFT = 4.0     # lightness per px from which, up to EDGE_HARD, a change is a soft border
CONTRAST_SOFT = 15.0  # lightness between the two colours of a soft border, at least
SOFT_WIDE = 2.5     # px of the original: a soft border's change no wider than this is drawn crisp (wider is meant)
MARGIN_SOFT = 8.0   # RGB: the same for the soft borders
STEEP = 1.0         # the border's width at the new size, in its px
MARGIN = 3.0        # RGB: what is drawn again is kept where it is no farther from the original than this more
BREAK_LIGHT = 25.0  # a break: the enlargement made small again is lighter than the original by this much ...
BREAK_DARK = 170.0  # ... where the original is darker than this (on a line or a dark area)
BREAK_LEAST = 2     # px of the original: a smaller one is not counted


def _luma(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, np.float32) @ np.float32([0.299, 0.587, 0.114])


def _windows(a: np.ndarray):
    h, w = a.shape[:2]
    pad = np.pad(a, ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    for dy in range(3):
        for dx in range(3):
            yield pad[dy:dy + h, dx:dx + w]


def read(rgb: np.ndarray, cover: np.ndarray | None = None, alpha: np.ndarray | None = None,
         soft: bool = True, keep_out: np.ndarray | None = None) -> dict:
    """The borders of a picture (h, w, 3; cover: the ink share; alpha: the picture's, see-through kept out; soft:
    the soft borders too; keep_out: places left as they are, the gradations): {"mask", "soft" (the soft ones),
    "dark", "light" (colours), "dark_l", "light_l" (lightness), "share"}."""
    o = np.asarray(rgb, np.float32)[..., :3]
    h, w = o.shape[:2]
    L = _luma(o)
    edge = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(L, cv2.CV_32F, 0, 1) / 8)
    dark_l = np.full((h, w), np.inf, np.float32)
    light_l = np.full((h, w), -np.inf, np.float32)
    dark, light = np.zeros_like(o), np.zeros_like(o)
    dark_cover = np.zeros((h, w), np.float32)
    cov = np.zeros((h, w), np.float32) if cover is None else np.asarray(cover, np.float32)
    for Lw, cw, kw in zip(_windows(L), _windows(o), _windows(cov)):
        m = Lw < dark_l
        dark_l[m], dark[m], dark_cover[m] = Lw[m], cw[m], kw[m]
        m = Lw > light_l
        light_l[m], light[m] = Lw[m], cw[m]
    way = light - dark
    way2 = (way ** 2).sum(2) + 1e-6
    off = np.zeros((h, w), np.float32)
    for cw in _windows(o):
        t = np.clip(((cw - dark) * way).sum(2) / way2, 0, 1)
        off = np.maximum(off, np.sqrt(((cw - dark - t[..., None] * way) ** 2).sum(2)))
    inside = np.ones((h, w), bool)
    if alpha is not None:
        inside = cv2.erode((np.asarray(alpha) >= 255).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fill_l = np.where(cov < INK_LEAST, L, 255.0).astype(np.float32)
    dark_fill = cv2.erode(fill_l, np.ones((5, 5), np.uint8))    # the darkest fill within 2 px
    owned = (dark_cover < INK_LEAST) | (dark_fill - dark_l <= DARK_NEAR)

    def pick(steep: np.ndarray, contrast: float) -> np.ndarray:
        border = steep & (light_l - dark_l >= contrast) & inside
        m = border & (off <= TWO_COLOUR) & owned
        if SEAM:
            near = cv2.dilate(m.astype(np.uint8), np.ones((2 * SEAM + 1, 2 * SEAM + 1), np.uint8)) > 0
            m |= near & border & (off <= SEAM_COLOUR * TWO_COLOUR)
        return m

    mask = pick(edge >= EDGE_HARD, CONTRAST)
    soft_mask = np.zeros((h, w), bool)
    if soft:
        k5 = np.ones((5, 5), np.uint8)
        wide = (cv2.dilate(L, k5) - cv2.erode(L, k5)) / np.maximum(cv2.dilate(edge, k5), 1e-3)  # px of the change
        soft_mask = pick(edge >= EDGE_SOFT, CONTRAST_SOFT) & (edge < EDGE_HARD) & (wide <= SOFT_WIDE) & ~mask
        if keep_out is not None:
            soft_mask &= ~np.asarray(keep_out, bool)
        mask = mask | soft_mask
    return {"mask": mask, "soft": soft_mask, "dark": dark, "light": light, "dark_l": dark_l, "light_l": light_l,
            "share": float(mask.mean())}


def drawn(rgb: np.ndarray, b: dict, size: tuple[int, int]) -> np.ndarray:
    """The borders drawn at the new size (H, W, 3, everywhere; use it under the mask)."""
    o = np.asarray(rgb, np.float32)[..., :3]
    k = size[0] / o.shape[1]
    up = lambda a: cv2.resize(np.ascontiguousarray(a), size, interpolation=cv2.INTER_LINEAR)
    U = cv2.resize(_luma(o), size, interpolation=cv2.INTER_CUBIC)
    lo, hi = up(b["dark_l"]), up(b["light_l"])
    t = np.clip((U - lo) / np.maximum(hi - lo, 1.0), 0, 1)
    t = np.clip((t - 0.5) * k / STEEP + 0.5, 0, 1)
    A = up(b["dark"])
    return A + t[..., None] * (up(b["light"]) - A)


def breaks(big: np.ndarray, rgb: np.ndarray) -> dict:
    """The places where the enlargement, made small again (area mean), is much lighter than the original on a
    line or a dark area — a bite out of a line or a border; told at the original's size, so the same at 2× and
    4×: {"count", "px"} (px of the original)."""
    o = np.asarray(rgb, np.float32)[..., :3]
    h, w = o.shape[:2]
    back = cv2.resize(np.asarray(big, np.float32)[..., :3], (w, h), interpolation=cv2.INTER_AREA)
    Lo = _luma(o)
    bad = (_luma(back) - Lo > BREAK_LIGHT) & (Lo < BREAK_DARK)
    n, _, st, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=8)
    a = st[1:, cv2.CC_STAT_AREA]
    a = a[a >= BREAK_LEAST]
    return {"count": int(a.size), "px": int(a.sum())}


def redraw(big: np.ndarray, rgb: np.ndarray, cover: np.ndarray | None = None,
           alpha: np.ndarray | None = None, soft: bool = True,
           keep_out: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """The enlargement (H, W, 3 or 4) with the original's (h, w, 3) borders drawn again where that is better
    (soft: the soft borders too; keep_out: left as they are). (the enlargement, {"share" read, "kept" share put
    in, "soft" share of soft borders put in, "before", "after" breaks})."""
    out = np.array(big, copy=True)
    o = np.asarray(rgb, np.float32)[..., :3]
    h, w = o.shape[:2]
    size = (out.shape[1], out.shape[0])
    rep = {"share": 0.0, "kept": 0.0, "soft": 0.0, "before": breaks(out, o)}
    if size[0] <= w:                                        # not enlarged: nothing to draw again
        rep["after"] = rep["before"]
        return out, rep
    b = read(o, cover, alpha, soft, keep_out)
    rep["share"] = round(b["share"], 4)
    if b["mask"].any():
        E = drawn(o, b, size)
        cur = out[..., :3].astype(np.float32)
        off_now = cv2.blur(np.abs(cv2.resize(cur, (w, h), interpolation=cv2.INTER_AREA) - o).max(2), (3, 3))
        off_new = cv2.blur(np.abs(cv2.resize(E, (w, h), interpolation=cv2.INTER_AREA) - o).max(2), (3, 3))
        keep = b["mask"] & (off_new <= off_now + np.where(b["soft"], MARGIN_SOFT, MARGIN))
        rep["kept"] = round(float(keep.mean()), 4)
        rep["soft"] = round(float((keep & b["soft"]).mean()), 4)
        k = size[0] / w
        wgt = cv2.resize(keep.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        wgt = np.clip(cv2.GaussianBlur(wgt, (0, 0), 0.25 * k), 0, 1)[..., None]
        out[..., :3] = np.clip(cur * (1 - wgt) + E * wgt + 0.5, 0, 255).astype(out.dtype)
    rep["after"] = breaks(out, o)
    return out, rep
