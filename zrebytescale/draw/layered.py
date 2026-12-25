# 元：長編制作デスク v2.14 anime/layered.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Enlarging a drawn picture as two layers, lines and colour (2026-11-18; the "layers" method beside drawing's
"drawn"). Nothing is numbered into parts, so no sliver of a third colour can come out; crispness comes only
from what is drawn again afterwards at the new size.

1. Lines: the dark marks (lines.strength where the colour is dark, and darker shades of the fill around them,
   as in drawing) and how much of each pixel is ink: its lightness between the fill beside the line and the
   line's ink colour.
2. Colour: the picture with the lines taken out. Under a line each pixel takes the colour of the nearest pixel
   with no ink, so the fills on either side of a line meet in its middle (the line covers that seam again).
3. The colour is enlarged smoothly (lanczos): shading and gradients stay as they are.
4. Hard colour borders drawn sharp (a cel shadow's edge, two flat colours meeting with no line): at each pixel
   the two colours a little to either side, across the border, are read from the smooth enlargement, and the
   pixel takes one or the other by where the smooth enlargement crosses half way between them. The border
   stays where it was to a fraction of a pixel and gets an edge about EDGE px wide. Only where the change is
   sharp in the original (a soft shading spreads wider and is left smooth), the two colours are far enough
   apart, and the pixel lies between those two (where three colours meet it is left smooth).
5. Lines drawn again at the new size: the ink enlarged and cut at half its own peak (drawing's step 3), in the
   ink colour, never lighter than the colour under it. A few passes make the enlargement small again and move
   the cut so each line carries the original's amount of ink (it gets thinner or thicker, stays sharp).
6. The outline (alpha) is cut the same way.

keep: a dict receives the two layers at the new size, for checking and for correcting by hand:
"colour" (H, W, 3 uint8, the colour with the borders drawn) and "lines" (H, W, 4 uint8: the ink colour, how
much is ink as alpha)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .drawing import (
    BACK,
    EDGE,
    FULL_INK,
    INK_BACK,
    INK_DARK,
    INK_SOFT,
    INK_STEP,
    LINE_LEAST,
    LINE_SMOOTH,
    PEAK_SMOOTH,
    STYLES,
    DrawingError,
    Enlarged,
    _cut,
    _luma,
    _rgba,
    _up,
    coverage,
    line_colour,
    line_style,
    outline_up,
    shade_line,
)

BORDER_DIFF = 40.0   # 0–255, largest channel: two colours at least this far apart across a border make a hard one
BORDER_SHARP = 0.6   # share of the change already made within ±BORDER_NEAR/2 px of the original: a sharp border
BORDER_MIX = 30.0    # 0–255: a pixel this far from the mix of the two colours is where three meet (left smooth)
BORDER_NEAR = 1.5    # px of the original read on either side of a border
BORDER_GAIN = 1.5    # how much steeper than the smooth enlargement a border is drawn (×k: px of the new size)
LINE_WIDE = 3.0      # px of the original from a dark mark's middle to its edge from which it is an area, not a line
AREA_DARKER = 50.0   # 0–255, brightest channel: a pixel this much darker than a dark area's colour is its line
UNMIX_MOST = 0.6     # ink share up to which a pixel's fill is worked out from it (more: from around)
UNDER_SPREAD = 1.0   # px of the original: the colours around a line are mixed over this under it
INK_FREE = 0.05   # ink share under which a pixel is all fill (its colour is known)


def thin_only(line: np.ndarray, wide: float = LINE_WIDE, rgb: np.ndarray | None = None) -> np.ndarray:
    """line (0–1) with the wide dark areas taken out (a dark red cloth, a brown strap, black hair): they are
    colour, and their edges are drawn sharp as borders. A mark is wide where its middle lies `wide` px or more
    from its edge; the whole area around such a middle goes, except (given rgb) the pixels much darker than the
    area's own colour: the black line round a dark red cloth stays a line."""
    core = line >= LINE_LEAST          # a faint dark area (a mid brown strap) counts too
    if not core.any():
        return line
    dist = ndimage.distance_transform_edt(core)
    seed = dist >= wide
    if not seed.any():
        return line
    r = int(math.ceil(wide)) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    area = cv2.dilate(seed.astype(np.uint8), disk) > 0
    if rgb is not None:
        _, (iy, ix) = ndimage.distance_transform_edt(~seed, return_indices=True)
        own = rgb.max(axis=-1)[iy, ix]                 # the brightest channel of the area's middle nearby
        area &= ~(rgb.max(axis=-1) < own - AREA_DARKER)
    return np.where(area, 0, line).astype(np.float32)


def take_apart(img: np.ndarray, lines: bool = True, wide: float = LINE_WIDE):
    """(rgb, alpha, the ink share of each pixel, the ink colour, the colour with the lines taken out, the ink line
    strength) of an RGBA picture, all at its own size. wide: thin_only's limit (a dark mark whose middle lies this
    far from its edge is an area; the line's own pieces (vecline, 12-13) pass a wider one for thick lines)."""
    from .lines import strength
    rgb = img[..., :3].astype(np.float32)
    alpha = img[..., 3].astype(np.float32) / 255
    h, w = alpha.shape
    full = strength(img) if lines else np.zeros((h, w), np.float32)
    line = full * np.clip((INK_DARK - img[..., :3].max(axis=-1).astype(np.float32)) / INK_SOFT, 0, 1)
    line = np.maximum(line, full * shade_line(img[..., :3]))
    line = thin_only(line, wide=wide, rgb=rgb)
    solid = alpha > 0.98
    c = np.zeros((h, w), np.float32)
    ink = rgb
    if lines and (line >= LINE_LEAST).any():
        clear = ~(cv2.dilate((line >= LINE_LEAST).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & solid
        ink = line_colour(rgb, line)
        c = coverage(rgb, ink, line, clear)
    known = (line < LINE_LEAST) & (c < INK_FREE) & (alpha > 0.5)
    if not known.any():
        known = alpha > 0.5
    colour = rgb
    if known.any() and not known.all():
        # a pixel partly ink gives back its fill (pixel = fill·(1−c) + ink·c) while it is mostly fill
        part = ~known & (c < UNMIX_MOST) & (line < 1) & (alpha > 0.5)
        own = np.clip((rgb - ink * c[..., None]) / np.maximum(1 - c, 1e-3)[..., None], 0, 255)
        base = np.where(part[..., None], own, rgb)
        have = known | part
        # under the line: the colours around mixed by nearness (the two sides meet in a smooth seam, not in
        # the pixels' steps); far from any, the nearest
        wgt = cv2.GaussianBlur(have.astype(np.float32), (0, 0), UNDER_SPREAD)
        mix = cv2.GaussianBlur(base * have[..., None], (0, 0), UNDER_SPREAD) / np.maximum(wgt, 1e-6)[..., None]
        _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
        near = base[iy, ix]
        mix = np.where((wgt > 0.05)[..., None], mix, near)
        colour = np.where(have[..., None], base, mix).astype(np.float32)
    return rgb, alpha, c, ink, colour, line


def _sample(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sharpen_borders(hi: np.ndarray, k: float, diff: float = BORDER_DIFF) -> tuple[np.ndarray, np.ndarray]:
    """hi (H, W, 3 float): a smoothly enlarged colour picture (k times) with its hard borders drawn sharp (4. in
    the module's text). Returns (the picture, how much of each pixel was drawn again 0–1)."""
    H, W = hi.shape[:2]
    # the direction across a border: the strongest change over all three channels (a red and a green of one
    # lightness still have a border)
    soft = cv2.GaussianBlur(hi, (0, 0), max(0.5, 0.5 * k))
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jxy, jyy = (gx * gx).sum(-1), (gx * gy).sum(-1), (gy * gy).sum(-1)
    del gx, gy, soft
    s = max(0.5, 0.5 * k)
    jxx, jxy, jyy = (cv2.GaussianBlur(j, (0, 0), s) for j in (jxx, jxy, jyy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    del jxx, jxy, jyy
    nx, ny = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)
    del theta
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    def across(d):
        return (_sample(hi, xs + nx * d, ys + ny * d), _sample(hi, xs - nx * d, ys - ny * d))      # noqa: F821  （下の del は、使い終わった後）

    a, b = across(BORDER_NEAR * k)
    an, bn = across(0.5 * BORDER_NEAR * k)
    del xs, ys, nx, ny
    ab = a - b
    far = np.abs(ab).max(-1)
    near = np.abs(an - bn).max(-1)
    del an, bn
    t = ((hi - b) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-6)
    t = np.clip(t, 0, 1)
    off = np.abs(hi - (b + ab * t[..., None])).max(-1)
    sharp = near / np.maximum(far, 1e-6)
    wgt = (np.clip((far - diff) / 20, 0, 1) * np.clip((sharp - BORDER_SHARP) / 0.15, 0, 1)
           * np.clip((BORDER_MIX - off) / 10, 0, 1)).astype(np.float32)
    ts = np.clip((t - 0.5) * BORDER_GAIN * k / EDGE + 0.5, 0, 1)
    drawn = b + ab * ts[..., None]
    out = hi * (1 - wgt[..., None]) + drawn * wgt[..., None]
    return out.astype(np.float32), wgt


@dataclass
class LayerAnalysis:
    """The two layers of a picture at its own size (take_apart), read once and drawn at any size and with
    any line style (render_layers). level: the lines' cut the last render ended with (None: fresh)."""
    rgb: np.ndarray          # (h, w, 3) float straight colour
    alpha: np.ndarray        # (h, w) 0–1
    cover: np.ndarray        # how much of each pixel is ink
    ink: np.ndarray          # the ink colour
    colour: np.ndarray       # the colour with the lines taken out
    style: str = "cel"
    level: np.ndarray | None = None
    line: np.ndarray | None = None   # the ink line strength the ink colour was found from (kept small: the ink
                                     # colour is found again from it, drawing.save_analysis)


def analyze_layers(img: np.ndarray, lines: bool = True, style: str = "cel") -> LayerAnalysis:
    """The reading half of enlarge_layers (1. and 2. in the module's text)."""
    if style not in STYLES:
        raise DrawingError(f"style は {' / '.join(STYLES)} のどれかにしてください")
    rgb, alpha, c, ink, colour, line = take_apart(_rgba(img), lines)
    return LayerAnalysis(rgb, alpha, c, ink, colour, style, line=line)


def render_layers(ana: LayerAnalysis, size: tuple[int, int], back: int = BACK, borders: bool | None = None,
                  thick: float = 0.0, ink: float = 1.0, keep: dict | None = None,
                  started: float | None = None) -> Enlarged:
    """The drawing half of enlarge_layers: the layers drawn at size (W, H) (3. to 6. in the module's text).
    thick, ink: the lines' style (drawing.line_style: px of the new size wider or narrower; lighter or darker),
    applied after the lines are fitted to the original's amount of ink."""
    if started is None:
        started = time.monotonic()
    rgb, alpha, c, ink_col, colour = ana.rgb, ana.alpha, ana.cover, ana.ink, ana.colour
    h, w = alpha.shape
    W, H = size
    kx, ky = W / w, H / h
    if borders is None:
        borders = ana.style == "cel"
    lo, hi_ = colour.reshape(-1, 3).min(0), colour.reshape(-1, 3).max(0)
    col = np.clip(cv2.resize(colour, (W, H), interpolation=cv2.INTER_LANCZOS4), lo, hi_).astype(np.float32)
    share = 0.0
    if borders:
        col, wgt = sharpen_borders(col, min(kx, ky))
        share = float((wgt > 0.5).mean())
    # the outline
    a_hi = outline_up(alpha, (W, H))
    # the lines, drawn again at the new size
    inked = bool(c.any())
    cov = np.zeros((H, W), np.float32)
    lc = col
    out = col
    if inked:
        c = cv2.GaussianBlur(c, (0, 0), LINE_SMOOTH) if LINE_SMOOTH > 0 else c
        peak = np.maximum(cv2.GaussianBlur(ndimage.maximum_filter(c, size=3), (0, 0), PEAK_SMOOTH), c)
        peak_hi = _up(peak, (W, H), cv2.INTER_LINEAR)
        c_hi = _up(c, (W, H))
        denom = np.maximum(peak_hi, FULL_INK)
        fade = np.clip(peak_hi / FULL_INK, 0, 1) * (peak_hi >= LINE_LEAST)
        del peak_hi
        lc = _up(ink_col, (W, H), cv2.INTER_LINEAR)
        lighter = np.clip((_luma(col) - _luma(lc)) / INK_STEP, 0, 1)   # a line is darker than what it lies on
        step = np.maximum(_luma(colour) - _luma(ink_col), INK_STEP)
        at_lines = cv2.dilate((peak >= LINE_LEAST).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        level = ana.level.astype(np.float32) if ana.level is not None else np.full((h, w), 0.5, np.float32)
        src_pm = rgb * alpha[..., None]

        def drawn():
            cv_ = _cut(c_hi, denom, kx, ky, _up(level, (W, H), cv2.INTER_LINEAR)) * fade * lighter
            return col * (1 - cv_[..., None]) + lc * cv_[..., None], cv_

        out, cov = drawn()
        for _ in range(back):
            down = cv2.resize(out * a_hi[..., None], (w, h), interpolation=cv2.INTER_AREA)
            err = src_pm - down
            # darker than the original (err > 0): the line is too wide there, so it is cut higher (thinner)
            level = np.clip(level + INK_BACK * _luma(err) / step * at_lines, 0.15, 0.85).astype(np.float32)
            out, cov = drawn()
        ana.level = level
        if thick or ink != 1.0:
            cov, lc = line_style(cov, lc, thick, ink)
            out = col * (1 - cov[..., None]) + lc * cov[..., None]
    if keep is not None:
        keep["border_share"] = share
        keep["colour"] = np.clip(col + 0.5, 0, 255).astype(np.uint8)
        keep["lines"] = np.dstack([np.clip(lc + 0.5, 0, 255), np.clip(cov * a_hi * 255 + 0.5, 0, 255)]).astype(np.uint8)
    picture = np.dstack([np.clip(out + 0.5, 0, 255), np.clip(a_hi * 255 + 0.5, 0, 255)]).astype(np.uint8)
    o = picture.astype(np.float32)
    down = cv2.resize(o[..., :3] * (o[..., 3:4] / 255), (w, h), interpolation=cv2.INTER_AREA)
    fig = alpha > 0
    src_pm = rgb * alpha[..., None]
    mse = float(((down - src_pm)[fig] ** 2).mean()) if fig.any() else 0.0
    psnr = 99.0 if mse <= 1e-9 else 10 * math.log10(255 ** 2 / mse)
    return Enlarged(picture, 0, round(psnr, 2), round(time.monotonic() - started, 1), 0.0, None)


def enlarge_layers(img: np.ndarray, scale: float = 2.0, back: int = BACK, size: tuple[int, int] | None = None,
                   lines: bool = True, style: str = "cel", borders: bool | None = None,
                   keep: dict | None = None, thick: float = 0.0, ink: float = 1.0) -> Enlarged:
    """The picture (RGB or RGBA) enlarged scale times (or to size (W, H)) as a colour layer enlarged smoothly
    with its hard borders and its lines drawn again sharp (see the module's text; analyze_layers, then
    render_layers). borders: draw the hard colour borders sharp (None: for style "cel"; a painted picture,
    "paint", keeps its colour changes as they are). thick, ink: the lines' style (drawing.line_style)."""
    if style not in STYLES:
        raise DrawingError(f"style は {' / '.join(STYLES)} のどれかにしてください")
    started = time.monotonic()
    img = _rgba(img)
    h, w = img.shape[:2]
    if size is None:
        if not 1 < scale <= 8:
            raise DrawingError("拡大は 1 倍より大きく 8 倍までにしてください")
        size = (int(round(w * scale)), int(round(h * scale)))
    ana = analyze_layers(img, lines, style)
    return render_layers(ana, size, back=back, borders=borders, thick=thick, ink=ink, keep=keep, started=started)
