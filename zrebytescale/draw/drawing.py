# 元：長編制作デスク v2.14 anime/drawing.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Enlarging a drawn picture without AI: the picture is taken apart into what it is drawn from and drawn again
at the new size, so nothing new is invented and nothing goes soft.

1. Parts: the picture is numbered into parts: the ranges its lines, its outline, the rough lines and the
   paint of parts.png close, split again at sharp colour steps (style "cel"; a painted picture, "paint",
   splits only at very strong ones). Small parts stay their own (an eyelet, a highlight in an eye). Every
   part's border is a signed distance (negative inside); the distances are smoothed a little (the staircase
   of the pixels goes, a real corner rounds by about a pixel of the original) and enlarged, and each new
   pixel belongs to the part it is deepest inside. Along a border the two parts share the pixel by how far
   it lies on either side: a clean, anti-aliased edge at the new size.
2. Colour inside a part comes only from that part's own pixels, and not from pixels with ink in them or on
   a hard colour step (each part's colours spread outward past its border before enlarging): shading and
   gradients stay, no colour runs across a border.
3. Lines (dark marks: lines.strength, only where the colour is dark): how much of each pixel is ink comes
   from its lightness between the fill beside the line and the line's ink (an anti-aliased edge pixel is
   partly ink). That is enlarged and cut at one level (a faint line at half its own peak), so a line keeps
   its width and middle to a fraction of a pixel and gets a sharp edge at the new size.
4. The outline (the picture's alpha) is cut the same way.
5. Put back: the enlargement is made small again and compared with the original; inside the parts the
   colour is put right, along the lines the cut level moves so the line carries the original's amount of
   ink (its edge moves in or out and stays sharp). A few passes.

6. Lines lighter than their fill are not drawn: the ink colour is guessed from the dark marks, and beside a
   light mark (a pale strap's edge) it can come out lighter than the fill under it, a light streak along the
   line; a line is only ever darker than what it lies on.
7. Slivers mended: a few pixels beside a line, where line and fill were mixed, can become a part of their
   own and come out as a thin streak of neither colour. Small patches (up to SLIVER_AREA px of the original)
   that are far from the smooth enlargement's colour and not ink (or ink that came out lighter than it: a
   neighbour's colour run into the line) are painted with the colour of what is
   around them that is nearest to the smooth enlargement there, when that brings them nearer to it; a few
   passes. What is still left is filled from its surroundings smoothly (a gradient: each pixel the mean of
   its neighbours, the ink left out), again only when that brings it nearer and only where what is round
   it is about one colour (across an edge a gradient would draw a grey fringe; the edge is kept).

What is not in the picture is not made: a strand of hair never drawn stays a smooth area."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

SHAPE_SMOOTH = 0.8   # px of the original: the parts' borders are smoothed this much before enlarging
LINE_SMOOTH = 0.5    # px of the original: the lines' darkness is smoothed this much (unsmoothed pixel steps)
LINE_LEAST = 0.15    # line strength under which a mark is not drawn as a line
INK_DARK = 190.0     # brightest channel (0–255) of a line's darkest pixel from which a mark is no ink at all
INK_SOFT = 80.0      # ... and over how much darker it becomes fully ink
FULL_INK = 0.8      # a line whose most covered pixel is this much ink is drawn in full ink
INK_STEP = 25.0     # least lightness step from fill to ink (a faint line on a dark fill is not made strong)
PEAK_SMOOTH = 1.5    # px of the original: a line's peak strength is evened out along it over this
INK_BACK = 0.5       # how far a line's edge moves per pass to give back the original's amount of ink
INK_SPREAD = 1.2     # px of the original: a line's colour is evened out along it over this
EDGE = 1.0           # px of the new size over which a line's or the outline's edge goes from off to on
BACK = 3             # times the enlargement is made small, compared and put right
PART_LEAST = 4       # px: a closed range this small is a speck and goes to the part beside it
FILL_NEAR = 2.0      # px: colour filled in this close to where it is known is the nearest known colour
HARD_STEP = 150.0    # summed Lab gradient from which a colour step is a hard (cel) edge, drawn sharp
PAINT_STEP = 300.0   # ... from which a colour step splits parts in a painted picture
MARGIN = 4           # px of the original around each part when its border is enlarged
BUSY_PART = 60       # px of the original: a part smaller than this is a fleck of detail, not a shape
BUSY_SHARE = 0.32    # share of flecks around a pixel (over BUSY_SIZE) from which it is drawn smooth instead
BRUSH = (3.0, 15.0)  # lightness step per px (0–255) that counts as soft brushwork, not flat and not an edge
BUSY_SIZE = 15       # px of the original: the window the share is counted in


class DrawingError(ValueError):
    pass


SLIVER_DIFF = 60.0   # 0–255, largest channel: a patch this far from the smooth enlargement is a sliver
SLIVER_AREA = 8      # px of the original: patches up to this size are mended (bigger ones are real shapes)
SLIVER_PASSES = 3    # rounds of painting from the surroundings before the gradient
GRADIENT_STEPS = 200  # rounds of averaging that fill what is left
MIX_TOL = 30.0       # 0–255: a patch within this of a mix of two colours round it is an edge's anti-aliasing
FLAT_VAR = 100.0    # (0–255)²: a pixel whose 3×3 varies less than this is flat (a colour to paint with)
RING_EVEN = 20.0    # 0–255: what is round a patch must be this even (one colour) for the gradient to fill it
LIGHTER = 20.0       # 0–255 lightness: ink this much lighter than the smooth enlargement is mended too


@dataclass
class Enlarged:
    picture: np.ndarray      # (H, W, 4) uint8 straight colour
    parts: int
    psnr: float              # made small again against the original (dB, RGB inside the figure)
    seconds: float
    smooth_share: float = 0.0   # share of the picture enlarged smooth (busy detail), not drawn again
    mend: dict | None = None    # slivers: found, mended (painted from around), filled (gradient), left


def _rgba(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.dstack([img] * 3)
    if img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    return np.ascontiguousarray(img)


def _grid(x0, y0, x1, y1, kx, ky, ox=0.0, oy=0.0):
    """Coordinates in the original (less the crop's corner ox, oy) of the new pixels x0..x1, y0..y1."""
    xs = ((np.arange(x0, x1, dtype=np.float32) + 0.5) / kx - 0.5) - ox
    ys = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / ky - 0.5) - oy
    return np.meshgrid(xs, ys)


def _up(a: np.ndarray, size, interp=cv2.INTER_CUBIC) -> np.ndarray:
    W, H = size
    gx, gy = _grid(0, 0, W, H, W / a.shape[1], H / a.shape[0])
    return cv2.remap(a.astype(np.float32), gx, gy, interp, borderMode=cv2.BORDER_REPLICATE)


def _boxes(ids: np.ndarray):
    """{number: (y0, y1, x0, x1)} of every number in ids (0 and up)."""
    out = {}
    for lab, sl in enumerate(ndimage.find_objects(ids + 1)):   # label lab + 1 is number lab
        if sl is not None:
            out[lab] = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
    return out


def _spread(values: np.ndarray, source: np.ndarray) -> np.ndarray:
    """values with every pixel outside `source` given the value of the nearest source pixel."""
    if source.all() or not source.any():
        return values
    _, (iy, ix) = ndimage.distance_transform_edt(~source, return_indices=True)
    return values[iy, ix]


def _fill_in(values: np.ndarray, source: np.ndarray) -> np.ndarray:
    """values kept on the `source` pixels and filled in smoothly elsewhere (each pixel takes the source
    colours around it, from nearer to farther: averaged at halving sizes and brought back up), so a filled
    stretch has no hard seams where two source pixels meet."""
    if source.all() or not source.any():
        return values
    v = values.astype(np.float32)
    w = source.astype(np.float32)
    levels = []
    while True:
        levels.append((v * w[..., None] if v.ndim == 3 else v * w, w))
        if (w > 0).all() or min(w.shape) <= 2:
            break
        size = (max(1, (w.shape[1] + 1) // 2), max(1, (w.shape[0] + 1) // 2))
        vw, w = cv2.resize(levels[-1][0], size, interpolation=cv2.INTER_AREA), cv2.resize(w, size, interpolation=cv2.INTER_AREA)
        v = vw / np.maximum(w, 1e-6)[..., None] if vw.ndim == 3 else vw / np.maximum(w, 1e-6)
    vw, w = levels[-1]
    col = vw / np.maximum(w, 1e-6)[..., None] if vw.ndim == 3 else vw / np.maximum(w, 1e-6)
    for vw, w in reversed(levels[:-1]):
        up = cv2.resize(col, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
        own = vw / np.maximum(w, 1e-6)[..., None] if vw.ndim == 3 else vw / np.maximum(w, 1e-6)
        a = np.clip(w, 0, 1)
        a = a[..., None] if vw.ndim == 3 else a
        col = a * own + (1 - a) * up
    # next to the source the nearest source pixel's own colour (an edge stays crisp), farther the smooth fill
    dist, (iy, ix) = ndimage.distance_transform_edt(~source, return_indices=True)
    near = values[iy, ix].astype(np.float32)
    a = np.clip((dist - FILL_NEAR) / FILL_NEAR, 0, 1).astype(np.float32)
    a = a[..., None] if values.ndim == 3 else a
    return near * (1 - a) + col.astype(np.float32) * a


def enlarge_parts(rgb: np.ndarray, ids: np.ndarray, source: np.ndarray, size: tuple[int, int],
                  smooth: float = SHAPE_SMOOTH, solid: np.ndarray | None = None):
    """rgb (h, w, 3 float, straight colour) enlarged to size (W, H) part by part: ids numbers every pixel
    (0 and up), colour is taken from the `source` pixels of each part (its `solid` pixels when it has none:
    a part that is all line, a lock of black hair; all of its pixels when it has neither).
    Returns (rgb at the new size, the part of each new pixel, how sure: 1 inside a part, 0.5 on a border)."""
    h, w = ids.shape
    W, H = size
    kx, ky = W / w, H / h
    best_d = np.full((H, W), 1e4, np.float32)
    best_l = np.full((H, W), -1, np.int32)
    sec_d = np.full((H, W), 1e4, np.float32)
    sec_l = np.full((H, W), -1, np.int32)
    boxes = _boxes(ids)
    m = MARGIN + int(math.ceil(2 * smooth))

    def crop(box):
        y0, y1, x0, x1 = box
        y0, x0, y1, x1 = max(0, y0 - m), max(0, x0 - m), min(h, y1 + m), min(w, x1 + m)
        X0, Y0 = int(math.floor(x0 * kx)), int(math.floor(y0 * ky))
        X1, Y1 = min(W, int(math.ceil(x1 * kx))), min(H, int(math.ceil(y1 * ky)))
        return y0, y1, x0, x1, Y0, Y1, X0, X1

    for lab, box in boxes.items():
        y0, y1, x0, x1, Y0, Y1, X0, X1 = crop(box)
        mask = ids[y0:y1, x0:x1] == lab
        out = ndimage.distance_transform_edt(~mask)
        inn = ndimage.distance_transform_edt(mask)
        d = (out - inn + np.where(mask, 0.5, -0.5)).astype(np.float32)
        if smooth > 0:
            d = cv2.GaussianBlur(d, (0, 0), smooth, borderType=cv2.BORDER_REPLICATE)
        gx, gy = _grid(X0, Y0, X1, Y1, kx, ky, x0, y0)
        dh = cv2.remap(d, gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        bd, bl = best_d[Y0:Y1, X0:X1], best_l[Y0:Y1, X0:X1]
        sd, sl = sec_d[Y0:Y1, X0:X1], sec_l[Y0:Y1, X0:X1]
        first = dh < bd
        second = ~first & (dh < sd)
        sd[first], sl[first] = bd[first], bl[first]
        bd[first], bl[first] = dh[first], lab
        sd[second], sl[second] = dh[second], lab
    # how much of a pixel is its own part's: half on the border, all of it a pixel inside
    sure = np.clip(0.5 + 0.5 * (sec_d - best_d) * min(kx, ky) / EDGE, 0, 1).astype(np.float32)
    del best_d, sec_d
    band = sure < 1
    where = np.full((H, W), -1, np.int32)
    where[band] = np.arange(int(band.sum()))
    own = np.zeros((H, W, 3), np.float32)
    other = np.zeros((int(band.sum()), 3), np.float32)
    rgb = rgb.astype(np.float32)
    if solid is None:
        solid = np.ones(ids.shape, bool)
    for lab, box in boxes.items():
        y0, y1, x0, x1, Y0, Y1, X0, X1 = crop(box)
        bl, sl = best_l[Y0:Y1, X0:X1], sec_l[Y0:Y1, X0:X1]
        a, b = bl == lab, (sl == lab) & band[Y0:Y1, X0:X1]
        if not (a.any() or b.any()):
            continue
        mask = ids[y0:y1, x0:x1] == lab
        src = mask & source[y0:y1, x0:x1]
        if not src.any():
            src = mask & solid[y0:y1, x0:x1]
        if not src.any():
            src = mask
        # the part's colours spread outward, so the enlargement inside it sees only its own colours
        spread = _fill_in(rgb[y0:y1, x0:x1], src)
        gx, gy = _grid(X0, Y0, X1, Y1, kx, ky, x0, y0)
        col = cv2.remap(spread, gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        lo, hi = spread[src].min(axis=0), spread[src].max(axis=0)
        col = np.clip(col, lo, hi)                       # no ringing past the part's own colours
        own[Y0:Y1, X0:X1][a] = col[a]
        other[where[Y0:Y1, X0:X1][b]] = col[b]
    s = sure[band][:, None]
    own[band] = s * own[band] + (1 - s) * other
    return own, best_l, sure


def _cut(v_hi: np.ndarray, peak_hi: np.ndarray, kx: float, ky: float, level=0.5) -> np.ndarray:
    """An enlarged soft mark cut at `level` (a share of its own peak; half by default), with an edge EDGE px
    wide."""
    gain = min(kx, ky) / EDGE
    rel = v_hi / np.maximum(peak_hi, 1e-3)
    return np.clip((rel - level) * gain + 0.5, 0, 1).astype(np.float32)


def veil_of(alpha: np.ndarray) -> np.ndarray:
    """Where the picture is thin over a breadth (a veil, a shadow, what a cut left behind), not the soft edge of something solid: the
    half-clear pixels that are no border between solid and clear, where they lie three px wide or more (a thin strand is no veil)."""
    mid = (alpha > 0.04) & (alpha < 0.96)
    if not mid.any():
        return mid
    near = np.ones((5, 5), np.uint8)
    edge = (cv2.dilate((alpha >= 0.96).astype(np.uint8), near) & cv2.dilate((alpha <= 0.04).astype(np.uint8), near)) > 0
    wide = cv2.morphologyEx((mid & ~edge).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mid & (cv2.dilate(wide, np.ones((3, 3), np.uint8)) > 0)


def outline_up(alpha: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The outline enlarged: an edge cut sharp at half, a veil at its own thinness (2026-12-20: cut at half too, what was 0.6 became 0.8 and
    the half-clear scraps between strands came out solid)."""
    W, H = size
    h, w = alpha.shape
    if not (alpha < 1).any():
        return np.ones((H, W), np.float32)
    hi = _cut(_up(cv2.GaussianBlur(alpha, (0, 0), LINE_SMOOTH), (W, H)), np.ones((H, W), np.float32), W / w, H / h)
    veil = veil_of(alpha)
    if veil.any():
        share = np.clip(_up(veil.astype(np.float32), (W, H), cv2.INTER_LINEAR), 0, 1)
        hi = (hi * (1 - share) + np.clip(_up(alpha, (W, H), cv2.INTER_LINEAR), 0, 1) * share).astype(np.float32)
    return np.where(_up(ndimage.maximum_filter(alpha, 3), (W, H), cv2.INTER_LINEAR) > 0.02, hi, 0)


def line_colour(rgb: np.ndarray, line: np.ndarray, sigma: float = INK_SPREAD) -> np.ndarray:
    """The ink colour of the lines, even along each line: nearby pixels averaged with their line strength
    raised high (the middle of a line counts, its soft edge mixed with the fill hardly does)."""
    wgt = np.where(line >= LINE_LEAST, line, 0).astype(np.float32) ** 4
    num = cv2.GaussianBlur(rgb * wgt[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(wgt, (0, 0), sigma)
    col = num / np.maximum(den, 1e-6)[..., None]
    has = den > 1e-4
    return _fill_in(np.where(has[..., None], col, rgb), has)


def numbered(img: np.ndarray, guides, line: np.ndarray, least: int = PART_LEAST, steps: bool = True):
    """Every pixel numbered by part (0 and up): the ranges the lines, the outline, the rough lines and the
    paint of parts.png close (parts.part_ids), split again where the colour changes sharply (a cel shadow's
    edge, two flat colours meeting with no line between). Unlike the in-betweens' parts, small ranges stay
    their own (an eyelet, a highlight in an eye); only specks under `least` px and the walls go to the part
    beside. steps=False (a painted picture): only a very strong colour change (hair against a green
    backing) splits parts; its soft painted changes would turn into ragged edges. Returns (the numbers,
    the hard colour steps' soft pixels)."""
    from .palette import to_lab
    from .parts import COLOUR_EDGE, part_ids
    raw = part_ids(img, guides, line=line)
    if not (raw > 0).any():
        return np.zeros(raw.shape, np.int32), np.zeros(raw.shape, bool)
    lab = to_lab(np.ascontiguousarray(img[..., :3])).astype(np.float32)
    g = sum(np.hypot(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3))
            for c in range(3))
    # the walls of the colour changes: the middle line of each soft step (thinned), so a step is cut once
    from .lines import thin
    edge = COLOUR_EDGE if steps else PAINT_STEP
    band = (g > edge) & (g > 0.5 * ndimage.maximum_filter(g, size=5))
    ridge = thin(np.pad(band, 2, mode="edge"))[2:-2, 2:-2]      # padded: thinning eats a step's ends at the border
    n, split = cv2.connectedComponents(((raw > 0) & ~ridge).astype(np.uint8), connectivity=4)
    counts = np.bincount(split.ravel())
    keep = (split > 0) & (counts[split] >= least)
    # the soft step is left out of the parts' colours only where it is a sharp change (a cel edge); a
    # painted, soft change keeps its colours
    hard = band & (g > max(HARD_STEP, edge))
    return _spread(np.where(keep, split, 0), keep).astype(np.int32), hard


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def coverage(rgb: np.ndarray, ink: np.ndarray, line: np.ndarray, source: np.ndarray) -> np.ndarray:
    """How much of each pixel is covered by ink (0–1): where its lightness lies between the fill next to it
    and the line's ink (an anti-aliased edge pixel is partly covered). Only near ink lines."""
    lp, li = _luma(rgb), _luma(ink)
    lf = _luma(_fill_in(rgb, source))
    c = np.clip((lf - lp) / np.maximum(lf - li, INK_STEP), 0, 1)
    near = cv2.dilate((line >= LINE_LEAST).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return (c * near).astype(np.float32)


STYLES = ("cel", "paint")


SHADE_HUE = 8.0      # degrees: a line this close in hue to the fill beside it counts as its darker shade
SHADE_DARK = 0.72    # ... when its brightness is under this share of the fill's
SHADE_SAT = 60       # (0–255) both saturated at least this much (a grey has no hue to compare)


def shade_line(rgb: np.ndarray) -> np.ndarray:
    """0–1: how much each pixel is a darker shade of the brightest colour around it (same hue)."""
    u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    v = hsv[..., 2]
    k = np.ones((5, 5), np.uint8)
    brightest = cv2.dilate(v, k)
    # the hue of the brightest pixel around: the colour of the pixel where the brightness peaks nearby
    near = cv2.dilate(u8, k)
    hn = cv2.cvtColor(near, cv2.COLOR_RGB2HSV).astype(np.float32)
    dh = np.abs(hsv[..., 0] - hn[..., 0])
    dh = np.minimum(dh, 180 - dh) * 2                    # OpenCV hue is 0–180
    same = (dh <= SHADE_HUE) & (hsv[..., 1] >= SHADE_SAT) & (hn[..., 1] >= SHADE_SAT)
    dark = np.clip((SHADE_DARK - v / np.maximum(brightest, 1)) / 0.15, 0, 1)
    return (same * dark).astype(np.float32)


def _gradient(patch: np.ndarray, blob: np.ndarray, known: np.ndarray, steps: int = GRADIENT_STEPS) -> np.ndarray:
    """patch (h, w, 3) with blob filled smoothly from the known pixels around it (each blob pixel the mean
    of its blob and known neighbours, repeated): colours run from one side to the other."""
    out = patch.copy()
    use = (blob | known).astype(np.float32)
    ring = known & cv2.dilate(blob.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out[blob] = patch[ring].mean(axis=0) if ring.any() else patch[blob].mean(axis=0)
    k = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)
    weight = cv2.filter2D(use, -1, k, borderType=cv2.BORDER_CONSTANT)
    for _ in range(steps):
        total = cv2.filter2D(out * use[..., None], -1, k, borderType=cv2.BORDER_CONSTANT)
        mean = total / np.maximum(weight, 1e-6)[..., None]
        out[blob] = mean[blob]
    return out


def _off_mix(px: np.ndarray, palette: np.ndarray, most: int = 24) -> np.ndarray:
    """(n,) how far each colour of px is from any mix of two colours of the palette (0–255)."""
    if len(palette) > most:
        palette = palette[np.linspace(0, len(palette) - 1, most).astype(int)]
    a = palette[:, None, :]
    b = palette[None, :, :]
    ab = (b - a)[None]                                          # (1, m, m, 3)
    ap = px[:, None, None, :] - a[None]                         # (n, m, 1, 3)
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-6), 0, 1)
    d = np.linalg.norm(ap - t[..., None] * ab, axis=-1)         # (n, m, m)
    return d.reshape(len(px), -1).min(axis=1)


def mend_slivers(out: np.ndarray, ref: np.ndarray, ink: np.ndarray, inside: np.ndarray, k: float,
                 passes: int = SLIVER_PASSES) -> tuple[np.ndarray, dict]:
    """out (H, W, 3 float) with its slivers put right (see 7. in the module's text). ref: the smooth
    enlargement; ink: how much of each pixel is line; inside: where the picture is drawn (not the soft
    outline, not the busy parts enlarged smooth). Returns the picture and the counts."""
    out = out.copy()
    most = SLIVER_AREA * k * k
    stats = {"found": 0, "mended": 0, "filled": 0, "left": 0}
    # not ink; or ink that came out lighter than the smooth enlargement (a sharper line is darker, never
    # lighter: lighter there is a neighbour's colour run in)
    lighter = _luma(out) > _luma(ref) + LIGHTER
    free = ((ink < 0.05) | lighter) & inside
    tried: set = set()
    left = []
    for p in range(passes):
        bad = (np.abs(out - ref).max(axis=-1) > SLIVER_DIFF) & free
        # colours to paint with come from flat places only (not the half-mixed pixels of an edge, which
        # would put a grey fringe on it)
        mean = cv2.boxFilter(out, -1, (3, 3))
        flat = (cv2.boxFilter(out * out, -1, (3, 3)) - mean * mean).max(axis=-1) < FLAT_VAR
        n, lab, st, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=8)
        small = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] <= most]
        if p == 0:
            stats["found"] = len(small)
        left, changed = [], 0
        for i in small:
            x, y, w, h = (int(v) for v in st[i, :4])
            x0, y0, x1, y1 = max(0, x - 3), max(0, y - 3), min(out.shape[1], x + w + 3), min(out.shape[0], y + h + 3)
            blob = lab[y0:y1, x0:x1] == i
            around = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~blob \
                & free[y0:y1, x0:x1] & ~bad[y0:y1, x0:x1] & flat[y0:y1, x0:x1]
            o, r = out[y0:y1, x0:x1], ref[y0:y1, x0:x1]
            key = (x0, y0, x1, y1)
            # the half-mixed pixels of an edge (anti-aliasing) lie between two colours round them: they are
            # kept, or the edge would turn into steps. A sliver is a colour of neither.
            ring5 = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~blob
            palette = o[ring5 & flat[y0:y1, x0:x1]]
            if len(palette) and np.median(_off_mix(o[blob], palette)) < MIX_TOL:
                continue
            if around.sum() < 2:
                left.append((x0, y0, x1, y1, blob))
                continue
            target = r[blob].mean(axis=0)
            colours = o[around]
            pick = colours[np.argmin(np.abs(colours - target).max(axis=1))]
            if np.abs(pick - r[blob]).mean() < np.abs(o[blob] - r[blob]).mean():
                o[blob] = pick
                changed += 1
                if key not in tried:
                    stats["mended"] += 1
                    tried.add(key)
            else:
                left.append((x0, y0, x1, y1, blob))
        if not changed:
            break
    for x0, y0, x1, y1, blob in left:
        o, r = out[y0:y1, x0:x1], ref[y0:y1, x0:x1]
        known = free[y0:y1, x0:x1] & ~blob
        ring = known & cv2.dilate(blob.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # only between colours that are nearly one: across an edge (black hair against skin) a gradient
        # would put a grey fringe on it, so the edge is kept as drawn
        if not ring.any() or o[ring].std(axis=0).max() > RING_EVEN:
            stats["left"] += 1
            continue
        g = _gradient(o, blob, known)
        if np.abs(g[blob] - r[blob]).mean() < np.abs(o[blob] - r[blob]).mean():
            o[blob] = g[blob]
            stats["filled"] += 1
        else:
            stats["left"] += 1
    return out, stats


THICK_MOST = 8.0     # px of the new size: how far a line can be made wider or narrower


def line_style(cov: np.ndarray, lc: np.ndarray, thick: float = 0.0, ink: float = 1.0):
    """The lines' style at the new size, after they were fitted to the original: thick px wider (negative:
    narrower; whole px, up to THICK_MOST), ink under 1 lighter (less of the line over what is under it), over 1
    darker (the ink colour darkened). Returns (how much is ink, the ink colour)."""
    if abs(thick) > THICK_MOST:
        raise DrawingError(f"線の太さは ±{THICK_MOST:g} px までにしてください")
    if ink <= 0 or ink > 4:
        raise DrawingError("線の濃さは 0 より大きく 4 までにしてください")
    r = int(round(abs(thick)))
    if r:
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        cov = cv2.dilate(cov, disk) if thick > 0 else cv2.erode(cov, disk)
    if ink < 1:
        cov = cov * ink
    elif ink > 1:
        lc = lc / ink
    return cov.astype(np.float32), lc


ANALYSIS_VERSION = "drawing-analysis-2026-11-22.2"   # .2: kept small (what the picture gives is found again)


def save_analysis(ana, path, source: np.ndarray | None = None, settings: str = "") -> None:
    """An analysis (Analysis, or layered.LayerAnalysis) kept as .npz, with what it was read from (the picture's
    hash, its size, the version, the settings it was read with), so it is used again only for the same.
    Kept small without changing a bit of it: with the picture given, what the picture itself gives (the picture,
    its colour and alpha) is not kept; the ink colour is found again from the line strength (line_colour, the same
    sum); the colour with the lines taken out keeps only the pixels that differ from the picture's."""
    import hashlib
    from dataclasses import fields
    img = _rgba(source) if source is not None else None
    data = {}
    for f in fields(ana):
        v = getattr(ana, f.name)
        if v is None:
            continue
        data[f.name] = np.asarray(v)
    if img is not None:
        rgb = img[..., :3].astype(np.float32)
        slim = []
        for name in ("img", "rgb", "alpha"):
            if name in data:
                del data[name]
                slim.append(name)
        if "ink" in data and "line" in data and np.array_equal(data["ink"], _ink_from(rgb, data["line"])):
            del data["ink"]
            slim.append("ink")
        if type(ana).__name__ == "LayerAnalysis" and "colour" in data and data["colour"].shape == rgb.shape:
            same = (data["colour"] == rgb).all(axis=-1)
            data["colour"] = np.where(same[..., None], np.float32(0), data["colour"]).astype(np.float32)
            data["colour_same"] = np.packbits(same)
            slim.append("colour")
        data["_slim"] = np.frombuffer(",".join(slim).encode(), np.uint8)
    meta = {"kind": type(ana).__name__, "version": ANALYSIS_VERSION,
            "hash": hashlib.sha256(img.tobytes()).hexdigest() if img is not None else "",
            "shape": list(img.shape) if img is not None else [], "settings": settings}
    import json
    data["_meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez_compressed(path, **data)


def load_analysis(path, source: np.ndarray | None = None, settings: str = ""):
    """The analysis kept by save_analysis, or None when it was read from another picture or another version
    (it is then read again, never used for the wrong picture)."""
    import hashlib
    import json
    from dataclasses import fields
    with np.load(path, allow_pickle=False) as zf:          # closed again (Windows keeps an open file locked)
        z = {k: zf[k] for k in zf.files}
    meta = json.loads(bytes(z["_meta"]).decode())
    if meta.get("version") != ANALYSIS_VERSION or meta.get("settings", "") != settings:
        return None
    if source is not None and meta.get("hash") != hashlib.sha256(_rgba(source).tobytes()).hexdigest():
        return None
    if meta["kind"] == "LayerAnalysis":
        from .layered import LayerAnalysis as kind
    elif meta["kind"] == "Analysis":
        kind = Analysis
    else:
        return None
    args = {}
    for f in fields(kind):
        if f.name in z:
            v = z[f.name]
            args[f.name] = str(v) if v.dtype.kind == "U" else v
    slim = bytes(z["_slim"]).decode().split(",") if "_slim" in z else []
    slim = [s for s in slim if s]
    if slim:
        if source is None:
            return None
        img = _rgba(source)
        rgb = img[..., :3].astype(np.float32)
        if "img" in slim:
            args["img"] = img
        if "rgb" in slim:
            args["rgb"] = rgb
        if "alpha" in slim:
            args["alpha"] = img[..., 3].astype(np.float32) / 255
        if "ink" in slim:
            args["ink"] = _ink_from(rgb, args["line"])
            if args["ink"] is None and kind is not Analysis:
                args["ink"] = rgb
        if "colour" in slim:
            same = np.unpackbits(z["colour_same"], count=rgb.shape[0] * rgb.shape[1]).reshape(rgb.shape[:2]) > 0
            args["colour"] = np.where(same[..., None], rgb, args["colour"]).astype(np.float32)
    from dataclasses import MISSING
    for f in fields(kind):
        if f.name not in args and f.default is MISSING:
            args[f.name] = None       # kept as nothing (a picture with no ink lines has no ink colour)
    return kind(**args)


def _ink_from(rgb: np.ndarray, line: np.ndarray):
    """The ink colour as analyze / layered.take_apart find it from the line strength (None: no ink lines)."""
    if not (line >= LINE_LEAST).any():
        return None
    return line_colour(rgb, line)


@dataclass
class Analysis:
    """One picture's analysis at its own size: everything drawing it again decides from the picture alone
    (the part of each pixel, where the ink lines are and how much of each pixel they cover, the ink's
    colour, which pixels may give the fills their colour). It does not depend on the new size, so one
    analysis can be drawn at several sizes, and a video can hand render an analysis steadied over time
    (drawn_video). `level`: None for a fresh one (lines cut at half their peak); a (h, w) field fixes the
    cut, and render hands back the cut it ended with. (Split from enlarge 2026-11-22, after the Muse
    upscaler package; enlarge gives the same bytes as before.)"""
    img: np.ndarray          # the picture as RGBA (_rgba of the input)
    ids: np.ndarray          # part number per pixel (numbered)
    steps: np.ndarray        # hard colour steps, kept out of the fills' colours
    line: np.ndarray         # ink line strength per pixel
    ink: np.ndarray | None   # the ink's colour per pixel (None when the picture has no ink lines)
    cover: np.ndarray        # how much of each pixel the ink covers
    source: np.ndarray       # pixels that may give the fills their colour
    solid: np.ndarray        # alpha over 0.98
    clear: np.ndarray        # pixels away from any line, on solid ground
    lo_free: np.ndarray      # pixels the put-back may correct the fills on
    level: np.ndarray | None = None


def analyze(img: np.ndarray, guides=None, lines: bool = True, style: str = "cel") -> Analysis:
    """The reading half of enlarge: the parts, the lines and where the fills' colours come from."""
    if style not in STYLES:
        raise DrawingError(f"style は {' / '.join(STYLES)} のどれかにしてください")
    from .lines import strength
    img = _rgba(img)
    h, w = img.shape[:2]
    rgb = img[..., :3].astype(np.float32)
    alpha = img[..., 3].astype(np.float32) / 255
    full = strength(img) if lines else np.zeros((h, w), np.float32)
    ids, steps = numbered(img, guides, full, steps=style == "cel")
    # only dark marks are ink lines; a narrow darker colour (an orange flame in a yellow iris, a red fold)
    # is a part of its own and keeps its colour
    line = full * np.clip((INK_DARK - img[..., :3].max(axis=-1).astype(np.float32)) / INK_SOFT, 0, 1)
    # ... and a darker shade of the fill around it is ink too (a brown seam on an orange jacket): same hue,
    # much darker. A darker colour of another hue (the orange flame in a yellow iris) stays a part
    line = np.maximum(line, full * shade_line(img[..., :3]))
    solid = alpha > 0.98
    # lines: how much of each pixel is ink (its lightness between the fill's beside the line and the ink's)
    c = np.zeros((h, w), np.float32)
    clear = ~(cv2.dilate((line >= LINE_LEAST).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & solid
    ink = None
    if lines and (line >= LINE_LEAST).any():
        ink = line_colour(rgb, line)
        c = coverage(rgb, ink, line, clear)
    # fill colour comes from pixels with no ink in them (not a line, not a line's soft edge), not on a hard
    # colour step and not on the soft outline (a part too thin to have any takes its own pixels)
    source = (line < LINE_LEAST) & (c < 0.1) & solid & ~steps
    lo_free = (cv2.erode(((line < 0.05) & (alpha > 0.98)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    lo_free &= cv2.dilate(cv2.Canny((ids % 251).astype(np.uint8), 0, 0), np.ones((3, 3), np.uint8)) == 0
    return Analysis(img, ids, steps, line, ink, c, source, solid, clear, lo_free)


def render(ana: Analysis, size: tuple[int, int], back: int = BACK, busy: float | None = BUSY_SHARE,
           mend: bool = True, started: float | None = None, thick: float = 0.0, ink: float = 1.0) -> Enlarged:
    """The drawing half of enlarge: the analysed picture drawn again at size (W, H). Given a fresh analysis
    of a picture, the result is enlarge's. The cut the lines ended with is left in ana.level.
    thick, ink: the lines' style (line_style), applied after they are fitted to the original's ink."""
    ink_gain = ink
    if started is None:
        started = time.monotonic()
    img = ana.img
    h, w = img.shape[:2]
    W, H = size
    kx, ky = W / w, H / h
    rgb = img[..., :3].astype(np.float32)
    alpha = img[..., 3].astype(np.float32) / 255
    ids, steps, line, ink, c = ana.ids, ana.steps, ana.line, ana.ink, ana.cover
    solid, clear, source, lo_free = ana.solid, ana.clear, ana.source, ana.lo_free
    fill, owner, sure = enlarge_parts(rgb, ids, source, (W, H), solid=solid)
    # the outline
    a_hi = outline_up(alpha, (W, H))
    # the ink enlarged and cut at half its own peak; a full line at one level all along (an even edge)
    inked = c.any()
    if inked:
        c = cv2.GaussianBlur(c, (0, 0), LINE_SMOOTH) if LINE_SMOOTH > 0 else c
        # a line's peak evened out along it, so a faint line keeps one strength (no dashes)
        peak = np.maximum(cv2.GaussianBlur(ndimage.maximum_filter(c, size=3), (0, 0), PEAK_SMOOTH), c)
        peak_hi = _up(peak, (W, H), cv2.INTER_LINEAR)
        c_hi = _up(c, (W, H))
        denom = np.maximum(peak_hi, FULL_INK)
        fade = np.clip(peak_hi / FULL_INK, 0, 1) * (peak_hi >= LINE_LEAST)
        del peak_hi
        lc = _up(ink, (W, H), cv2.INTER_LINEAR)
        step = np.maximum(_luma(_fill_in(rgb, clear)) - _luma(ink), INK_STEP)
        at_lines = cv2.dilate((peak >= LINE_LEAST).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    level = ana.level.astype(np.float32) if ana.level is not None else np.full((h, w), 0.5, np.float32)

    def drawn():
        if not inked:
            return fill, np.zeros((H, W), np.float32)
        cov = _cut(c_hi, denom, kx, ky, _up(level, (W, H), cv2.INTER_LINEAR)) * fade
        if mend:   # a line is darker than the fill under it: where its colour came out lighter (the ink colour
            # guessed from a light mark beside a line) it would be a light streak, so no line is drawn there
            cov = cov * np.clip((_luma(fill) - _luma(lc)) / INK_STEP, 0, 1)
        return fill * (1 - cov[..., None]) + lc * cov[..., None], cov

    # put back what the enlargement lost: inside the parts the colour, along the lines the amount of ink
    # (the line's edge moves in or out; it stays sharp)
    src_pm = rgb * alpha[..., None]
    out, cov = drawn()
    for _ in range(back):
        down = cv2.resize(out * a_hi[..., None], (w, h), interpolation=cv2.INTER_AREA)
        err = src_pm - down
        fixed = ((sure >= 1) & (cov < 0.01) & (a_hi >= 1))[..., None]
        fill = np.clip(fill + cv2.resize(err * lo_free[..., None], (W, H), interpolation=cv2.INTER_LINEAR) * fixed, 0, 255)
        if inked:
            # darker than the original (err > 0): the line is too wide there, so it is cut higher (thinner)
            level = np.clip(level + INK_BACK * _luma(err) / step * at_lines, 0.15, 0.85).astype(np.float32)
        out, cov = drawn()
    ana.level = level   # the cut the lines ended with (a video's next frame can carry it)
    if inked and (thick or ink_gain != 1.0):
        cov, lc2 = line_style(cov, lc, thick, ink_gain)
        out = fill * (1 - cov[..., None]) + lc2 * cov[..., None]
    fill = out
    share = 0.0
    m_hi = None
    if busy is not None:
        # flecks: tiny parts, and soft brushwork — small steps of lightness packed close (a cel picture is
        # flat between sharp edges; a finely painted one changes a little everywhere, which drawing again
        # turns into blotches)
        area = np.bincount(ids.ravel())
        grey = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        mag = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)) / 8
        brush = (mag > BRUSH[0]) & (mag < BRUSH[1])
        fleck = ((area[ids] < BUSY_PART) | brush).astype(np.float32) * solid
        dense = cv2.boxFilter(fleck, -1, (BUSY_SIZE, BUSY_SIZE))
        m = np.clip((dense - busy) / 0.15, 0, 1).astype(np.float32)
        if m.max() > 0:
            m_hi = cv2.GaussianBlur(_up(m, (W, H), cv2.INTER_LINEAR), (0, 0), max(1.0, 2 * kx))
            smooth = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LANCZOS4)
            fill = fill * (1 - m_hi[..., None]) + np.clip(smooth, 0, 255) * m_hi[..., None]
            share = float(m.mean())
    mended = None
    if mend:
        ref = np.clip(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_LANCZOS4), 0, 255)
        inside = a_hi >= 0.98
        if m_hi is not None:
            inside &= m_hi < 0.5
        fill, mended = mend_slivers(fill, ref, cov, inside, kx)
        del ref
    picture = np.dstack([np.clip(fill + 0.5, 0, 255), np.clip(a_hi * 255 + 0.5, 0, 255)]).astype(np.uint8)
    o = picture.astype(np.float32)
    down = cv2.resize(o[..., :3] * (o[..., 3:4] / 255), (w, h), interpolation=cv2.INTER_AREA)
    fig = alpha > 0
    mse = float(((down - src_pm)[fig] ** 2).mean()) if fig.any() else 0.0
    psnr = 99.0 if mse <= 1e-9 else 10 * math.log10(255 ** 2 / mse)
    return Enlarged(picture, len(np.unique(ids)), round(psnr, 2), round(time.monotonic() - started, 1),
                    round(share, 3), mended)


def enlarge(img: np.ndarray, scale: float = 2.0, guides=None, back: int = BACK,
            size: tuple[int, int] | None = None, lines: bool = True, style: str = "cel",
            busy: float | None = BUSY_SHARE, mend: bool = True, thick: float = 0.0, ink: float = 1.0) -> Enlarged:
    """The picture (RGB or RGBA) enlarged scale times (or to size (W, H)) by drawing it again
    (analyze, then render). thick, ink: the lines' style (line_style).
    style "cel": flat colours, every sharp colour step drawn as a sharp edge; "paint": painted pictures
    (soft colour changes stay soft; only lines and the parts' line-closed borders are drawn sharp).
    busy: where the picture is finely worked (many flecks of colour smaller than BUSY_PART px around), the
    drawing again turns them into blotches like watercolour: there it is enlarged smooth (lanczos) instead,
    blended in over a few px (finishing item 21 ③). None: drawn everywhere.
    mend: light streaks and slivers put right (6. and 7. in the module's text; False: as before 2026-11-17)."""
    if style not in STYLES:
        raise DrawingError(f"style は {' / '.join(STYLES)} のどれかにしてください")
    started = time.monotonic()
    img = _rgba(img)
    h, w = img.shape[:2]
    if size is None:
        if not 1 < scale <= 8:
            raise DrawingError("拡大は 1 倍より大きく 8 倍までにしてください")
        size = (int(round(w * scale)), int(round(h * scale)))
    ana = analyze(img, guides, lines=lines, style=style)
    return render(ana, size, back=back, busy=busy, mend=mend, started=started, thick=thick, ink=ink)
