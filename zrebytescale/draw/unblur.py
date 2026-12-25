# 元：長編制作デスク v2.14 anime/unblur.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""ぼけを測って戻す：a drawing gone soft (made larger by another tool, a video's frame, a scan out of focus) sharp again at its own size,
without redrawing it (独立 1「直すも含む」, 2026-12-20; no AI).

`mend` and `drawn` find lines and draw them again, but a pale line blurred into the skin is not found, and it stayed soft (the drawing of
2026-12-20 blurred by 1.3 px: sharpness 2.18, mended 2.58, the original 11.5). Here the blur itself is undone:
  measure   how much an edge loses when it is blurred once more tells how blurred it was already; the middle of the strongest edges is the
            picture's blur in px. A clean drawing measures about half a px, and is left alone
  undo      what picture, blurred by that much, gives this one? Found by going round (Richardson 1972, Lucy 1974). The ink of a line is kept:
            spread thin and wide it comes back dark and narrow, no thicker than it was drawn
  held      no pixel becomes lighter than what is beside it, so no pale rim stands along a line; a flat place does not move, and its noise is
            not called up
"""
from __future__ import annotations

import cv2
import numpy as np

CLEAN = .65            # px: an edge no softer than this is a drawn edge
MOST = 2.0             # px: blurred more than this, what was lost is not in the picture
TURNS = 40
FLAT = .006            # of the value: a difference this small is noise
EDGE = 24.0            # 0–255 a px, after the second blur: an edge strong enough to be measured


def blur_of(rgba: np.ndarray, share: float = .5) -> float:
    """How soft the picture's edges are, px (a Gaussian's sigma); 0: no edge to measure. share .5: the middle edge; .05: nearly the sharpest
    one (a picture painted softly still has a few sharp edges; one blurred as a whole has none)."""
    seen = _on_grey(rgba).astype(np.float32)
    grey = seen @ np.float32((.299, .587, .114))
    grey = cv2.GaussianBlur(grey, (0, 0), .5)                                       # grain would read as sharpness
    slope = lambda a: np.hypot(cv2.Scharr(a, cv2.CV_32F, 1, 0), cv2.Scharr(a, cv2.CV_32F, 0, 1)) / 32       # noqa: E731
    more = 1.0
    a, b = slope(grey), slope(cv2.GaussianBlur(grey, (0, 0), more))
    top = (b > EDGE / 4) & (a >= cv2.dilate(a, np.ones((3, 3), np.uint8)) - 1e-3)
    if top.sum() < 40:
        return 0.0
    strong = top & (b >= np.percentile(b[top], 60))
    ratio = np.maximum(a[strong] / b[strong], 1.001)
    return float(np.sqrt(max(0.0, np.quantile(more ** 2 / (ratio ** 2 - 1), share) - .25)))


def _on_grey(rgba: np.ndarray) -> np.ndarray:
    if rgba.shape[2] == 3:
        return rgba
    a = rgba[..., 3:].astype(np.float32) / 255
    return np.rint(rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8)


def undo(rgba: np.ndarray, blur: float | None = None, turns: int = TURNS) -> tuple[np.ndarray, float]:
    """(the picture sharp again, the blur that was taken out in px; 0 when there was none to take)."""
    blur = blur_of(rgba) if blur is None else float(blur)
    if blur < CLEAN:
        return rgba.copy(), 0.0
    blur = min(blur, MOST)
    least = 1 / 255
    clear = rgba.shape[2] == 4 and (rgba[..., 3] < 255).any()
    a = rgba[..., 3:].astype(np.float32) / 255 if clear else None
    given = rgba[..., :3].astype(np.float32) / 255
    if clear:                                              # colour and cover go together: the empty place has no colour
        given = np.dstack([given * a, a])
    given = np.clip(given, 0, 1) + least
    soft = lambda x: cv2.GaussianBlur(x, (0, 0), blur, borderType=cv2.BORDER_REFLECT)     # noqa: E731
    r = max(1, int(round(blur)))
    top = cv2.dilate(given, np.ones((2 * r + 1,) * 2, np.uint8))
    now = given.copy()
    for _ in range(turns):
        off = given / np.maximum(soft(now), least)
        off = np.where(np.abs(off - 1) < FLAT, 1, off)
        now = np.clip(now * soft(off.astype(np.float32)), least, top)
    now = np.clip(now - least, 0, 1)
    out = rgba.copy()
    if clear:
        out[..., 3] = np.rint(now[..., 3] * 255)
        now = now[..., :3] / np.maximum(now[..., 3:], 1e-3)
    out[..., :3] = np.rint(np.clip(now, 0, 1) * 255)
    return out, round(blur, 2)
