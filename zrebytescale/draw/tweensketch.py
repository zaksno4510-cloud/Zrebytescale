# 元：長編制作デスク v2.14 anime/tweensketch.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""絵の線の太さと色を読む（`line_look`）と、外枠に線の無い所へ線を引く（`frame`）。

元のファイル（白黒の中割り）から写したのは、この 2 つだけ。中割りそのものは、このソフトには入っていない。"""
from __future__ import annotations

import cv2
import numpy as np

from .lines import strength

SOLID = 230        # alpha from which a pixel is the figure (the frame is drawn round this; see-through shadows left out)
PALE = 215         # a pixel whose darkest channel is above this is pale (white cloth, a shadow on the ground)
GROUND = 0.05      # share of the height above the ground where a pale pixel is taken for its shadow: no frame on it
HAS_LINE = 0.5     # line strength from which the edge already has a drawn line (within 2 px)
FRAME_LEAST = 12   # px: shorter runs of edge without a line are left (corners, single pixels)


def line_look(pic: np.ndarray) -> tuple[float, np.ndarray]:
    """(half width px, RGB) of the key's drawn lines: the median over the middle of its strong lines."""
    from .linetween import SURE_LINE, thin8
    s = strength(pic)
    strong = (s >= SURE_LINE) & (pic[..., 3] >= SOLID)
    if strong.sum() < 20:
        return 1.0, np.array([30.0, 25.0, 30.0])
    dist = cv2.distanceTransform(strong.astype(np.uint8), cv2.DIST_L2, 5)
    mid = thin8(strong) & strong
    mid = mid if mid.any() else strong
    rgb = pic[mid, :3].astype(np.float64)
    lum = rgb.mean(-1)
    ink = lum <= np.median(lum)                 # the darker half: a dark cloth between pale marks reads as line too
    half = float(np.clip(np.median(dist[mid][ink]) - 0.5, 0.75, 4.0))
    return half, np.median(rgb[ink], axis=0)


def frame(pic: np.ndarray, floor: float | None = None, height: float | None = None) -> tuple[np.ndarray, int]:
    """(picture, px drawn): the figure's outer edge drawn as a line where the picture has none there (a navy
    leg drawn edge to edge in navy, 2026-12-09: the user, 「外のラインしっかり書くようにすればいいと思いますよ
    太ももとか見ると外枠がないです」). The line is laid inside the edge, in the key's own line colour and width, so
    the line in-between carries the outline as a line and the figure does not open where it moves."""
    pic = np.ascontiguousarray(np.clip(pic, 0, 255).astype(np.uint8))
    body = pic[..., 3] >= SOLID
    if not body.any():
        return pic, 0
    half, ink = line_look(pic)
    inside = cv2.distanceTransform(np.pad(body, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    have = cv2.dilate((strength(pic) >= HAS_LINE).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # a pale shadow on the ground is not the figure's edge; white cloth higher up is (2026-12-09: the user,
    # 「白い制服とか入ると難しくなりそうですか？」): pale is left out only at the ground (the lowest ankle of the
    # actor's keys, tweenanchor.ground; without it the figure's lowest row), GROUND of the height above it
    ys, _ = np.nonzero(body)
    if floor is None:
        floor, height = float(ys.max()), float(ys.max() - ys.min() + 1)
    height = float(height or (ys.max() - ys.min() + 1))
    rows = np.arange(pic.shape[0], dtype=np.float32)[:, None]
    pale = (pic[..., :3].min(-1) > PALE) & (rows >= floor - GROUND * height)
    band = body & (inside <= 2 * half + 1.0) & ~have & ~pale
    n, lab, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), 8)
    keep = np.isin(lab, [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= FRAME_LEAST * half])
    if not keep.any():
        return pic, 0
    cover = np.where(keep, np.clip(2 * half + 0.5 - inside, 0, 1), 0)[..., None]
    out = pic.astype(np.float32)
    out[..., :3] = out[..., :3] * (1 - cover) + ink[None, None, :] * cover
    return np.rint(out).astype(np.uint8), int((cover[..., 0] > 0.5).sum())
