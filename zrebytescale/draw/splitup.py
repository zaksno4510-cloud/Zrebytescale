# 元：長編制作デスク v2.14 anime/splitup.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Enlarge with the lines and the fills apart: our own lines, our own fills (Real-ESRGAN's by choice), then
checked against the original's colours (線と面で分ける拡大, 2026-12-07, ユーザー「線と面で分ける拡大」; the fills
our own by default from 12-07, ユーザー「自作アップスケーラーの強化をしようって話だから Real-ESRGAN 動かす必要なくない？」).

    python -m anime split-up <絵 …> -o <フォルダ> [--scale 2 | --size 1920x1080] [--colour layers|esrgan|lanczos]
                             [--no-repair] [--no-thin] [--no-gradation] [--no-border] [--no-soft-borders]
                             [--sheet 比べ.jpg]

The comparison of 12-07 (a manga page, 6 panels): Real-ESRGAN was the sharpest (550) but furthest from the
original (30.8 dB) — it draws the lines again in its own way; the engine's "layers" kept to the original
(37.6 dB) with crisp lines (414). So each does what it is good at:

  1. lines    layered.take_apart reads the ink (how much of each pixel is line, its colour) and the colour with
              the lines taken out; render_layers draws the lines again at the new size, cut at half their peak,
              fitted back to the original's amount of ink (layered's steps 1, 5)
  2. fills    the colour with the lines taken out, enlarged by the layers (smooth, its hard borders drawn
              sharp: our own, the default). --colour esrgan: by Real-ESRGAN (ComfyUI) instead, its fine detail
              on our own broad colour; it never sees a line, but in soft places it draws strands and blots the
              original has not (12-07: a page 2×, own 39.4 dB in 25 s, Real-ESRGAN 36.9 dB in 146 s, sharper
              833 against 683). With no ComfyUI our own is used and the report says so. Then the gradations
              (gradation.py): places holding only the original's 8-bit steps are drawn again by their rate of
              change, places the fills made up are brought back; --no-gradation leaves the fills as made
  3. joined   fills × (1 − ink) + ink colour × ink; the outline from layers. Before joining, the thin lines
              (under 2 px of the original) are read as lines (centre, width, ink, joined breaks) and drawn
              again where the layers' cut left them broken, faded or narrow (thinline, 12-07 細線保護);
              --no-thin leaves them as the layers drew them. Reported: how many were drawn again and the
              check of the thin lines before and after (width ratio, broken share, the 9-anchor net's rays).
              Then the hard borders of the fills (border.py, 12-08 境目の描き直し): drawn again where the
              original's smooth enlargement crosses the middle of the two colours, kept only where that is
              closer to the original — a frame along a dark area no longer breaks where the fill hands over to
              the line; --no-border leaves them. The soft borders (a change of 2.5 px or less, not a gradation)
              are made crisp too (12-08); --no-soft-borders leaves them. Reported: the breaks before and after
  4. checked  colour-ratio compare against the original in its own colours (lost, moved, split colours and
              the differing places); with differences, colour-ratio repair puts back only those places from
              the plain ways (lanczos / layers / drawn), the rest left as it is. Before and after are reported.
Measures: how close to the original (dB, the enlargement made small again) and how sharp (the variance of
the Laplacian of the grey picture), as in the comparison.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

REPAIR_FROM = ("lanczos", "layers")   # the ways a differing place is put back from (drawn is slow: 114 s a page)


class SplitError(ValueError):
    pass


def closeness(original: np.ndarray, big: np.ndarray) -> float:
    """dB: the enlargement made small again against the original (premultiplied by alpha)."""
    h, w = original.shape[:2]
    o = original.astype(np.float32)
    b = big.astype(np.float32)
    src = o[..., :3] * (o[..., 3:4] / 255)
    down = cv2.resize(b[..., :3] * (b[..., 3:4] / 255), (w, h), interpolation=cv2.INTER_AREA)
    fig = o[..., 3] > 0
    mse = float(((down - src)[fig] ** 2).mean()) if fig.any() else 0.0
    return 99.0 if mse <= 1e-9 else round(10 * math.log10(255 ** 2 / mse), 2)


def sharpness(big: np.ndarray) -> float:
    g = cv2.cvtColor(np.ascontiguousarray(big[..., :3]), cv2.COLOR_RGB2GRAY)
    return round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)


def ink_lines(lines: np.ndarray, ink: float) -> np.ndarray:
    """Darker, fuller lines (2026-12-07 ユーザー「線を濃くして」): how much is ink ×ink (to 1), the ink's colour
    ÷ink toward black. 1 = as read."""
    if ink == 1.0:
        return lines
    out = lines.copy()
    out[..., 3] = np.clip(lines[..., 3] * ink, 0, 255)
    out[..., :3] = lines[..., :3] / ink
    return out


def smooth_fills(fills: np.ndarray, smooth: float, scale: float) -> np.ndarray:
    """Smoother gradation of the fills (2026-12-07 ユーザー「グラデーション上げる」): an edge-keeping blur (a colour step
    bigger than `smooth` is kept, smaller wobble and 8-bit steps are evened), its reach grows with the enlargement.
    0 = as made."""
    if smooth <= 0:
        return fills
    f = fills.astype(np.float32)
    for _ in range(2):
        f = cv2.bilateralFilter(f, 0, float(smooth), 1.5 * max(scale, 1.0))
    return f


def split_enlarge(rgba: np.ndarray, size: tuple[int, int], repair: bool = True, ink: float = 1.0, smooth: float = 0.0,
                  thin: bool = True, gradation: bool = True, border: bool = True,
                  soft_borders: bool = True, ana=None, thick: float = 0.0, lines_ink: float = 1.0) -> tuple[np.ndarray, dict]:
    """(the enlarged RGBA, the report).
    ink: lines darker (1 = as read, 1.5 = half again); smooth: the fills' gradation evened (0 = none, 10〜20 usual).
    thin: the thin lines drawn again where the layers' cut broke them (thinline); gradation: the gradations kept
    (gradation); border: the hard borders drawn again at their place where that is closer (border); soft_borders:
    the soft borders made crisp too (border, 12-08).
    The engine's own enlarging (enlarge_set "split", 2026-12-08 拡大を本線へ): ana, the picture's layers reading
    kept in the cache (analyze_layers); thick, lines_ink: the lines' style (drawing.line_style, as "layers")."""
    from .layered import analyze_layers, render_layers
    started = time.monotonic()
    rgba = np.ascontiguousarray(rgba if rgba.shape[2] == 4 else np.dstack([rgba, np.full(rgba.shape[:2], 255, np.uint8)]))
    if ana is None:
        ana = analyze_layers(rgba)
    keep = {}
    lay = render_layers(ana, size, keep=keep, thick=thick, ink=lines_ink)
    lines = keep["lines"].astype(np.float32)                       # ink colour, how much is ink as alpha
    tl = None
    if thin:                                                        # thin lines kept as lines (細線保護)
        from . import thinline as TL
        lines, tl = TL.protect(lines, ana.cover, ana.ink, lay.picture[..., 3].astype(np.float32) / 255,
                               fill=ana.colour)
    fills, said = keep["colour"].astype(np.float32), "自作（線を抜いた面を layers で）"
    if not 0.5 <= ink <= 3.0 or not 0 <= smooth <= 60:
        raise SplitError("--ink は 0.5〜3、--smooth は 0〜60")
    lines = ink_lines(lines, ink)
    fills = smooth_fills(fills, smooth, size[0] / rgba.shape[1])
    grad_rep = None
    if gradation:                                                   # gradations kept (グラデーションの保護)
        from . import gradation as GR
        fills, gr = GR.protect(fills, ana.colour, cover=ana.cover)
        grad_rep = {"count": len(gr["regions"]), "smoothed": gr["smoothed"], "drawn_back": gr["drawn_back"]}
    a = lines[..., 3:4] / 255
    rgb = fills * (1 - a) + lines[..., :3] * a
    if smooth > 0:                                                  # break the 8-bit steps of a long gradient
        rgb = rgb + (np.random.default_rng(0).random(rgb.shape[:2], np.float32)[..., None] - 0.5)
    out = np.dstack([np.clip(rgb + 0.5, 0, 255), lay.picture[..., 3]]).astype(np.uint8)
    border_rep = None
    if border:                                                      # hard borders at their place (境目の描き直し)
        from . import border as BD
        out, border_rep = BD.redraw(out, rgba[..., :3], cover=ana.cover, alpha=rgba[..., 3], soft=soft_borders,
                                    keep_out=gr["mask"] if gradation else None)
    report = {"size": list(size), "lines": "自作（layers の線を描き直し）" + (f"・濃さ ×{ink:g}" if ink != 1 else ""),
              "fills": said + (f"・なめらか {smooth:g}" if smooth else ""),
              "close_db": closeness(rgba, out), "sharp": sharpness(out)}
    try:
        from . import colourratio as CR
        pal = CR.palette_for(rgba)
        before = CR.compare(rgba, out, pal)
        report["check"] = {"before": {"differing_share": before["differing_share"], "places": before["place_count"],
                                      "findings": [f["note"] for f in before["findings"]]}}
        if repair and before["verdict"] != "pass":
            fixed = CR.repair(rgba, out, pal, sources=REPAIR_FROM)
            out = np.ascontiguousarray(fixed["picture"])
            after = fixed["after"]
            report["check"]["after"] = {"differing_share": after["differing_share"], "places": after["place_count"],
                                        "findings": [f["note"] for f in after["findings"]],
                                        "put_back": sum(1 for p in fixed["places"] if p.get("way"))}
            report["close_db"], report["sharp"] = closeness(rgba, out), sharpness(out)
    except Exception as e:                                          # a picture whose colours cannot be read
        report["check"] = {"skipped": f"色の確かめができません: {str(e)[:80]}"}
    if tl is not None:
        report["thin"] = {"points": int(tl["thin"].sum()), "drawn_again": int(np.asarray(tl.get("weak", [])).sum())}
    if grad_rep is not None:
        report["gradation"] = grad_rep
    if border_rep is not None:
        report["border"] = border_rep
    report["seconds"] = round(time.monotonic() - started, 1)
    return out, report
