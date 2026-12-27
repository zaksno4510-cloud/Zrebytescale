# 元：長編制作デスク v2.14 anime/enlarge_set.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""1 枚の絵を、方式の名前（METHODS）で拡大する。`folder` と `auto` の中で使う。

picture        方式の名前に合わせて描く。知らない名前は止める
reading        絵の読み取り（どこが線で、どこが面か）。同じ絵は、二度読まずに使い回す
over・shrink   大きめに描いてから縮める、その倍率と縮め方
split_picture  線と面に分けて描く

元のファイルから写したのは、これらと、その下請けだけ。"""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

CACHE = Path(tempfile.gettempdir()) / "zrebytescale_readings"   # readings of pictures, kept
READS: dict = {"read": 0, "reused": 0}   # pictures read anew / readings used again, summed
_NOW: dict = {}   # "cache": the folder where readings are kept, when it is not CACHE


def reading(arr: np.ndarray, method: str, style: str, cache: Path | None = None):
    """The reading of a picture (drawing.analyze / layered.analyze_layers) for drawing it again: kept in the
    cache under the picture's own hash and the settings, and used again for the same picture at any size and
    line style (another cut, 2K then 4K). A kept reading of another picture, settings or version is never used."""
    import hashlib

    from .drawing import ANALYSIS_VERSION, _rgba, analyze, load_analysis, save_analysis
    cache = Path(cache or _NOW.get("cache") or CACHE)
    img = _rgba(arr)
    settings = f"{method}|{style}"
    key = hashlib.sha256(img.tobytes() + f"|{img.shape}|{settings}|{ANALYSIS_VERSION}".encode()).hexdigest()[:32]
    path = cache / f"{key}.npz"
    if path.exists():
        try:
            ana = load_analysis(path, img, settings)
        except (OSError, ValueError, KeyError):
            ana = None
        if ana is not None:
            READS["reused"] += 1
            return ana
    if method == "layers":
        from .layered import analyze_layers
        ana = analyze_layers(img, style=style)
    else:
        ana = analyze(img, style=style)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}_{threading.get_ident()}.part.npz")       # 同じ絵の升を、同時に読んでもぶつからない名前
    save_analysis(ana, tmp, img, settings)       # written whole first, so a stopped run leaves no half file
    try:
        tmp.replace(path)
    except OSError:                              # もう一方が、ちょうど同じ物を書いて読んでいる（Windows）
        tmp.unlink(missing_ok=True)
    READS["read"] += 1
    return ana


OVER = 2.0                 # split and mend are drawn this many times larger and made small: smoother strands and eyes,
OVER_MOST_PX = 36_000_000  # less when the larger picture would pass this many pixels


def over(size) -> float:
    """How many times larger than `size` (w, h) the picture is drawn before it is made small."""
    w, h = int(size[0]), int(size[1])
    return float(max(1.0, min(OVER, (OVER_MOST_PX / max(1, w * h)) ** 0.5)))


def shrink(arr: np.ndarray, size) -> np.ndarray:
    """A picture made small to size (w, h) by area, its colour weighted by its alpha (no dark rim from the clear
    outside's colour)."""
    if arr.ndim != 3 or arr.shape[2] != 4 or (arr.dtype == np.uint8 and (arr[..., 3] == 255).all()):
        return np.clip(cv2.resize(arr, size, interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
    a = arr[..., 3:4].astype(np.float32) / 255
    pre = cv2.resize(np.dstack([arr[..., :3].astype(np.float32) * a, a]), size, interpolation=cv2.INTER_AREA)
    alpha = pre[..., 3:4]
    rgb = np.where(alpha > 1e-4, pre[..., :3] / np.maximum(alpha, 1e-4), 0)
    return np.clip(np.rint(np.dstack([rgb, alpha * 255])), 0, 255).astype(np.uint8)


METHODS = "split", "mend", "layers", "drawn", "lanczos"


def picture(arr: np.ndarray, k: float, method: str, style: str, thick: float = 0.0, ink: float = 1.0) -> np.ndarray:
    if method not in METHODS:
        raise ValueError(f"方式は {'・'.join(METHODS)} のどれかです：{method}")
    size = (int(round(arr.shape[1] * k)), int(round(arr.shape[0] * k)))
    if method in ("split", "mend"):
        f = over(size)
        if f > 1.05:                   # drawn larger, made small: the edges come out smoother
            big = (int(round(size[0] * f)), int(round(size[1] * f)))
            if method == "split":
                drawn = split_picture(arr, big, style, thick * f, ink)
            else:
                from .bokeume import mend
                drawn = mend(arr, k * f)[0]
            return shrink(drawn, size)
    if method == "lanczos":
        return np.clip(cv2.resize(arr, size, interpolation=cv2.INTER_LANCZOS4), 0, 255).astype(np.uint8)
    if method == "layers":
        from .layered import render_layers
        return render_layers(reading(arr, method, style), size, thick=thick, ink=ink).picture
    if method == "split":              # layers with split-up's care: thin lines, gradations, borders, colours checked
        return split_picture(arr, size, style, thick, ink)
    if method == "mend":               # 直しながら (12-13): blur not kept — ink lines redrawn, areas filled again
        from .bokeume import mend
        return mend(arr, k)[0]
    from .drawing import render
    r = render(reading(arr, method, style), size, thick=thick, ink=ink)
    for key, v in (r.mend or {}).items():
        MENDED[key] = MENDED.get(key, 0) + v
    return r.picture


def split_picture(arr: np.ndarray, size: tuple[int, int], style: str, thick: float = 0.0,
                  ink: float = 1.0) -> np.ndarray:
    """A picture enlarged as split-up does it (2026-12-08 拡大を本線へ, ユーザー「直す時や中割りにまで繋がってます？」):
    the layers' lines and fills from the same kept reading as "layers", then the thin lines drawn again where the
    cut broke them, the gradations kept, the hard borders drawn at their place and the colours checked against
    the original (only differing places put back). Every kit picture, so every pose, in-between and touched-up
    frame drawn from the kit, and the episode's enlarged build, get it."""
    from .splitup import split_enlarge
    rgba = arr if arr.ndim == 3 and arr.shape[2] == 4 else np.dstack([arr[..., :3], np.full(arr.shape[:2], 255, np.uint8)])
    out, rep = split_enlarge(np.ascontiguousarray(rgba), size, ana=reading(rgba, "layers", style),
                             thick=thick, lines_ink=ink)
    for key, part in (("thin", "drawn_again"), ("gradation", "count")):
        SPLIT[key] = SPLIT.get(key, 0) + int((rep.get(key) or {}).get(part, 0) or 0)
    SPLIT["pictures"] = SPLIT.get("pictures", 0) + 1
    return out


SPLIT: dict = {}    # split pictures so far: how many, thin-line points drawn again, gradation places kept
MENDED: dict = {}   # slivers of the drawn pictures enlarged so far (drawing.mend_slivers), summed
