# 元：長編制作デスク v2.14 anime/palette.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""Palette and regions: the flat colours an anime picture (or a generated video) is painted with, and which
pixels belong to which colour. The base for colour replacement, matching skin / hair / clothes between
cuts, finding colour dropped from some frames, filling gaps and spills, and where cel shade goes.

An anime picture is flat fills, their shade tones, lines and a little soft edge between them. The fills are
gathered from the flat parts of the picture (edges and lines left out), grouped in Lab (k-means, the same
result every run), and colours closer than `merge` (ΔE) are joined. Each colour may get a part name
("skin", "hair") in the palette file; a colour that is the shade of another (same hue, darker) is linked
to it as "shade_of", so the two can be moved together later. Labels: every pixel's nearest colour; pixels
far from all of them are "between" (soft edges, gradients, effects), transparent pixels are "none"."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

NONE = -1        # transparent
BETWEEN = -2     # far from every colour of the palette (soft edge, gradient, glow)

K = 24            # colours looked for before joining the close ones
MERGE = 6.0       # ΔE (Lab distance) under which two colours count as one
LEAST = 0.0015    # a colour must cover this share of the flat pixels to stay
FLAT = 6.0        # a pixel counts as flat when its Lab differs from its neighbours by less than this
LINE_L = 22.0     # pixels this dark (L) are taken even where not flat: the line colour
FAR = 14.0        # a pixel further than this (ΔE) from every colour is "between"
SAMPLES = 250_000
SHADE_HUE = 18.0  # degrees of hue a shade may differ from its fill
SHADE_DARK = (6.0, 45.0)   # how much darker (L) a shade is than its fill
SHADE_FILL_L = 18.0        # a colour this dark (lines, black hair) is not taken as anyone's fill
SHADE_TOUCH = 0.08         # a shade has at least this share of its border against its fill
SHADE_TINT = 20.0          # chroma: a white or grey fill's shade may be tinted this much (a cool shadow on a white
                           # shirt, 12-01: (154,157,173) under (244,243,246) was no one's shade before)
TOUCH_SURE = 5.0           # ΔE: only pixels this close to their colour count when finding what lies against what


class PaletteError(ValueError):
    pass


@dataclass
class Swatch:
    lab: tuple[float, float, float]
    rgb: tuple[int, int, int]
    share: float
    part: str = ""
    shade_of: int | None = None


@dataclass
class Palette:
    swatches: list[Swatch]
    source: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def lab(self) -> np.ndarray:
        return np.float32([s.lab for s in self.swatches])

    def parts(self) -> dict[str, list[int]]:
        """{part name: [colour indices]}; a shade without a name of its own takes its fill's name (a deep
        shade, the shade of a shade, takes the name further up)."""
        out: dict[str, list[int]] = {}
        for i, s in enumerate(self.swatches):
            name, at, seen = s.part, s, {i}
            while not name and at.shade_of is not None and at.shade_of not in seen:
                seen.add(at.shade_of)
                at = self.swatches[at.shade_of]
                name = at.part
            if name:
                out.setdefault(name, []).append(i)
        return out

    def to_json(self) -> dict:
        return {"source": self.source, "colors": [
            {"rgb": list(s.rgb), "lab": [round(v, 2) for v in s.lab], "share": round(s.share, 5),
             **({"part": s.part} if s.part else {}), **({"shade_of": s.shade_of} if s.shade_of is not None else {})}
            for s in self.swatches], "notes": self.notes}


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8 (..., 3) RGB → float32 Lab (L 0-100)."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def to_rgb(lab) -> tuple[int, int, int]:
    px = cv2.cvtColor(np.float32(lab).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]
    return tuple(int(round(v)) for v in np.clip(px * 255, 0, 255))


def _split(picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(RGB uint8, opaque mask) of an RGB or RGBA picture."""
    if picture.ndim != 3 or picture.shape[2] not in (3, 4):
        raise PaletteError("絵は RGB か RGBA にしてください")
    if picture.shape[2] == 4:
        return np.ascontiguousarray(picture[..., :3]), picture[..., 3] >= 128
    return picture, np.ones(picture.shape[:2], bool)


def flat_pixels(picture: np.ndarray) -> np.ndarray:
    """(n, 3) Lab of the pixels in flat parts of the picture: not on lines, edges or gradients."""
    rgb, opaque = _split(picture)
    lab = to_lab(rgb)
    # the largest Lab step to a neighbour (right, down) on either side
    step = np.zeros(lab.shape[:2], np.float32)
    dx = np.linalg.norm(np.diff(lab, axis=1), axis=2)
    dy = np.linalg.norm(np.diff(lab, axis=0), axis=2)
    step[:, :-1] = np.maximum(step[:, :-1], dx)
    step[:, 1:] = np.maximum(step[:, 1:], dx)
    step[:-1] = np.maximum(step[:-1], dy)
    step[1:] = np.maximum(step[1:], dy)
    inner = cv2.erode(opaque.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # lines are thin, so never flat, but they are a colour of the picture too: dark pixels always count
    keep = inner & ((step < FLAT) | (lab[..., 0] < LINE_L))
    return lab[keep]


def extract(pictures: list[np.ndarray], k: int = K, merge: float = MERGE, least: float = LEAST,
            source: str = "") -> Palette:
    """The palette of one or more pictures (frames of one video share one palette)."""
    pools = [flat_pixels(p) for p in pictures]
    pool = np.concatenate([p for p in pools if len(p)]) if any(len(p) for p in pools) else np.zeros((0, 3), np.float32)
    if len(pool) < k * 10:
        raise PaletteError("平らに塗られた所が少なすぎて、色を取れません")
    rng = np.random.default_rng(0)
    if len(pool) > SAMPLES:
        pool = pool[rng.choice(len(pool), SAMPLES, replace=False)]
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.05)
    _, labels, centers = cv2.kmeans(pool.astype(np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
    groups = [[centers[i].astype(np.float64), counts[i]] for i in range(k) if counts[i] > 0]
    # join the closest pair while it is closer than `merge` (weighted by how many pixels each has)
    while len(groups) > 1:
        best, pair = merge, None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = float(np.linalg.norm(groups[i][0] - groups[j][0]))
                if d < best:
                    best, pair = d, (i, j)
        if pair is None:
            break
        (a, na), (b, nb) = groups[pair[0]], groups[pair[1]]
        groups[pair[0]] = [(a * na + b * nb) / (na + nb), na + nb]
        del groups[pair[1]]
    total = sum(n for _, n in groups)
    kept = sorted([g for g in groups if g[1] / total >= least], key=lambda g: -g[1])
    notes = []
    dropped = len(groups) - len(kept)
    if dropped:
        notes.append(f"とても少ない色 {dropped} 色は、近い色に含めました")
    swatches = [Swatch(tuple(float(v) for v in c), to_rgb(c), float(n / total)) for c, n in kept]
    palette = Palette(swatches, source, notes)
    touch = np.zeros((len(swatches), len(swatches)), np.float64)
    for p in pictures:
        # only pixels that clearly are their colour: the soft edge of a line can fall nearest any colour
        idx, dist = label(p, palette)
        touch += touching(np.where(dist <= TOUCH_SURE, idx, BETWEEN), len(swatches))
    link_shades(swatches, touch)
    return palette


def touching(index: np.ndarray, n: int, reach: int = 3) -> np.ndarray:
    """(n, n) [i, j]: how many pixels of colour i lie within `reach` px of colour j — a shade lies against
    its fill. A few px rather than direct neighbours, so a thin soft edge between them does not hide it."""
    out = np.zeros((n, n), np.float64)
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    flat = index.ravel()
    for j in range(n):
        own = index == j
        if not own.any():
            continue
        near = cv2.dilate(own.astype(np.uint8), kernel).astype(bool) & ~own
        hits = flat[near.ravel()]
        hits = hits[hits >= 0]
        out[:, j] += np.bincount(hits.astype(np.int64), minlength=n)[:n]
    np.fill_diagonal(out, 0.0)
    return out


def _hue(lab) -> tuple[float, float]:
    """(hue in degrees, chroma) of a Lab colour."""
    return math.degrees(math.atan2(lab[2], lab[1])) % 360, math.hypot(lab[1], lab[2])


def link_shades(swatches: list[Swatch], touch: np.ndarray | None = None) -> None:
    """Mark each colour that looks like the shade of another (near in hue, darker by SHADE_DARK, the fill
    covering more, and above all lying against it in the picture: `touch` from touching()) with
    shade_of = that fill. Grey colours pair by lightness only; near-black (lines) is no one's fill."""
    for i, s in enumerate(swatches):
        h, c = _hue(s.lab)
        best, pick = None, None
        border = float(touch[i].sum()) if touch is not None else 0.0
        for j, f in enumerate(swatches):
            if j == i or f.share < s.share * 0.5 or f.lab[0] < SHADE_FILL_L:
                continue
            dark = f.lab[0] - s.lab[0]
            if not SHADE_DARK[0] <= dark <= SHADE_DARK[1]:
                continue
            together = (float(touch[i, j]) / border if border > 0 else 0.0) if touch is not None else None
            if together is not None and together < SHADE_TOUCH:
                continue    # hardly ever next to each other: not its shade
            fh, fc = _hue(f.lab)
            if c < 8 and fc < 8:
                gap = 0.0
            elif fc < 8 and c <= SHADE_TINT:
                gap = c                                  # a tinted shade of a white or grey fill
            elif c < 8 or fc < 8:
                continue
            else:
                gap = abs((h - fh + 180) % 360 - 180)
                if gap > SHADE_HUE:
                    continue
            score = gap + abs(dark - 18) * 0.5 - (60.0 * together if together is not None else 0.0)
            if best is None or score < best:
                best, pick = score, j
        s.shade_of = pick
    # a fill is never itself a shade in a loop
    for i, s in enumerate(swatches):
        if s.shade_of is not None and swatches[s.shade_of].shade_of == i:
            s.shade_of = None


def label(picture: np.ndarray, palette: Palette, far: float = FAR) -> tuple[np.ndarray, np.ndarray]:
    """(index map int16, distance map float32): the nearest palette colour of each pixel, NONE where
    transparent, BETWEEN where further than `far` from every colour."""
    rgb, opaque = _split(picture)
    # each colour of the picture is looked up once, however many pixels have it (2026-12-20: the same numbers, a large picture 5 times as fast)
    code = rgb[..., 0].astype(np.int32) | rgb[..., 1].astype(np.int32) << 8 | rgb[..., 2].astype(np.int32) << 16
    code = code.ravel()
    there = np.zeros(1 << 24, bool)
    there[code] = True
    used = np.flatnonzero(there)
    place = np.zeros(1 << 24, np.int32)
    place[used] = np.arange(len(used), dtype=np.int32)
    lab = to_lab(np.stack([used & 255, used >> 8 & 255, used >> 16], 1).astype(np.uint8)[None])[0]
    cols = palette.lab
    idx = np.empty(len(lab), np.int16)
    dist = np.empty(len(lab), np.float32)
    for a in range(0, len(lab), 262_144):
        part = lab[a:a + 262_144]
        d = np.linalg.norm(part[:, None, :] - cols[None, :, :], axis=2)
        idx[a:a + 262_144] = d.argmin(axis=1)
        dist[a:a + 262_144] = d.min(axis=1)
    where = place[code]
    idx, dist = idx[where], dist[where]
    idx = idx.reshape(rgb.shape[:2])
    dist = dist.reshape(rgb.shape[:2])
    idx[dist > far] = BETWEEN
    idx[~opaque] = NONE
    return idx, dist


def load(path: Path) -> Palette:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        colors = data["colors"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PaletteError(f"パレットを読めません: {path}（{error}）") from error
    sw = []
    for i, c in enumerate(colors):
        try:
            lab = tuple(float(v) for v in c["lab"]) if "lab" in c else tuple(float(v) for v in to_lab(np.uint8([[c["rgb"]]]))[0, 0])
            rgb = tuple(int(v) for v in c.get("rgb") or to_rgb(lab))
        except (KeyError, TypeError, ValueError) as error:
            raise PaletteError(f"{path}: colors[{i}] は rgb か lab を持たせてください") from error
        shade = c.get("shade_of")
        if shade is not None and not (isinstance(shade, int) and 0 <= shade < len(colors) and shade != i):
            raise PaletteError(f"{path}: colors[{i}] の shade_of は別の色の番号にしてください")
        part = c.get("part", "")
        if not isinstance(part, str):
            raise PaletteError(f"{path}: colors[{i}] の part は名前（文字）にしてください")
        sw.append(Swatch(lab, rgb, float(c.get("share", 0.0)), part, shade))
    if not sw:
        raise PaletteError(f"{path}: 色がありません")
    return Palette(sw, data.get("source", ""), data.get("notes", []))
