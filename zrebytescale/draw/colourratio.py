# 元：長編制作デスク v2.14 anime/colourratio.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""How much of each colour is where: measured, not changed (色の割合の測定 段階 1, plan 2-1, 2026-12-02).

    python -m anime colour-ratio measure <picture> [--palette pal.json] [--box x0,y0,x1,y1] [-o report.json]
    python -m anime colour-ratio compare <original> <other> [--palette pal.json] [--box …] [--other-box …]
                                  [-o report.json] [--mask marks.png]
    python -m anime colour-ratio parts <original> [<other>] [--parts parts.json]    (inside each part: partratio.py)
    python -m anime colour-ratio watch <original> [<other>] (--colour #rrggbb | --pick x,y)   (colourwatch.py)
    python -m anime colour-ratio lines <A> <B> [--end C]      (where every line went: linemove.py)
    python -m anime colour-ratio bones <A> <B> --parts a.json (colours along bone and outline: bonecolour.py)
    python -m anime colour-ratio predict <A> <C> --parts a.json (lines between two keys: linepredict.py)
    python -m anime colour-ratio repair <original> <enlarged> -o fixed.png [--sources lanczos,layers,drawn]

The question an enlargement (or an in-between, or a redrawing) leaves: is every colour still where it belongs, in
the same amount, in the same pieces? A picture looked at as a whole hides a colour that moved from one side to the
other, or one area broken in three. So the colours are those of the original (its palette, or one given), and
each picture is described in shares of its own size, so a picture twice or four times as large is compared as it is:

  per colour   share of the drawn pixels, centre of mass (x, y as shares of the picture), the shares in the upper,
               lower, left and right halves, ten bands across x and across y, the box it lies in, its share of
               every cell of an 8 × 8 grid, and its pieces (areas of connected pixels larger than PIECE of the
               drawn area: their number and the largest one's share)
  left out     transparent pixels (in compare, where the original is transparent; a drawn pixel gone transparent is
               a "hole" finding, and drawing where the original is clear is a "spill"), pixels no palette colour
               is near (soft edges and gradients: "between"), each with its area and why; in compare also a rim of
               one original pixel on both sides of every colour border, where an enlargement may rightly put the
               border a little differently
  compare      the other picture's colours are brought to the original's size (each original pixel takes the colour
               most of its pixels have); colours within ΔE SAME of each other are judged as one family; the measures
               are taken on the same pixels of both (the left-out ones out of both); the differences found, each with the colour, the numbers and where:
                 area      the share changed by more than AREA_ABS and AREA_REL of itself
                 position  the centre of mass moved more than MOVE of the diagonal, or a grid cell's share changed
                           by more than CELL
                 split     more pieces than the original had (an area broken)
                 lost      a colour of the original almost gone (under LOST of its share)
               and the places (--mask: the original with the differing pixels marked), as boxes with from → to
               colours. Nothing is repaired here and no picture is changed; the same inputs give the same report.

repair (2-2): only the places that differ are put back, from the original's own structure. The original is enlarged
to the other's size in each of the SOURCES ways (a plain smooth one with clear pixels kept clear, the layers way,
the redrawn way); for every differing place (and drawing that spilled onto clear) the way that differs least there
is laid in, PAD original px round it, and kept only if the place then differs less than before. The measuring
leaves out the rim at colour borders and the small places, so from a place taken the damage is also followed on the
enlarged picture itself: pixels apart from the way used (FAINT and wider than 2 px, or covered against clear),
joined to the
place, as far as REACH original px. Then, within NEAR original px of what was put back, spots the measuring
cannot see (a narrow strip between two lines) are taken too when they are visibly apart from every one of the ways
and at least PLACE original px large. Every other pixel of the enlargement is left as it was, byte for byte.
Remnants 1–2 px wide may stay along edges. What is white or clear in the original comes back white or
clear: the original is the truth, nothing is invented, and the enlarged picture is written to a new file. The
report gives the numbers before and after and, per place, which way was used or that none was better.

What it does not do: judge which of two differing pictures is right, or compare pictures whose content moved on
purpose (an in-between of a moving arm differs by design: compare the same view of the same content, or the part's
own box in each). Part masks, line-to-colour distances and shadows are stage 2 (plan 2-3).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import palette as PA

GRID = 8
BANDS = 10
PIECE = 0.0002          # a piece smaller than this share of the drawn area is not counted
AREA_ABS = 0.003        # share of the drawn area a colour may change by …
AREA_REL = 0.08         # … and of its own share: both must be passed
MOVE = 0.01             # centre of mass, as a share of the diagonal
CELL = 0.08             # a grid cell's share of the colour
LOST = 0.35             # under this part of its own share, a colour is lost
LEAST = 0.001           # colours smaller than this share of the drawn area are listed, not judged
PLACE = 12              # px: smaller differing places are not listed
SAME = 9.0              # ΔE: colours this close are one family when judging (dark hair's own tones swap pixels)


class RatioError(ValueError):
    pass


def palette_for(original: np.ndarray, path: Path | None = None) -> PA.Palette:
    if path:
        return PA.load(Path(path))
    try:
        return PA.extract([original])
    except PA.PaletteError as error:
        raise RatioError(str(error))


def labels(img: np.ndarray, pal: PA.Palette) -> np.ndarray:
    """Per pixel: the palette colour's index, PA.NONE where transparent, PA.BETWEEN where no colour is near."""
    idx, _ = PA.label(img, pal)
    return idx.astype(np.int32)


def _pieces(mask: np.ndarray, least: int) -> list[int]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return sorted((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= least),
                  reverse=True)


def describe(lab: np.ndarray, pal: PA.Palette, usable: np.ndarray | None = None) -> dict:
    """The measures of every colour on a label map. usable: the pixels compared (default: every drawn one)."""
    h, w = lab.shape
    drawn = lab != PA.NONE
    use = drawn if usable is None else usable & drawn
    total = int(use.sum())
    if not total:
        raise RatioError("比べられる画素がありません")
    least = max(2, int(PIECE * total))
    ys = (np.arange(h)[:, None] + 0.5) / h
    xs = (np.arange(w)[None, :] + 0.5) / w
    cy = np.minimum((ys * GRID).astype(int), GRID - 1)
    cx = np.minimum((xs * GRID).astype(int), GRID - 1)
    cell = np.broadcast_to(cy, lab.shape) * GRID + np.broadcast_to(cx, lab.shape)
    cell_total = np.bincount(cell[use], minlength=GRID * GRID)
    colours = {}
    for i, s in enumerate(pal.swatches):
        m = use & (lab == i)
        n = int(m.sum())
        c = {"rgb": list(s.rgb), "part": s.part, "share": round(n / total, 6), "px": n}
        if n:
            yy, xx = np.nonzero(m)
            u, v = (xx + 0.5) / w, (yy + 0.5) / h
            c["centre"] = [round(float(u.mean()), 4), round(float(v.mean()), 4)]
            c["halves"] = {"upper": round(float((v < 0.5).mean()), 4), "lower": round(float((v >= 0.5).mean()), 4),
                           "left": round(float((u < 0.5).mean()), 4), "right": round(float((u >= 0.5).mean()), 4)}
            c["bands_x"] = [round(float(b), 4) for b in np.histogram(u, bins=BANDS, range=(0, 1))[0] / n]
            c["bands_y"] = [round(float(b), 4) for b in np.histogram(v, bins=BANDS, range=(0, 1))[0] / n]
            c["box"] = [round(float(u.min()), 4), round(float(v.min()), 4), round(float(u.max()), 4), round(float(v.max()), 4)]
            grid = np.bincount(cell[m], minlength=GRID * GRID) / np.maximum(cell_total, 1)
            c["grid"] = [round(float(g), 4) for g in grid]
            p = _pieces(m, least)
            c["pieces"] = len(p)
            c["largest_piece"] = round(p[0] / n, 4) if p else 0.0
        colours[str(i)] = c
    out = {"size": [w, h], "drawn_px": int(drawn.sum()), "compared_px": total,
           "left_out": {"transparent": int((~drawn).sum()),
                        "between": int((use & (lab == PA.BETWEEN)).sum())},
           "colours": colours}
    return out


def to_size(lab: np.ndarray, size: tuple[int, int], colours: int) -> np.ndarray:
    """A label map brought to size (w, h): each new pixel takes the label most of its pixels have."""
    w, h = size
    if lab.shape == (h, w):
        return lab
    keys = [PA.NONE, PA.BETWEEN] + list(range(colours))
    best = np.full((h, w), -1.0, np.float32)
    out = np.full((h, w), PA.NONE, np.int32)
    interp = cv2.INTER_AREA if lab.shape[0] >= h else cv2.INTER_LINEAR
    for k in keys:
        part = cv2.resize((lab == k).astype(np.float32), (w, h), interpolation=interp)
        take = part > best + 1e-6
        best[take] = part[take]
        out[take] = k
    return out


def borders(lab: np.ndarray, width: int = 1) -> np.ndarray:
    """The pixels within `width` of a change of label."""
    edge = np.zeros(lab.shape, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    edge[1:] |= lab[1:] != lab[:-1]
    edge[:-1] |= lab[1:] != lab[:-1]
    if width > 1:
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((2 * width - 1, 2 * width - 1), np.uint8)) > 0
    return edge


def families(pal: PA.Palette, share: dict[int, int]) -> np.ndarray:
    """Per colour: the colour that stands for its family (colours within SAME of each other), the most seen one."""
    lab = pal.lab
    n = len(lab)
    group = list(range(n))

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(lab[i] - lab[j])) < SAME:
                group[root(j)] = root(i)
    heads: dict[int, int] = {}
    for i in range(n):
        r = root(i)
        if r not in heads or share.get(i, 0) > share.get(heads[r], 0):
            heads[r] = i
    return np.array([heads[root(i)] for i in range(n)], np.int32)


def _remap(lab: np.ndarray, fam: np.ndarray) -> np.ndarray:
    out = lab.copy()
    m = lab >= 0
    out[m] = fam[lab[m]]
    return out


def _name(pal, k: int) -> str:
    if k == PA.NONE:
        return "透明"
    if k == PA.BETWEEN:
        return "中間色"
    s = pal.swatches[k]
    return f"{s.part or '色' + str(k)} #{s.rgb[0]:02x}{s.rgb[1]:02x}{s.rgb[2]:02x}"


def compare(original: np.ndarray, other: np.ndarray, pal: PA.Palette) -> dict:
    """The differences of `other` from `original` in colour amounts, places and pieces; see the module's text."""
    a = labels(original, pal)
    h, w = a.shape
    ratio = other.shape[1] / w, other.shape[0] / h
    if abs(ratio[0] / ratio[1] - 1) > 0.02:
        raise RatioError(f"縦横の比が違います（{w}×{h} と {other.shape[1]}×{other.shape[0]}）。同じ範囲を切り出して比べてください")
    b = to_size(labels(other, pal), (w, h), len(pal.swatches))
    counts = {i: int((a == i).sum()) for i in range(len(pal.swatches))}
    fam = families(pal, counts)
    a, b = _remap(a, fam), _remap(b, fam)
    drawn = a != PA.NONE
    left_out = {"透明（元の絵）": int((~drawn).sum()),
                "中間色（どちらか）": int((drawn & ((a == PA.BETWEEN) | (b == PA.BETWEEN))).sum())}
    rim = borders(a) & borders(b, 2)
    core = drawn & (a != PA.BETWEEN) & (b != PA.BETWEEN) & ~rim       # a pixel gone clear stays in: it is a hole
    left_out["色の境目の 1px"] = int((drawn & rim).sum())
    da, db = describe(a, pal, core), describe(b, pal, core)       # the same pixels of both: no soft edges
    diag = float(np.hypot(1, 1))
    findings = []
    least = max(PLACE, int(0.001 * drawn.sum()))
    holes = int((core & (b == PA.NONE)).sum())
    if holes >= least:
        findings.append({"kind": "hole", "colour": None, "note": f"描いてあった所が抜けて透明になった（{holes} px・比べた画素の {holes / max(core.sum(), 1):.2%}）"})
    spill = int(((~drawn) & (b != PA.NONE) & ~borders(a, 2)).sum())
    if spill >= least:
        findings.append({"kind": "spill", "colour": None, "note": f"元は透明の所にはみ出した（{spill} px）"})
    for key, x in da["colours"].items():
        y = db["colours"][key]
        i = int(key)
        if x["share"] < LEAST:
            continue
        name = _name(pal, i)
        if y["share"] < LOST * x["share"]:
            findings.append({"kind": "lost", "colour": i, "note": f"{name}：ほとんど消えた（{x['share']:.2%} → {y['share']:.2%}）"})
            continue
        gap = y["share"] - x["share"]
        if abs(gap) > AREA_ABS and abs(gap) > AREA_REL * x["share"]:
            findings.append({"kind": "area", "colour": i,
                             "note": f"{name}：面積が {x['share']:.2%} → {y['share']:.2%}（{'増えた' if gap > 0 else '減った'}）"})
        move = float(np.hypot(y["centre"][0] - x["centre"][0], y["centre"][1] - x["centre"][1])) / diag
        grid = np.abs(np.array(y["grid"]) - np.array(x["grid"]))
        k = int(grid.argmax())
        if move > MOVE or grid[k] > CELL:
            findings.append({"kind": "position", "colour": i, "move": round(move, 4), "cell": [k % GRID, k // GRID],
                             "note": f"{name}：場所が変わった（重心 {move:.1%}・升目 左から {k % GRID + 1} 上から {k // GRID + 1} で "
                                     f"{x['grid'][k]:.0%} → {y['grid'][k]:.0%}）"})
        if y["pieces"] > x["pieces"] and (y["pieces"] - x["pieces"] >= 2 or y["largest_piece"] < x["largest_piece"] - 0.05):
            findings.append({"kind": "split", "colour": i,
                             "note": f"{name}：塊が {x['pieces']} → {y['pieces']}（一番大きい塊 {x['largest_piece']:.0%} → {y['largest_piece']:.0%}）"})
    wrong = core & (a != b)
    wrong = cv2.morphologyEx(wrong.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    n, comp, stats, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8), connectivity=8)
    places = []
    for j in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[j])
        if area < PLACE:
            continue
        m = comp == j
        fr = int(np.bincount(a[m] + 2).argmax()) - 2
        to = int(np.bincount(b[m] + 2).argmax()) - 2
        places.append({"box": [x, y, x + bw, y + bh], "px": area, "from": _name(pal, fr), "to": _name(pal, to)})
    places.sort(key=lambda p: -p["px"])
    share_wrong = float(wrong.sum() / max(core.sum(), 1))
    return {"scale": round(float(ratio[0]), 3), "compared_px": int(core.sum()), "left_out": left_out,
            "differing_share": round(share_wrong, 5), "findings": findings, "places": places[:50],
            "place_count": len(places), "original": da, "other": db,
            "verdict": "pass" if not findings and not places else "differs", "_mask": wrong}


SOURCES = ("lanczos", "layers", "drawn")
PAD = 2                 # original px round a differing place that are taken with it (the border pixels left out)
STRONG = 40             # of 255: colour (weighted by cover) this far from the way used is visibly different
FAINT = 16              # of 255: … and this far is enough when followed from a found place (a pale tint left on skin)
HOLE = 160              # of 255: cover this far from the way used is a hole or a spill, however thin
REACH = 48              # original px a damage is followed from a found place
NEAR = 48               # original px round what was put back in which spots unlike every way are taken too


def plain_enlarged(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A smooth (Lanczos) enlargement with the clear pixels' colour kept out of the edges (premultiplied)."""
    a = img[..., 3:4].astype(np.float32) / 255
    pre = np.dstack([img[..., :3].astype(np.float32) * a, img[..., 3].astype(np.float32)])
    big = cv2.resize(pre, size, interpolation=cv2.INTER_LANCZOS4)
    al = np.clip(big[..., 3], 0, 255)
    rgb = np.where(al[..., None] > 0.5, big[..., :3] / np.maximum(al[..., None] / 255, 1e-3), 0)
    return np.ascontiguousarray((np.dstack([np.clip(rgb, 0, 255), al]) + 0.5).astype(np.uint8))


def _way(name: str, original: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if name == "lanczos":
        return plain_enlarged(original, size)
    if name == "layers":
        from . import layered
        pic = layered.enlarge_layers(original, size=size).picture
    elif name == "drawn":
        from . import drawing
        pic = drawing.enlarge(original, size=size).picture
    else:
        raise RatioError(f"戻し方は {'・'.join(SOURCES)} のどれか: {name}")
    pic = np.asarray(Image.fromarray(np.clip(np.asarray(pic), 0, 255).astype(np.uint8)).convert("RGBA"))
    if (pic.shape[1], pic.shape[0]) != size:
        pic = cv2.resize(pic, size, interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(pic)


def _wrong(original: np.ndarray, other: np.ndarray, pal: PA.Palette):
    """(differing mask at the original's size: the report's, plus drawing spilled onto clear; the report)."""
    r = compare(original, other, pal)
    a = labels(original, pal)
    b = to_size(labels(other, pal), (a.shape[1], a.shape[0]), len(pal.swatches))
    spill = (a == PA.NONE) & (b != PA.NONE) & ~borders(a, 2)
    spill = cv2.morphologyEx(spill.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    return r["_mask"] | spill, r


def _apart(x: np.ndarray, y: np.ndarray, least: int = STRONG) -> np.ndarray:
    """Where two enlargements are visibly apart: wider than the 1–2 px by which sharp and smooth edges differ,
    or one covered and the other clear."""
    def pre(p):
        p = p.astype(np.float32)
        return np.dstack([p[..., :3] * p[..., 3:] / 255, p[..., 3]])
    d = np.abs(pre(x) - pre(y))
    wide = cv2.morphologyEx((d.max(2) > least).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return wide | (d[..., 3] > HOLE)


def _follow(seed: np.ndarray, damage: np.ndarray, steps: int) -> np.ndarray:
    """seed grown through damage, `steps` px at the most, with 1 px more for the soft fringe."""
    out = seed.copy()
    ys, xs = np.nonzero(seed)
    if not len(ys):
        return out
    y0, y1 = max(0, ys.min() - steps - 1), min(seed.shape[0], ys.max() + steps + 2)
    x0, x1 = max(0, xs.min() - steps - 1), min(seed.shape[1], xs.max() + steps + 2)
    kernel = np.ones((3, 3), np.uint8)
    d = damage[y0:y1, x0:x1]
    start = (seed & damage)[y0:y1, x0:x1]
    region = start.copy()
    for _ in range(steps):
        grown = (cv2.dilate(region.astype(np.uint8), kernel) > 0) & d
        if np.array_equal(grown, region):
            break
        region = grown
    if region.any():
        out[y0:y1, x0:x1] |= cv2.dilate(region.astype(np.uint8), kernel) > 0
    return out


def repair(original: np.ndarray, other: np.ndarray, pal: PA.Palette, sources=SOURCES) -> dict:
    """{"picture", "before", "after", "places": [{"box", "px", "way", "left"}], "changed": mask at the other's size}."""
    wrong, before = _wrong(original, other, pal)
    size = (other.shape[1], other.shape[0])
    out = np.ascontiguousarray(other.copy())
    changed = np.zeros(other.shape[:2], bool)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8), connectivity=8)
    spots = [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= PLACE]
    places = []
    if spots:
        ways = {name: _way(name, original, size) for name in sources}
        still = {name: _wrong(original, pic, pal)[0] for name, pic in ways.items()}
        kernel = np.ones((2 * PAD + 1, 2 * PAD + 1), np.uint8)
        apart = {}
        reach = max(1, int(round(REACH * size[0] / wrong.shape[1])))
        for j in sorted(spots, key=lambda j: -stats[j, cv2.CC_STAT_AREA]):
            x, y, bw, bh, area = (int(v) for v in stats[j])
            around = cv2.dilate((comp == j).astype(np.uint8), kernel) > 0
            now = int((wrong & around).sum())
            best = min(sources, key=lambda k: int((still[k] & around).sum()))
            then = int((still[best] & around).sum())
            rec = {"box": [x, y, x + bw, y + bh], "px": area, "way": None, "left": now}
            if then < now:
                big = cv2.resize(around.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                if best not in apart:
                    apart[best] = _apart(other, ways[best], FAINT)
                big = _follow(big, apart[best], reach)
                out[big] = ways[best][big]
                changed |= big
                rec.update(way=best, left=then)
            places.append(rec)
    used = [p["way"] for p in places if p["way"]]
    if used:
        scale = size[0] / wrong.shape[1]
        fill = ways[max(sources, key=used.count)]
        every = [ways[k] if k in ways else _way(k, original, size) for k in SOURCES]
        unlike = np.logical_and.reduce([_apart(out, pic) for pic in every])
        near = cv2.distanceTransform((~changed).astype(np.uint8), cv2.DIST_L2, 3) <= NEAR * scale
        n, comp, stats, _ = cv2.connectedComponentsWithStats(unlike.astype(np.uint8), connectivity=8)
        for j in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[j])
            spot = comp == j
            if area < PLACE * scale * scale or not (spot & near).any():
                continue
            big = cv2.dilate(spot.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            out[big] = fill[big]
            changed |= big
            places.append({"box": [int(x / scale), int(y / scale), int(np.ceil((x + bw) / scale)),
                                   int(np.ceil((y + bh) / scale))], "px": int(round(area / scale ** 2)),
                           "way": max(sources, key=used.count), "left": 0, "beside": True})
    after = compare(original, out, pal)
    return {"picture": out, "changed": changed, "places": places, "before": before, "after": after}
