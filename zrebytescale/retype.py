"""字の描き直し：正しい字を教えてもらい、つぶれた字の書体・大きさ・位置・傾き・色に合わせて、くっきりした字を置く。

    zrebytescale letter 絵.png -o 出力.png --box 60,24,12,56 --text もう行くのか          縦書き・横書きは、枠の形から決める
    zrebytescale letter 絵.png -o 出力.png --box 40,24,52,60 --text "もう行くのか|本当なの"   何行かある時は、行の切れ目に |（縦書きは右の行から）
    zrebytescale letter 絵.png -o 出力.png --box … --text … --box … --text … --scale 4 --font 書体のフォルダ

つぶれて読めない字は、絵の中にもう情報が無いので、解き直しても戻らない。何と書いてあったかを人が教えれば、残りは絵から決められる：
  1. 紙とインク   枠の中の色を、紙（いちばん多い色）からインクへの割合にする
  2. 合わせる     候補の書体で字を描き、この絵と同じだけぼかして縮め、いちばん重なる大きさ・送り・位置・傾きを探す。最後に 1 字ずつ寄せる
  3. 書体を選ぶ   いちばんよく重なった書体を使う（指定が無ければ、この計算機に入っている書体から）
  4. 色           字の形が決まれば、紙とインクの色は最小二乗で決まる（細い線で薄まっていても、元の濃さが分かる）
  5. 置く         元の字を紙の色で消して、頼まれた大きさの細かさで描く
透明な絵（字だけのセルなど）は、色に透明度を掛けた 4 色ぶんの絵として、同じことをする（紙が「透明」、インクが「不透明な色」になる）。
合い具合（0〜1）が低い時は、字が違うか、近い書体が無い。その時は知らせる。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from . import origin
from .clear import LUMA, soft

EM = 96                              # px：合わせに使う字の細かさ
FINE = 3                             # 合わせは、入力の 3 倍の細かさで描いてから縮める
SURE = .93                           # 合い具合がこれより低ければ、知らせる
SIZES, PITCHES = 12, (1., 1.08, .92, 1.2, 1.4, .82)
BEST = 4                             # くわしく合わせる書体の数
ALIKE = .012                         # 合い具合の差がこれより小さければ、同じ枠の行は、同じ書体にそろえる
WORK = 48                            # px：これより大きな字は、このくらいに縮めて合わせる
METHODS = ("kirei", "kukkiri", "auto", "そのまま")
LAY = set("ー―—−-‐～〜…‥＝：；()（）「」『』【】〈〉《》〔〕{}｛｝[]［］→←")      # 縦書きで、横に寝かせる字
UP = set("、。，．")                 # 縦書きで、右上に寄る字
SMALL = set("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ")
PLACES = {"win32": [r"%WINDIR%\Fonts", r"%LOCALAPPDATA%\Microsoft\Windows\Fonts"], "darwin": ["/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts"],
          "linux": ["/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts"]}


NOTE = "字を描き直した絵です。描き直した所の字は、人が教えた字で、絵から読み取った物ではありません"      # 絵のファイルの説明に書く


class RetypeError(ValueError):
    pass


@dataclass
class Line:
    """1 行ぶんの、合わせた結果"""
    text: str
    tall: bool
    font: tuple[str, int]
    p: np.ndarray                    # 左上 x, y（px）、字の大きさ（横・縦、px）、送り（字の大きさの倍数）、傾き（ラジアン）、斜め
    shift: np.ndarray                # 1 字ずつの寄せ（字の大きさの倍数）
    fit: float = 0.
    weight: float = 0.               # 線の太さの足し引き（字の大きさの倍数。同じ書体が無い時に使う）
    paper: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    ink: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))

    def dict(self) -> dict:
        from .draw.fonts import name_of
        return {"text": self.text, "font": name_of(*self.font), "size": round(float(self.p[2:4].mean()), 1), "fit": round(self.fit, 2), "tall": self.tall}


# ---- 書体

def fonts_in(place: str | os.PathLike | None = None) -> list[tuple[str, int]]:
    """使える書体の並び [(ファイル, 何番目の顔)]。place：書体のファイルか、フォルダ（無ければ、この計算機の書体の置き場所）"""
    from PIL import ImageFont
    if place is not None:
        roots = [Path(place)]
        if not roots[0].exists():
            raise RetypeError(f"書体がありません: {place}")
    else:
        roots = [Path(os.path.expandvars(os.path.expanduser(q))) for q in PLACES.get(sys.platform, PLACES["linux"])]
    out = []
    for r in roots:
        for f in [r] if r.is_file() else sorted(q for q in r.rglob("*") if q.suffix.lower() in (".ttf", ".otf", ".ttc", ".otc")) if r.is_dir() else []:
            for i in range(8 if f.suffix.lower() in (".ttc", ".otc") else 1):
                try:
                    ImageFont.truetype(str(f), 16, index=i)
                except (OSError, ValueError):
                    break
                out.append((str(f), i))
    if not out:
        raise RetypeError("書体が見つかりません。--font で、書体のファイルかフォルダを指定してください")
    return out


@lru_cache(64)
def _face(file: str, index: int, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(file, size, index=index)


@lru_cache(4096)
def _has(file: str, index: int, c: str) -> bool:
    if c.isspace():
        return True
    f = _face(file, index, 32)
    a, none = f.getmask(c), f.getmask("\U0010fffd")
    return a.size[0] * a.size[1] > 0 and (a.size != none.size or bytes(a) != bytes(none))


@lru_cache(2048)
def _glyph(file: str, index: int, c: str, tall: bool, em: int, weight: float = 0.) -> np.ndarray:
    """1 字の板（2 em 四方、字の枠の左上は (em/2, em/2)）。0〜1"""
    from PIL import Image, ImageDraw
    f = _face(file, index, em)
    im = Image.new("L", (2 * em, 2 * em), 0)
    x, y = em / 2, em / 2 + .88 * em
    if tall:
        x += (em - f.getlength(c)) / 2
    ImageDraw.Draw(im).text((x, y), c, 255, f, anchor="ls")
    a = np.asarray(im)
    if weight:                                                           # 境を、外か内へ動かす
        b = np.uint8(a > 127)
        d = np.where(b, cv2.distanceTransform(b, cv2.DIST_L2, 5) - .5, .5 - cv2.distanceTransform(1 - b, cv2.DIST_L2, 5))
        a = np.uint8(np.clip(d + weight * em + .5, 0, 1) * 255)
    if tall and c in LAY:
        a = np.rot90(a, -1)
    elif tall and (c in UP or c in SMALL):
        d = .58 if c in UP else .1
        a = cv2.warpAffine(a, np.float32([[1, 0, d * em], [0, 1, -d * em]]), (2 * em, 2 * em))
    return np.float32(a) / 255


@lru_cache(512)
def _steps(file: str, index: int, text: str, tall: bool) -> np.ndarray:
    """1 字ずつの始まり（字の大きさの倍数）"""
    f = _face(file, index, 64)
    wide = [1. if tall and not c.isascii() else (.5 if c == " " else f.getlength(c) / 64) for c in text]
    return np.cumsum([0.] + wide[:-1])


# ---- 描く

def _place(line, i, step, scale, at, em):
    """板 → 絵（scale 倍、左上 at）の行列"""
    x, y, sx, sy, pitch, turn, slant = line.p
    u, v = (0., step * pitch) if line.tall else (step * pitch, 0.)
    u, v = u + line.shift[i, 0] - .5, v + line.shift[i, 1] - .5          # 板の左上は、字の枠の左上より半字ぶん外
    c, s = np.cos(turn), np.sin(turn)
    A = np.float64([[c, -s], [s, c]]) @ np.float64([[1, slant], [0, 1]]) @ np.diag([sx, sy])
    o = np.float64([x, y]) + A @ (u, v)
    return np.hstack([A / em * scale, ((o - at) * scale - .5 + .5 * (A / em * scale).sum(1))[:, None]])


def ink_of(line: Line, at, size, scale: float, em: int = EM, only=None) -> np.ndarray:
    """字の形（0〜1）。at：左上（入力の px）、size：(幅, 高さ)（入力の px）、scale：細かさ"""
    W, H = int(round(size[0] * scale)), int(round(size[1] * scale))
    out = np.zeros((H, W), np.float32)
    for i, (c, step) in enumerate(zip(line.text, _steps(*line.font, line.text, line.tall))):
        if c.isspace() or only is not None and i not in only:
            continue
        M = _place(line, i, step, scale, np.float64(at), em)
        far = M[:, :2] @ np.float64([[0, 2 * em, 2 * em, 0], [0, 0, 2 * em, 2 * em]]) + M[:, 2:]
        l, t = np.maximum(np.floor(far.min(1)).astype(int), 0)                                       # noqa: E741
        r, b = np.minimum(np.ceil(far.max(1)).astype(int) + 1, (W, H))
        if r <= l or b <= t:
            continue
        M[:, 2] -= (l, t)
        a = _glyph(*line.font, c, line.tall, em, line.weight)
        k = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
        if k < .6:                                                       # 小さく描く時は、先に板をならす（かすれないように）
            a = soft(a, .4 / k)
        out[t:b, l:r] = np.maximum(out[t:b, l:r], cv2.warpAffine(a, M, (int(r - l), int(b - t)), flags=cv2.INTER_LINEAR))
    return out


def _seen(line, at, size, blur, only=None):
    """この絵と同じだけぼかして縮めた、字の形"""
    a = soft(ink_of(line, at, size, FINE, only=only), blur * FINE)
    return cv2.resize(a, (int(size[0]), int(size[1])), interpolation=cv2.INTER_AREA)


# ---- 合わせる

def _solid(rgba) -> np.ndarray:
    """色に透明度を掛けた、4 色ぶんの絵（0〜255）"""
    q = np.float32(rgba)
    return np.dstack([q[..., :3] * (q[..., 3:] / 255), q[..., 3]])


def two_colours(pic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(紙の色, インクの色)：紙は、いちばん多い色"""
    q = np.float32(pic).reshape(-1, pic.shape[2])
    y = q @ LUMA if q.shape[1] == 3 else (q[:, :3] @ LUMA + q[:, 3]) / 2           # 透明 0、不透明な黒 127、不透明な白 255
    n, e = np.histogram(y, 32, (0, 256))
    n = np.convolve(n, (.5, 1, .5), "same")
    i = int(n.argmax())
    paper = np.median(q[(y >= e[max(i - 1, 0)]) & (y <= e[min(i + 2, 32)])], 0)
    far = np.linalg.norm(q - paper, axis=1)
    ink = np.median(q[far >= np.quantile(far, .98)], 0)
    return np.float32(paper), np.float32(ink)


def _share(pic, paper, ink):
    d = ink - paper
    return np.float32(np.clip(((np.float32(pic) - paper) * d).sum(2) / max(float((d * d).sum()), 1.), -.25, 1.25))


def _alike(a, b, w=None):
    """重なり具合（相関、-1〜1）"""
    w = np.ones(a.shape, np.float32) if w is None else w
    n = w.sum() + 1e-6
    a, b = a - (a * w).sum() / n, b - (b * w).sum() / n
    return float((a * b * w).sum() / np.sqrt(max((a * a * w).sum() * (b * b * w).sum(), 1e-9)))


def _rough(g, text, tall, font, blur):
    """大きさ・送りを変えて描き、いちばん重なる場所を探す → 良い順の [(合い具合, 値)]"""
    h, w = g.shape
    step = _steps(*font, text, tall)
    long = float(step[-1]) + 1
    room = 3
    wide = cv2.copyMakeBorder(g, room, room, room, room, cv2.BORDER_REPLICATE)
    out = []
    across, along = (w, h) if tall else (h, w)
    top = min(across * 1.05, along / (1 + .82 * (long - 1)))             # 枠に入る、いちばん大きい字
    for size in np.geomspace(max(top * .45, 4.), max(top, 4.5), SIZES):
        for pitch in PITCHES:
            if size * (1 + (long - 1) * pitch) > along + 2 * room:
                continue
            q = Line(text, tall, font, np.float64([1., 1., size, size, pitch, 0, 0]), np.zeros((len(text), 2)))
            box = (int(np.ceil(size)) + 2, int(np.ceil(size * (1 + (long - 1) * pitch))) + 2)
            box = box if tall else box[::-1]
            if box[0] > wide.shape[1] or box[1] > wide.shape[0]:
                continue
            m = _seen(q, (0, 0), box, blur)
            r = cv2.matchTemplate(wide, m, cv2.TM_CCOEFF_NORMED)
            _, best, _, (x, y) = cv2.minMaxLoc(r)
            p = q.p.copy()
            p[:2] += (x - room, y - room)
            out.append((float(best) * (box[0] * box[1]) ** .08, p))      # 広く重なる方を、少し良しとする
    return sorted(out, key=lambda v: -v[0])


def _refine(g, line, blur, turns):
    """重なりが最大になるよう、七つの値を詰める"""
    h, w = g.shape
    size = float(line.p[2:4].mean())
    m = _seen(line, (0, 0), (w, h), blur)
    near = np.float32(cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(1, int(size * .3))) > .02) + .05            # 字のまわりだけを見る（枠線などを見ない）
    unit = np.float64([.06 * size, .06 * size, .06 * size, .06 * size, .04, .03, .04])
    start = line.p.copy()

    def cost(d):
        line.p = start + d * unit
        if line.p[2] < 3 or line.p[3] < 3:
            return 2.
        return -_alike(_seen(line, (0, 0), (w, h), blur), g, near) + .002 * float((d[5:] ** 2).sum()) + .002 * float((d[2] - d[3]) ** 2)
    o = minimize(cost, np.zeros(7), method="Nelder-Mead", options=dict(maxfev=turns, xatol=.02, fatol=1e-4, initial_simplex=np.vstack([np.zeros(7), np.eye(7) * 1.5])))
    line.p = start + o.x * unit
    line.fit = _alike(_seen(line, (0, 0), (w, h), blur), g, near)
    return line


def _nudge(g, line, blur):
    """1 字ずつ、少しだけ寄せる（字の詰め方は、書体や作り手で違うので）"""
    h, w = g.shape
    size = line.p[2:4]
    steps = _steps(*line.font, line.text, line.tall)
    for _ in range(2):
        for i, c in enumerate(line.text):
            if c.isspace():
                continue
            u, v = (0, steps[i] * line.p[4]) if line.tall else (steps[i] * line.p[4], 0)
            a = np.maximum(np.int32(np.floor(line.p[:2] + (np.float64((u, v)) - .3) * size)), 0)
            b = np.minimum(np.int32(np.ceil(line.p[:2] + (np.float64((u, v)) + 1.3) * size)), (w, h))
            if (b - a < 4).any():
                continue
            part, near = g[a[1]:b[1], a[0]:b[0]], [j for j in (i - 1, i, i + 1) if 0 <= j < len(line.text)]
            was = line.shift[i].copy()

            def cost(d, i=i, a=a, b=b, part=part, near=near, was=was):
                line.shift[i] = d
                return -_alike(_seen(line, a, b - a, blur, near), part) + 1.5 * float((d ** 2).sum())
            o = minimize(cost, was, method="Nelder-Mead", options=dict(maxfev=40, xatol=.005, fatol=1e-4, initial_simplex=was + np.float64([[0, 0], [.07, 0], [0, .07]])))
            line.shift[i] = np.clip(o.x, -.35, .35)
    return line


def fit(pic: np.ndarray, box, text: str, fonts, blur: float, tall: bool | None = None) -> Line:
    """枠 box（左, 上, 幅, 高さ。px）の中の 1 行に、text を合わせる。pic：RGB か、_solid の 4 色ぶん"""
    return fits(pic, box, text, fonts, blur, tall)[0][1]


def fits(pic, box, text, fonts, blur, tall=None, also=()) -> list[tuple[float, Line]]:
    """くわしく合わせた書体の、良い順の [(良さ, 行)]。also：必ず合わせてみる書体"""
    x, y, w, h = (int(q) for q in box)
    part = np.float32(pic[y:y + h, x:x + w])
    less = max(1., min(w, h) / (1.5 * WORK))                             # 大きな字は、縮めてから合わせる
    if less > 1.2:
        part = cv2.resize(part, (max(1, round(w / less)), max(1, round(h / less))), interpolation=cv2.INTER_AREA)
        less, (w, h) = w / part.shape[1], part.shape[1::-1]
        blur = max(blur / less, .3)
    else:
        less = 1.
    text = text.strip()
    fonts = [f for f in fonts if all(_has(*f, c) for c in text)]
    if not text or not fonts:
        raise RetypeError(f"「{text}」の字がそろった書体が見つかりません。--font で指定してください" if text else "--text が空です")
    paper, ink = two_colours(part)
    if np.linalg.norm(ink - paper) < 24:
        raise RetypeError("枠の中に、字らしい濃さの差がありません。--box を確かめてください")
    g = _share(part, paper, ink)
    ways = (h > w * 1.2, ) if tall is None and max(h, w) > 1.6 * min(h, w) and len(text) > 1 else (False, True) if tall is None and len(text) > 1 else (bool(tall),)
    first = []
    for t in ways:
        for f in fonts:
            got = _rough(g, text, t, f, blur)
            first += [(s, Line(text, t, f, p, np.zeros((len(text), 2)))) for s, p in got[:2]]
    if not first:
        raise RetypeError(f"「{text}」が、枠に入りません。--box を確かめてください")
    first.sort(key=lambda v: -v[0])
    keep, seen = [], {}
    for s, q in first:                                                   # 書体ごとに二つまで、良い書体から
        seen[q.font] = seen.get(q.font, 0) + 1
        if seen[q.font] <= 2 and (len(seen) <= 3 * BEST or q.font in list(seen)[:3 * BEST] or q.font in also):
            keep.append(_refine(g, q, blur, 90))
    keep.sort(key=lambda q: -q.fit)
    done, used = [], []
    for q in keep:
        if q.font not in used and (len(used) < BEST or q.font in also):
            used.append(q.font)
            done.append(_colour(part, g, _nudge(g, _refine(g, q, blur, 260), blur), paper, blur))
    for _, q in done:
        q.p[:4] *= less
        q.p[:2] += (x, y)
    return sorted(done, key=lambda v: -v[0])


def together(pic, parts, rows, fonts, blur, tall) -> list[Line]:
    """ひとつの枠の中の行。合い具合がほとんど変わらなければ、同じ書体にそろえる"""
    got, also = [None] * len(rows), []
    for i in sorted(range(len(rows)), key=lambda j: -len(rows[j])):      # 長い行ほど、書体がよく分かる
        got[i] = fits(pic, parts[i], rows[i], fonts, blur, tall, also)
        also += [q.font for _, q in got[i][:2] if q.font not in also]
    each = [{q.font: (g, q) for g, q in row} for row in got]
    both = set.intersection(*(set(e) for e in each))
    lost = {f: [row[0][0] - e[f][0] for row, e in zip(got, each)] for f in both}
    even = min(lost, key=lambda f: sum(lost[f]), default=None)
    if even is not None and max(lost[even]) <= ALIKE:
        return [e[even][1] for e in each]
    return [row[0][1] for row in got]


def _depth(paper, ink) -> tuple[float, bool]:
    """(紙の色から、出せる限りの濃さまでの、どこまで来ているか（1 をこえたら、ありえない濃さ）, 無彩色か)"""
    d = ink - paper
    room = np.where(d < 0, paper, 255 - paper)
    return float((np.abs(d) / np.maximum(room, 24))[np.abs(d) > .3 * np.abs(d).max()].max()), float(np.ptp(np.clip(ink[:3], 0, 255))) < 45


def _colour(part, g, line, paper, blur) -> tuple[float, Line]:
    """形が決まれば、紙とインクの色は最小二乗で決まる。書体が違うと濃さがずれるので、線の太さで合わせる → (良さ, 行)"""
    h, w = g.shape
    best = None
    for weight in (0., -.008, .008, -.016, .016, -.024, -.034):
        line.weight = weight
        m = _seen(line, (0, 0), (w, h), blur)
        fit = _alike(m, g, np.float32(cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2) > .02) + .02)
        m = m[..., None]
        q = np.exp(-((part - paper) ** 2).sum(2, keepdims=True) / (2 * 30. ** 2)) * (m < .05)
        base = (part * q).sum((0, 1)) / q.sum() if q.sum() > 6 else paper
        ink = (m * (part - base * (1 - m))).sum((0, 1)) / max(float((m * m).sum()), 1e-3)
        depth, grey = _depth(base, ink)
        good = fit - .15 * max((.82 if grey else .6) - depth, depth - 1., 0) - .2 * abs(weight)
        if best is None or good > best[0]:
            best = good, weight, fit, base, ink
        if not weight and fit > .985 and .8 < depth < 1.02:                # 書体が合っている：そのまま使う
            break
    good, line.weight, line.fit = best[:3]
    line.paper, line.ink = np.float32(best[3]), np.float32(np.clip(best[4], 0, 255))
    if len(line.ink) == 4:                                                 # 透明度を掛けた色は、透明度をこえない
        line.ink[:3] = np.minimum(line.ink[:3], line.ink[3])
    return good, line


def split(pic: np.ndarray, box, n: int, tall: bool) -> list[tuple[int, int, int, int]]:
    """枠を n 行に分ける（行の間の、いちばん字の無い所で）。縦書きは右の行から"""
    x, y, w, h = (int(q) for q in box)
    if n == 1:
        return [(x, y, w, h)]
    part = np.float32(pic[y:y + h, x:x + w])
    g = np.clip(_share(part, *two_colours(part)), 0, 1).sum(0 if tall else 1)
    long, at = len(g), [0]
    for i in range(1, n):
        m, r = i * long / n, long / n * .4
        a, b = int(max(at[-1] + 3, m - r)), int(min(long - 3, m + r)) + 1
        s = g[a:b] + g.max() * .15 * np.abs(np.arange(a, b) - m) / max(r, 1)
        at.append(a + int(s.argmin()) if len(s) else int(m))
    at.append(long)
    out = [(x + a, y, b - a, h) if tall else (x, y + a, w, b - a) for a, b in zip(at[:-1], at[1:])]
    return out[::-1] if tall else out


# ---- 置く

def _band(line, at, size, scale, more):
    """字の並びの場所（字の墨の四角を、more px だけ広げた所）。0〜1"""
    out = np.zeros((int(round(size[1] * scale)), int(round(size[0] * scale))), np.uint8)
    past = None
    for i, (c, step) in enumerate(zip(line.text, _steps(*line.font, line.text, line.tall))):
        yes = np.argwhere(_glyph(*line.font, c, line.tall, EM, line.weight) > .5)
        if not len(yes):
            continue
        M, grow = _place(line, i, step, scale, np.float64(at), EM), more / line.p[2:4].mean() * EM
        (t, l), (b, r) = yes.min(0) - grow, yes.max(0) + grow                                        # noqa: E741
        q = np.float32(M[:, :2] @ np.float64([[l, r, r, l], [t, t, b, b]]) + M[:, 2:]).T
        for hull in [q] + ([cv2.convexHull(np.vstack([past, q]))[:, 0]] if past is not None else []):                         # 字と字の間も
            cv2.fillConvexPoly(out, np.int32(np.rint(hull * 16)), 255, cv2.LINE_AA, 4)
        past = q
    return np.float32(out) / 255


def _under(part, clear, paper):
    """紙が見えている所から、字の下の紙の色を埋める"""
    w = clear[..., None]
    a, b = part * w, w.copy()
    levels = [(a, b)]
    while min(a.shape[:2]) > 4:
        a, b = cv2.pyrDown(a), cv2.pyrDown(b[..., 0])[..., None]
        levels.append((a, b))
    P = np.broadcast_to(np.float32(paper), levels[-1][0].shape)
    for a, b in levels[::-1]:
        P = cv2.resize(np.float32(P), a.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        P = P + (a - P * b) / np.maximum(b, 1e-3) * np.clip(b * 4, 0, 1)
    return P


def draw(X: np.ndarray, line: Line, k: float, blur: float) -> np.ndarray:
    """k 倍にした絵 X（RGBA）の、元の字を紙の色で消して、描き直す。透明な所のある枠（色が 4 つの行）では、透明度も描き直す"""
    size = line.p[2:4]
    long = (float(_steps(*line.font, line.text, line.tall)[-1]) * line.p[4] + 1.6) * float(size.max())
    pad = 1.2 * size.max() + long * .2 + 4 * blur
    a = np.floor(line.p[:2] - pad).astype(int)
    b = np.ceil(line.p[:2] + (np.float64((1.6 * size[0], long)) if line.tall else np.float64((long, 1.6 * size[1]))) + pad).astype(int)
    H, W = X.shape[:2]
    a, b = np.maximum(a, 0), np.minimum(b, (int(W / k), int(H / k)))
    if (b <= a).any():
        return X
    l, t, r, d = (int(round(q * k)) for q in (*a, *b))                   # noqa: E741
    box, em = ((r - l) / k, (d - t) / k), int(np.clip(2 * size.max() * k, EM, 512))
    new = cv2.resize(ink_of(line, a, box, k * 4, em), (r - l, d - t), interpolation=cv2.INTER_AREA)
    out, clear = X.copy(), len(line.paper) == 4
    part = _solid(X[t:d, l:r]) if clear else np.float32(X[t:d, l:r, :3])
    axis = line.ink - line.paper
    s = ((part - line.paper) * axis).sum(2) / max(float((axis * axis).sum()), 1.)
    mine = np.clip(1.6 - np.linalg.norm(part - line.paper - s[..., None] * axis, axis=2) / 30, 0, 1)                           # 紙とインクの間の色だけを消す（となりの線や絵は残す）
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil((1. + 2.6 * blur) * k)) + 1,) * 2)
    haze = np.clip(1.3 * soft(cv2.dilate(new, ring), .35 * k), 0, 1)      # 元の字のにじみが届く所：うすい所だけを消す
    band = soft(_band(line, a, box, k, .06 * size.mean() + .5 * blur), .2 * k)                                                 # 字の並びの中：全部消す
    under = _under(part, (haze < .02) * mine * np.clip(1 - np.abs(s) / .15, 0, 1), line.paper)
    e = (np.maximum(band, haze * np.clip(2 - np.abs(s) / .15, 0, 1)) * mine)[..., None]
    part = part + (under - part) * e
    part = part + (line.ink - part) * new[..., None]
    if clear:
        a = np.clip(part[..., 3:], 0, 255)
        part = np.dstack([np.where(a >= .5, part[..., :3] * 255 / np.maximum(a, .5), X[t:d, l:r, :3]), a])
    out[t:d, l:r, :part.shape[2]] = np.clip(np.rint(part), 0, 255).astype(X.dtype)
    return out


def _way(pic, box, rows, fonts, blur) -> bool:
    """何行かある時の向き（縦書きなら True）：字の並びの間隔が自然な方。どちらもありうる時は、いちばん長い行を両方で合わせてみる"""
    _, _, w, h = box
    most = max(len(q.strip()) for q in rows)
    odd = {True: abs(np.log(w / len(rows) / (h / most) / 1.4)), False: abs(np.log(h / len(rows) / (w / most) / 1.4))}              # 行の間は、字の送りの 1.4 倍ほど
    if abs(odd[True] - odd[False]) > .7:
        return odd[True] < odd[False]
    i = max(range(len(rows)), key=lambda j: len(rows[j].strip()))
    good = {}
    for way in (True, False):
        try:
            good[way] = fit(pic, split(pic, box, len(rows), way)[i], rows[i], fonts, blur, way).fit
        except RetypeError:
            good[way] = -1.
    return good[True] >= good[False]


def _near(pic, box):
    """枠のまわり（ぼけを読むのに、少なくとも 48 px 角）"""
    (x, y, w, h), (H, W) = box, pic.shape[:2]
    a, b = max(6, (49 - w) // 2), max(6, (49 - h) // 2)
    l, t = max(min(x - a, W - 48), 0), max(min(y - b, H - 48), 0)                    # noqa: E741
    return pic[t:max(y + h + b, 48), l:max(x + w + a, 48)]


def redraw(rgba: np.ndarray, spots, k: float = 1., method: str | None = None, font=None, tall: bool | None = None,
           strength: float = 100., bokeh: str = "直す", clear=None, marks: list | None = None) -> tuple[np.ndarray, list[Line]]:
    """(k 倍にして、字を描き直した RGBA, 合わせた行)。spots：[(枠 (左, 上, 幅, 高さ), 正しい字（行の切れ目は |）)]。
    method：字の外の描き方（kirei・kukkiri・auto・そのまま。省くと、1 倍はそのまま、拡大は kirei）。strength・bokeh・clear は、folder と同じ。
    marks：渡すと、字を描いた所（返す絵と同じ大きさの bool）を足す"""
    from .clear import read
    if not 1 <= k <= 8:
        raise RetypeError("倍率は 1〜8 です")
    method = method or ("そのまま" if k == 1 else "kirei")
    if method not in METHODS:
        raise RetypeError(f"--method は {'・'.join(METHODS)} です")
    if method != "kukkiri" and (strength != 100 or bokeh != "直す"):
        raise RetypeError("--strength と --bokeh は、--method kukkiri と一緒に使います")
    if clear and k == 1 and method in ("auto", "そのまま"):
        raise RetypeError("--from は、拡大する時か、--method kirei・kukkiri と一緒に使います")
    if not spots:
        raise RetypeError("--box と --text で、描き直す所と正しい字を指定してください")
    fonts, lines, spread = fonts_in(font), [], []
    for box, text in spots:
        pic = rgba[..., :3]
        seen = _near(rgba, box)
        if (seen[..., 3] < 255).any():                                                # 透明な絵：ぼけは、濃さの違う紙に載せて読む
            pic = _solid(rgba)
            y = _near(pic, box)
            dark = float((y[..., :3] @ LUMA).sum()) < .5 * float(y[..., 3].sum())
            seen = y[..., :3] + (255 - y[..., 3:]) * dark
        blur = read(np.float32(seen[..., :3])).blur                                   # 字のぼけは、字のまわりだけから読む（絵のほかの所は、くっきりしていることがある）
        rows = [q for q in text.replace("\\n", "|").replace("\n", "|").split("|") if q.strip()]
        if not rows:
            raise RetypeError("--text が空です")
        way = _way(pic, box, rows, fonts, blur) if tall is None and len(rows) > 1 else tall
        got = together(pic, split(pic, box, len(rows), bool(way)), rows, fonts, blur, way)
        lines, spread = lines + got, spread + [blur] * len(got)
    size = (int(round(rgba.shape[1] * k)), int(round(rgba.shape[0] * k)))
    if method == "kirei" and not clear:
        from .kirei import enlarge
        big = enlarge(rgba, size)[0]
    elif k == 1 and method in ("auto", "そのまま"):
        big = rgba.copy()
    else:
        from .draw.enlargefolder import one
        big = one(rgba, k, "auto" if method == "そのまま" else method, strength=strength, bokeh=bokeh, clear=clear)[0]
    ground = big
    for q, blur in zip(lines, spread):
        big = draw(big, q, k, blur)
    if marks is not None:
        marks.append((big != ground).any(2))
    return big, lines


def run_cli(a) -> int:
    from .crop import CropError, box_of
    from .draw import picfile as PF
    from .draw.enlargefolder import FolderError, pictures
    try:
        clear = [f for f, _ in pictures(a.clear)] if a.clear else None
        if PF.covers([a.out, *([origin.beside(a.out)] if a.map else [])], [a.item, *(clear or [])]):
            raise RetypeError("出力が、元の絵か、はっきりした絵と同じです。別の名前にしてください")
        if len(a.box or []) != len(a.text or []):
            raise RetypeError("--box と --text は、同じ数だけ並べてください")
        (rgba, info), marks = PF.read(a.item), []
        spots = [(box_of(b, rgba.shape[1::-1]), t) for b, t in zip(a.box or [], a.text or [])]
        big, lines = redraw(rgba, spots, a.scale, a.method, a.font, {"縦": True, "横": False}.get(a.direction), a.strength, a.bokeh, clear, marks)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        PF.write(a.out, big, replace(info, note=NOTE if a.out.suffix.lower() in PF.NOTED else None, grown=info.grown * big.shape[1] / rgba.shape[1]))
        if a.map:
            o = origin.trace(rgba, big, clear=clear, given=marks[0])
            o.write(origin.beside(a.out))
    except (RetypeError, CropError, FolderError, PF.PicFileError, OSError) as error:
        print(f"letter: {error}")
        return 2
    for q in lines:
        t = q.dict()
        print(f"  {t['text']}　{t['font']}　{t['size']} px　{'縦' if t['tall'] else '横'}　合い具合 {t['fit']:.2f}" + ("　← 低めです。字・書体・枠のどれかが違うかもしれません（書体は --font で指定できます）" if q.fit < SURE else ""))
    print(f"{len(lines)} 行を描き直しました　{big.shape[1]}×{big.shape[0]} px　→ {a.out}")
    if a.map:
        print(f"由来：{origin.told(o.shares())}　→ {origin.beside(a.out)}")
    return 0


def arguments(p) -> None:
    p.add_argument("item", type=Path, help="絵")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く絵")
    p.add_argument("--box", action="append", help="字のある所：左,上,幅,高さ（px か %%）。字のまわりに 1〜3 px の余りを付けて囲む。何か所でも並べられる")
    p.add_argument("--text", action="append", help="そこに書いてある、正しい字。何行かある時は、行の切れ目に |（縦書きは右の行から）")
    p.add_argument("--scale", type=float, default=1., help="倍率（1〜8、既定 1：大きさはそのまま、字だけ描き直す）")
    p.add_argument("--method", choices=METHODS, help="字の外の描き方。省くと、1 倍はそのまま、拡大する時は kirei")
    p.add_argument("--strength", type=float, default=100., help="--method kukkiri の、線を引き直す強さ（0〜100、既定 100）")
    p.add_argument("--bokeh", choices=("直す", "残す"), default="直す", help="--method kukkiri の、最初からぼけている背景の扱い")
    p.add_argument("--map", action="store_true", help=origin.HELP)
    p.add_argument("--from", dest="clear", type=Path, nargs="+", metavar="はっきりした絵", help="同じ物を描いた、はっきりした絵。字のほかの細部を、そこから借りる")
    p.add_argument("--font", type=Path, help="使う書体のファイルか、フォルダ（省くと、この計算機に入っている書体から選ぶ）")
    p.add_argument("--direction", choices=("自動", "縦", "横"), default="自動", help="書く向き（既定：枠の形から決める）")
