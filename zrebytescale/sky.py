"""望遠鏡の写真の重ね：同じ空を写した何枚〜何百枚から、暗い星と、1 枚には写りきらない細かさを取り戻す。何も描き足さない。

  1. 読む       1 枚ずつ、空の明るさ・雑音・星の場所と明るさ・空のぼけ（Moffat の形）を読む
  2. 合わせる   星の並びから、どの写真が、基準の写真からどれだけずれ・回っているかを、画素より細かく測る。うす雲の濃さは、星の明るさから
  3. 解く       「ずらして、ぼかして、画素に区切ると、どの写真にもなる」空を、最小二乗で解く。波に分けると、k 倍の細かさでも、
                波ごとに k² 個の数の小さな連立方程式になるので、写真は 1 枚ずつ読んで足すだけでよい（何百枚でもメモリは増えない）
  4. 除く       解いた空と食い違う画素（宇宙線・人工衛星・熱い画素）は使わず、もう一度解く
  5. 仕上げる   決まった太さの、まん丸のぼけ（ガウス形）で見た空にして出す。写真で決まらない細かさは出さない

1 は skyread.py、2 は skymatch.py、3〜5 の計算は skysolve.py、星の表は skylist.py にあり、ここで全体をつなぐ。

どの写真もそのままの数値に足し算と掛け算をするだけなので、明るさは元の写真と比べられ、写っていない星は作られない。
考え方の元：Tsai & Huang 1984（波ごとの連立）、Zackay & Ofek 2017（ぼけの違う写真の、いちばん良い足し方）。式から書いた物で、他のコードは使っていない。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import fft as FT

from .skylist import _near, _soft, catalogue
from .skymatch import _evened, _from, _hot, _pairs, _plane, _span, _union, level, together
from .skyread import FINE, Seen, SkyError, _Stamp, _brim, _curve, _field, _seen, _share, _wide, lonely, read, scars
from .skysolve import THIN, _Sum, _Waves, _beams, _covers, _grain, _held, _known, _lift, _round, finest

CORE, EDGE = 192, 32     # px：一度に解く場所の大きさと、まわりの余白
BEND = .03               # px：場所の中でのずれの違いがこれより大きければ、写真を回して揃えてから使う
CALM = .3                # そのなめらかさの強さ
SLIM = 2.                # px：星の太さがこれより細い写真は、画素が粗くて、回して揃えると細かさが壊れる
WRONG = .3               # 同じ所で、この割合より多くの写真を捨てたら、見当の方を疑う
MIDDLE = 9               # はじめの見当に使う写真の数


@dataclass
class Done:
    picture: np.ndarray                       # (h*k, w*k, 色)：基準の写真と同じ数値（1 画素あたりの明るさ）
    error: np.ndarray                         # 同じ形：1 点ごとの雑音の見込み
    used: np.ndarray                          # (h*k, w*k)：使えた写真の枚数
    score: np.ndarray                         # (h*k, w*k)：そこに星が 1 つあるとした時の「雑音の何倍」
    fwhm: float                               # px（元の画素）：仕上げのぼけの太さ
    stars: list = field(default_factory=list)
    seen: list = field(default_factory=list)
    at: int = 0
    corner: tuple = (0, 0)                    # 絵の左上が、基準の写真のどこか（横, 縦。元の画素）。基準の写真の範囲だけなら 0, 0
    cover: np.ndarray | None = None           # (h*k, w*k)：広い空で、その場所を写した写真の枚数（0 は、1 枚も写していない所）


def _tiles(n: int) -> list[int]:
    many = max(1, int(np.ceil(n / CORE)))
    return [round(i * n / many) for i in range(many + 1)]


def _stars_only(size: tuple, p: np.ndarray, f: np.ndarray, shape: tuple, box: float, real=None, field=None) -> np.ndarray:
    """星だけの絵。real：(6, n, n) の食い違い、field：星ごとの、その 6 項の値"""
    half, out = int(np.clip(np.ceil(5 * shape[0]), 8, 28)), np.zeros(size, np.float32)
    keep = ((p > -half) & (p < np.float64(size[::-1]) + half)).all(1)
    p, f = p[keep], f[keep]
    if not len(p):
        return out
    st = _Stamp(np.zeros((9, 9)), np.full((1, 2), 4.), half, np.zeros((9, 9), bool), 1., box)
    near = np.rint(p).astype(int)
    v = st.model(shape, p - near)[0]
    if real is not None:
        field = field[keep]
        for k, e in enumerate(real):
            if e.any():
                st.known = shape, st.sheet(e)
                v = v + st.model(shape, p - near)[0] * field[:, k, None, None]
        v = v / (1 + field @ real.sum((1, 2)) / FINE ** 2)[:, None, None]
    for (x, y), a in zip(near, v * f[:, None, None]):
        y0, x0, y1, x1 = max(y - half, 0), max(x - half, 0), min(y + half + 1, size[0]), min(x + half + 1, size[1])
        if y1 > y0 and x1 > x0:
            out[y0:y1, x0:x1] += a[y0 - y + half:y1 - y + half, x0 - x + half:x1 - x + half]
    return out


def _turned(s: Seen, a: np.ndarray, size: tuple, known: np.ndarray) -> tuple:
    """写真から、どの写真にもある星 known（基準の座標の x, y, 明るさ）を引く。さらに、場所の中でずれが大きく違う写真（回っている・大きさが違う）は、
    揃える：(星を引いた写真, 引いた星, 動き, ぼけ)。

    画素より細い星は、補間で動かしても、波で解いても、写しきれない細かさが縦横の筋になる。星は式のまま引いて、式のまま戻す"""
    hot, a = np.isposinf(a), _seen(a)
    M, far = s.move, (CORE / 2 + EDGE) * 1.4
    here = known[:, :2] @ M[:, :2].T + M[:, 2]
    field = _field(here, size)
    here = here + _curve(s, known[:, :2], size)
    f, limit = known[:, 2] * s.clear, .12 if s.shape[0] < SLIM else BEND
    if np.linalg.norm(M[:, :2] - np.eye(2), 2) * far <= limit:
        star = _stars_only(a.shape, here, f, s.shape, s.box, s.real, field)
        return _filled(a - star, hot, here), star, M, s.shape
    c = (np.float64(size[::-1]) - 1) / 2
    q = int(np.rint(np.arctan2(M[1, 0], M[0, 0]) / (np.pi / 2))) % 4     # 直角の分は、画素を並べ替えるだけ（1 画素も変わらない）
    if q:
        h, w = a.shape
        a, hot = np.ascontiguousarray(np.rot90(a, q)), np.ascontiguousarray(np.rot90(hot, q))
        R = np.float64({1: [[0, 1, 0], [-1, 0, w - 1]], 2: [[-1, 0, w - 1], [0, -1, h - 1]], 3: [[0, -1, h - 1], [1, 0, 0]]}[q])
        M, here = (np.vstack([R, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2], here @ R[:, :2].T + R[:, 2]
    real = None if s.real is None else np.rot90(s.real, q, (1, 2))
    shape = (*s.shape[:3], s.shape[3] - q * np.pi / 2)
    star = _stars_only(a.shape, here, f, shape, s.box, real, field)
    a = _filled(a - star, hot, here)
    if np.linalg.norm(M[:, :2] - np.eye(2), 2) * far > limit:
        d = np.rint(M @ [*c, 1] - c)                                      # 残りの小さな回りは、補間で直す。大きなずれの画素分は、後で切り出す場所で
        hole = np.uint8(~np.isfinite(a))
        far_m = np.vstack([M, [0, 0, 1]]) @ np.linalg.inv(np.float64([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1]]))
        flags = cv2.WARP_INVERSE_MAP
        b = cv2.warpAffine(np.nan_to_num(a, nan=float(np.nanmedian(a))), far_m[:2], a.shape[::-1], flags=cv2.INTER_LANCZOS4 | flags, borderMode=cv2.BORDER_REPLICATE)
        out = cv2.warpAffine(hole, far_m[:2], a.shape[::-1], flags=cv2.INTER_NEAREST | flags, borderValue=1)
        if hole.any():
            out = cv2.dilate(out, np.ones((5, 5), np.uint8))
        a = np.where(out > 0, np.nan, b).astype(np.float32)
        small, size_, back = np.arctan2(M[1, 0], M[0, 0]), np.sqrt(abs(np.linalg.det(M[:, :2]))), np.linalg.inv(far_m)
        shape = (shape[0] / size_, *shape[1:3], shape[3] - small)
        star = _stars_only(a.shape, here @ back[:2, :2].T + back[:2, 2], f / size_ ** 2, shape, s.box, real, field)
        M = np.column_stack([np.eye(2), d])
    return a, star, M, shape


def _filled(a: np.ndarray, hot: np.ndarray, here: np.ndarray) -> np.ndarray:
    """星を引いた残りの、振り切れた穴を、ふちの残りからなめらかに埋める（空けたまま解くと、穴とふちの段差が、星のまわりの波になる）"""
    if not hot.any() or not len(here):
        return a
    many, name, box, _ = cv2.connectedComponentsWithStats(np.uint8(hot), connectivity=8)
    xy = np.rint(here).astype(int)
    ok = ((xy >= 0) & (xy < a.shape[::-1])).all(1)
    mine = np.unique(cv2.dilate(np.float32(name), np.ones((3, 3), np.uint8))[xy[ok, 1], xy[ok, 0]].astype(int))
    a = a.copy()
    for n in mine[mine > 0]:
        x, y, w, h, _ = box[n]
        k = max(w, h) // 2 + 3
        cut = np.s_[max(y - k, 0):y + h + k, max(x - k, 0):x + w + k]
        v, hole = a[cut], name[cut] == n
        ok = np.isfinite(v)
        rim = ok & (cv2.dilate(np.uint8(hole), np.ones((3, 3), np.uint8)) > 0)
        if rim.sum() < 3:
            continue
        iy, ix = np.nonzero(hole)
        ry, rx = np.nonzero(rim)
        weight = 1 / ((iy[:, None] - ry) ** 2 + (ix[:, None] - rx) ** 2)
        v[iy, ix] = weight @ v[ry, rx] / weight.sum(1)
    return a


def _cut(a: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
    """切り抜き（外は NaN）"""
    out = np.full((h, w), np.nan, np.float32)
    y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + h, a.shape[0]), min(x + w, a.shape[1])
    if y1 > y0 and x1 > x0:
        out[y0 - y:y1 - y, x0 - x:x1 - x] = a[y0:y1, x0:x1]
    return out


def _pad(a: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
    """切り抜き（外は、端の値を延ばす）"""
    return a[np.clip(np.arange(y, y + h), 0, a.shape[0] - 1)[:, None], np.clip(np.arange(x, x + w), 0, a.shape[1] - 1)[None]]


def combine(load, seen: list[Seen], at: int, size: tuple, k: int = 2, fwhm: float | None = None, hot=None, gain: float = 0., threads: int = 4, told=None, sets: int = 1, view: tuple | None = None) -> tuple:
    """1 色分。load(i) → (h, w)。返り値：(絵, 雑音, 枚数, 点の見つけやすさ, 太さ, 点の明るさの誤差)。sets：カメラの別の画素で写した組の数（i 枚目は i % sets の組）
    view：解く範囲（基準の座標での 上, 左, 高さ, 幅。省くと、基準の写真の範囲）"""
    use = [i for i, s in enumerate(seen) if s.move is not None]
    top, lead, H, W = view or (0, 0, *size)
    ys, xs = [top + v for v in _tiles(H)], [lead + v for v in _tiles(W)]
    spots = [(ys[i], ys[i + 1], xs[j], xs[j + 1]) for i in range(len(ys) - 1) for j in range(len(xs) - 1)]
    n = FT.next_fast_len(max(b - a for a, b in zip(ys, ys[1:])) + 2 * EDGE)
    m = FT.next_fast_len(max(b - a for a, b in zip(xs, xs[1:])) + 2 * EDGE)
    n, m = n + n % 2, m + m % 2
    usual = float(np.median([seen[i].shape[0] for i in use]))
    w = _Waves(n, m, k)
    calm = CALM if usual < THIN else 0.
    corner = [((y0 + y1) // 2 - n // 2, (x0 + x1) // 2 - m // 2) for y0, y1, x0, x1 in spots]
    say = told or (lambda *_: None)

    hot = [hot] * sets
    bright = _known(seen, use, at, size if view else None)

    def ready(i):
        """写真を、空の明るさの差を引いて、揃えて出す"""
        a = _evened(seen[i], np.float32(load(i)))
        if hot[i % sets] is not None:
            a = np.where(hot[i % sets], np.nan, a)
        a, star, M, shape = _turned(seen[i], a, size, bright)
        return a - _plane(seen[i], *a.shape, size, M), star, M, shape

    def form(i, M, shape):
        """この写真の、場所ごとのぼけ（波で）。M：揃えた後の動き"""
        s, P = seen[i], w.blur(shape, seen[i].box)
        if s.real is None:
            return lambda mid: P
        J = s.move[:, :2] @ np.linalg.inv(M[:, :2])                      # 揃えた後の向き → 元の写真の向き
        R = [w.stamp(v, J) for v in s.real]
        whole = [float(v.sum()) / FINE ** 2 for v in s.real]             # 光の量は、どこでもちょうど 1 にする（ずれると、空の明るさが区画ごとに変わる）
        P0, change = np.complex64((P + R[0]) / (1 + whole[0])), [np.complex64((q - v * (P + R[0]) / (1 + whole[0])) / (1 + whole[0])) for q, v in zip(R[1:], whole[1:])] if s.real[1:].any() else None

        def here(mid):
            if change is None:
                return P0
            f = np.float32(_field(s.move @ [*mid, 1], size)[0, 1:])
            return P0 + sum(q * v for q, v in zip(change, f))
        return here

    # 光の粒 1 つ分の数値。分からない時は、空の明るさと雑音から、いちばん大きい見込みを読む
    sky_ = {i: max(float(np.median(seen[i].mesh)), 0.) for i in use}
    grain = {i: gain or (min(seen[i].noise ** 2 / sky_[i], 1e3 * seen[i].noise) if sky_[i] > seen[i].noise else seen[i].noise) for i in use}

    # はじめの見当：何枚かを補間で重ねた、真ん中の値
    some = use if view else [use[int(q)] for q in np.unique(np.rint(np.linspace(0, len(use) - 1, min(MIDDLE, len(use)))))]
    if at not in some:
        some[0] = at
    pile, high = np.full((min(MIDDLE, len(some)), H, W), np.nan, np.float32), np.zeros((H, W), int)
    bare = np.full_like(pile, np.nan)                                    # 星を引いた写真だけの見当：写っていない所と捨てた画素は、これで埋めて始める
    grid = np.ogrid[:H, :W]
    for i in some:
        a, star, M, _ = ready(i)
        if high.min() >= len(pile):
            break
        plain_, a, M = a, a + star, _from(M, (top, lead))
        hole = np.uint8(~np.isfinite(a) | lonely(a, np.full_like(a, np.nanmedian(a)), seen[i].noise)) if seen[i].shape[0] >= SLIM else np.uint8(~np.isfinite(a))
        b = cv2.warpAffine(np.where(hole > 0, 0, np.nan_to_num(a)), M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP) / seen[i].clear
        o = cv2.warpAffine(1 - np.float32(hole), M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        o = o > .99
        level_ = np.minimum(high, len(pile) - 1)                         # 写真ごとに写る範囲が違う時も、どの場所でも、はじめの何枚かが積まれる
        old = pile[level_, *grid]
        pile[level_, *grid] = np.where(o & (high < len(pile)), b, old)
        b = cv2.warpAffine(np.where(hole > 0, 0, np.nan_to_num(plain_)), M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP) / seen[i].clear
        bare[level_, *grid] = np.where(o & (high < len(pile)), b, bare[level_, *grid])
        high += o
    common = max(float(np.median([seen[i].shape[0] for i in some])), 1.)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            guess = np.nanmedian(pile, 0)
            bare = np.nanmedian(bare, 0)
    del pile
    guess = np.float32(np.where(np.isfinite(guess), guess, float(np.nanmedian(guess))))
    bare = np.float32(np.where(np.isfinite(bare), bare, float(np.nanmedian(bare))))
    low = np.float32(_soft(guess, _near(common, 1)))                     # 広い空の明るさ

    for q in range(sets):
        found = _hot(load, seen, [i for i in use if i % sets == q], guess, common, size, (top, lead))
        hot[q] = found if hot[q] is None else hot[q] if found is None else hot[q] | found

    big = np.float32
    pic, err = np.zeros((H * k, W * k), big), np.zeros((H * k, W * k), big)
    used, score, faint = np.zeros((H * k, W * k), big), np.zeros((H * k, W * k), big), np.zeros((H * k, W * k), big)
    plain = np.zeros((H * k, W * k), big)
    from . import room
    need = (w.A * (w.A + 1) / 2 + w.A) * n * m * 8 * 1.3
    batch = max(1, min(len(spots), int(.4 * room.free() / need)))
    chosen = fwhm or (1.65 if usual < THIN else None)
    order = sorted(range(len(spots)), key=lambda t: abs(spots[t][0] + spots[t][1] - size[0]) + abs(spots[t][2] + spots[t][3] - size[1])) if fwhm is None and len(spots) > batch else list(range(len(spots)))
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for b in range(0, len(order), batch):
            mine = order[b:b + batch]
            sky, doubt = {t: None for t in mine}, {}
            sums = {}

            def close(t):
                X, noise, said = sums[t].solve(calm)                         # noqa: B023
                sky[t] = X                                               # noqa: B023
                return noise, said
            for turn in range(4):                                        # 0：見当で見分ける　1：解いた空で見分ける　2・3：見当が外れていた場所だけ、受け入れてから、もう一度
                if turn == 2:
                    if not doubt:
                        break
                again = mine if turn < 2 else list(doubt)
                if turn:
                    list(pool.map(close, again))
                sums.update({t: _Sum(w) for t in again})
                for number, i in enumerate(use):
                    a, star, M, shape = ready(i)
                    s, P = seen[i], form(i, M, shape)
                    J = M[:, :2] @ np.linalg.inv(s.move[:, :2])

                    def one(t):
                        cy, cx = corner[t]
                        mid = np.float64([cx + (m - 1) / 2, cy + (n - 1) / 2])
                        d = M @ [*mid, 1] - mid                          # noqa: B023
                        if s.bend is not None:                           # noqa: B023
                            d = d + J @ _curve(s, mid[None], size)[0]           # noqa: B023
                        o = np.rint(d).astype(int)
                        y = _cut(a, cy + o[1], cx + o[0], n, m)          # noqa: B023
                        got = np.isfinite(y)
                        z = np.nan_to_num(_cut(star, cy + o[1], cx + o[0], n, m))         # 引いてある星   # noqa: B023
                        y0, y1, x0, x1 = spots[t]
                        inner = got[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
                        if inner.mean() < (.02 if view else .3) and len(use) > 1:
                            return
                        V = w.road(P(mid), d - o, s.clear)                    # noqa: B023
                        def odd_ones(g, slack, rate):
                            g = g + z
                            up = np.maximum(g - np.median(g), 0)
                            room_ = 5 * np.sqrt(s.noise ** 2 + up * grain[i]) + slack * _span(g) + rate * up       # noqa: B023
                            off = np.abs(np.nan_to_num(y + z - g))
                            return off > room_, off > .5 * room_

                        def at_photo(a):
                            """基準の座標の絵を、この写真の升の並びへ"""
                            return cv2.warpAffine(a, np.float64([[1, 0, cx - lead - (d - o)[0]], [0, 1, cy - top - (d - o)[1]]]), (m, n), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) * s.clear      # noqa: B023

                        def first_look():
                            """はじめの見当と、大きく食い違う画素"""
                            v = at_photo(guess)
                            odd = (common / max(s.shape[0], 1.)) ** 2    # 見当の絵より細い写真では、星の真ん中が、この倍だけ明るい   # noqa: B023
                            v = v - z
                            return v, odd_ones(v, .5 * max(odd, 1.), .3 + abs(odd - 1))[0]
                        if turn == 0:                                    # noqa: B023
                            g, bad = first_look()
                            g = at_photo(bare)
                        else:
                            g = np.float32(FT.ifft2((V * sky[t]).sum(0)).real)
                            bad, weak = odd_ones(g, .1, .1)
                            bad |= (cv2.dilate(np.uint8(bad), np.ones((3, 3), np.uint8)) > 0) & weak          # 筋の裾：まわりが外れていれば、弱い食い違いも除く
                            if turn >= 2:                                # 解いた空が疑わしい所では、はじめの見当とも食い違う画素だけを除く   # noqa: B023
                                bad &= first_look()[1] | (doubt[t] == 0)
                        fine = got & ~bad
                        q = sums[t]                                      # noqa: B023
                        q.add(V, np.where(fine, y, g), 1 / s.noise ** 2)           # noqa: B023
                        q.used += fine
                        q.lost += got & bad
                    list(pool.map(one, again))
                    say(b, len(order), turn, number, len(use))

                if turn == 1:
                    for t in mine:                                       # 何枚もが同じ所で外れるなら、間違っているのは写真ではなく、解いた空の方
                        lost = cv2.dilate(sums[t].lost / np.maximum(sums[t].lost + sums[t].used, 4), np.ones((3, 3), np.uint8))
                        if len(use) >= 5 and (lost > WRONG).any():
                            doubt[t] = np.float32(cv2.dilate(np.uint8(lost > WRONG), np.ones((5, 5), np.uint8)))
            if chosen is None:
                t = min(mine, key=lambda t: abs(spots[t][0] + spots[t][1] - size[0]) + abs(spots[t][2] + spots[t][3] - size[1]))
                chosen = finest(w, *close(t))
            G = _round(w, chosen)

            def finish(t):
                noise, said = close(t)
                y0, y1, x0, x1 = spots[t]
                cy, cx = corner[t]
                here = np.s_[(y0 - cy) * k:(y1 - cy) * k, (x0 - cx) * k:(x1 - cx) * k]
                there = np.s_[(y0 - top) * k:(y1 - top) * k, (x0 - lead) * k:(x1 - lead) * k]
                hold = _held(w, said)
                pic[there] = FT.ifft2(w.join(sky[t] * hold * G)).real[here]                      # noqa: B023
                noise = noise * hold ** 2
                n_used = np.maximum(sums[t].used, 0)                 # noqa: B023
                n_fine = cv2.resize(n_used, (m * k, n * k), interpolation=cv2.INTER_NEAREST)[here]
                used[there] = n_fine
                thin = np.sqrt(sums[t].many / np.maximum(n_fine, .5))                            # noqa: B023
                err[there] = _grain(w, G, noise) * thin
                deep = np.sqrt(float(said.sum()) / (n * m))
                faint[there] = thin / max(deep * w.A, 1e-30)
                plain[there] = 1 / max(deep * w.A, 1e-30)
                score[there] = (FT.ifft2(w.join(sums[t].with_stars(bright, cx, cy, _pad(low, cy - top, cx - lead, n, m)))).real[here] * w.A / max(deep, 1e-30))                  # noqa: B023
            list(pool.map(finish, mine))
    bright = bright - [lead, top, 0]
    _lift(pic, err, bright, float(chosen), k)
    _beams(pic, bright, float(chosen) / 2.3548, k)
    # 空の明るさを引いてから、画素を捨てた分だけ弱める（先に弱めると、捨てた所の形が、明るさの段になって残る）
    full_ = np.maximum(faint, 1e-30)
    score = score * plain                                                # 場所ごとに写真の枚数が違っても段が付かないよう、明るさにそろえてから引く
    score = (score - _soft(score, _near(chosen, k))) / full_
    return pic, err, used, score, float(chosen), faint


def stack(load, many: int, k: int = 2, at: int | None = None, fwhm: float | None = None, full: float | None = None, gain: float = 0., threads: int | None = None, stars: bool = True, told=None, bayer: str | None = None, wide: bool = False) -> Done:
    """load(i) → i 枚目 (h, w, 色)。1 枚ずつ、何度か読む。full：振り切れた値（これ以上の画素は使わない。load が +inf で返した画素も、振り切れた物とみなす）。gain：光の粒 1 つ分の数値（分かる時）
    bayer：1 画素に 1 色だけ写るカラーカメラの、色の並び（RGGB など）。load は補う前の (h, w, 1) を返す
    wide：向きの違う写真をつないで、全部の写真の範囲を 1 枚の広い空にする（省くと、基準の写真の範囲だけ）"""
    import os
    threads = threads or min(os.cpu_count() or 1, 8)
    say = told or (lambda *_: None)
    if full is not None:
        raw = load

        def load(i):
            a = np.float32(raw(i))
            return np.where(a >= full, np.float32(np.inf), a)
    first = load(0)
    size, colours = first.shape[:2], first.shape[2]
    if bayer:
        size = (size[0] // 2, size[1] // 2)

    def grey(i):
        a = np.float32(load(i))
        if a.shape != first.shape:
            raise SkyError(f"{i + 1} 枚目の大きさが、1 枚目と違います")
        if bayer:                                                        # 2×2 画素（赤・緑・緑・青）をまとめた、半分の大きさの写真で、星を読んで合わせる
            return sum(_one(a, y, x) for y in (0, 1) for x in (0, 1)) / 4
        return a.mean(2) if colours > 1 else a[..., 0]
    seen, scar = [], scars(grey, many)

    def clean(i):
        a = grey(i)
        return a if scar is None else np.where(scar, np.nan, a)
    with ThreadPoolExecutor(min(threads, 4)) as pool:
        for i, s in enumerate(pool.map(lambda i: read(clean(i)), range(many))):
            seen.append(s)
            say("読む", i + 1, many)
    known = [s.shape[1] for s in seen if len(s.stars) >= 5]
    if len(known) >= 5:                                                  # 裾の形は、同じ望遠鏡・同じ夜ならほぼ同じ。大きく外れた写真だけ、読み直す
        tail = float(np.median(known))
        for i, s in enumerate(seen):
            if abs(np.log(max(s.shape[1] - 1.2, .1) / max(tail - 1.2, .1))) > .15 and len(s.stars):
                seen[i] = read(clean(i), (*s.shape[:1], tail, *s.shape[2:]), tail)
    _share(seen)
    if max(len(s.stars) for s in seen) < 3:
        raise SkyError("星が 3 つ以上見つかりません（月や惑星の動画には、moon を使ってください）")
    chosen = at is not None
    if at is None:                                                       # 基準：点がいちばんよく見える写真
        usual = float(np.median([s.shape[0] for s in seen if len(s.stars)]))
        worth = [min(len(s.stars), 200) ** .5 / (s.noise * max(s.shape[0], .8 * usual)) * (np.median(s.stars[:20, 2]) if len(s.stars) else 0) for s in seen]
        at = int(np.argmax(worth))
    if len(seen[at].stars) < 3:
        raise SkyError(f"基準の写真（{at + 1} 枚目）に、星が 3 つ以上見つかりません")
    where = together(seen, at, size, wide)
    good = [i for i, s in enumerate(seen) if s.move is not None]
    if len(good) < .5 * many:
        raise SkyError(f"{many} 枚のうち {many - len(good)} 枚で、星の並びが基準の写真（{at + 1} 枚目）と合いません。はっきり写った星が少なすぎるか、違う空の写真が混じっています")
    if not chosen:                                                       # 端の写真を基準にすると、重ならない所が広くなる。みんなの真ん中に近い写真に替える
        c = np.float64([(size[1] - 1) / 2, (size[0] - 1) / 2, 1])
        where = np.array([seen[i].move @ c for i in good])
        far = np.abs(where - np.median(where, 0)) / size[::-1]
        over = (1 - np.minimum(far, 1)).prod(1)
        if over[good.index(at)] < over.max() - .02:
            at = max((i for i, v in zip(good, over) if v >= over.max() - .02), key=lambda i: worth[i])
            where = together(seen, at, size, wide)
            good = [i for i, s in enumerate(seen) if s.move is not None]
    usual = float(np.median([seen[i].shape[0] for i in good]))
    slim = usual < SLIM or bool(bayer)
    sure = _sure(seen, at, where if wide else None, size) if slim else None                             # 星が 1〜2 画素に収まる写真：宇宙線と間違えないよう、確かな星だけで、ぼけを読み直す
    odd = [i for i in good if abs(np.log(seen[i].shape[0] / usual)) > .25] if slim and len(sure) >= 3 else []
    if odd:
        with ThreadPoolExecutor(min(threads, 4)) as pool:
            for i, s in zip(odd, list(pool.map(lambda i: _again(clean(i), seen[i], 1., _there(sure, seen[i].move)), odd))):
                seen[i] = s
        _share(seen)
        where = together(seen, at, size, wide)
    level(seen, at, size)
    if bayer:
        return _colours(load, seen, at, size, k, fwhm, gain, threads, stars, say, bayer, sure, wide)
    view = _view(seen, size, k * k * colours) if wide else None
    out = []
    for c in range(colours):
        if colours == 1:
            mine = seen
        else:                                                            # 色ごとに、ぼけ・明るさ・空を読み直す（場所の合わせ方は同じ）
            with ThreadPoolExecutor(min(threads, 4)) as pool:
                mine = list(pool.map(lambda i: _again(np.float32(load(i))[..., c], seen[i]), range(many)))            # noqa: B023
            _share(mine)
            (_lights_wide if wide else _lights)(mine, at)
            level(mine, at, size)
        out.append(combine(lambda i: load(i)[..., c], mine, at, size, k, fwhm if fwhm or not out else out[0][4], scar, gain, threads,            # noqa: B023
                           lambda b, tiles, turn, n, all_: say("重ねる", (c * tiles + b) * 2 * all_ + min(turn * all_ + n + 1, 2 * all_), colours * tiles * 2 * all_), view=view))           # noqa: B023
    pic, err = np.dstack([o[0] for o in out]), np.dstack([o[1] for o in out])
    used, score = np.minimum.reduce([o[2] for o in out]), np.float32(sum(o[3] for o in out) / np.sqrt(len(out)))
    done = Done(pic, err, used, score, out[0][4], seen=seen, at=at)
    if wide:
        done.corner, done.cover = (view[1], view[0]), _cover(seen, size, view, k)
    if stars:
        done.stars = catalogue(np.float32(pic.mean(2)), np.float32(np.sqrt((err ** 2).sum(2)) / colours), score, used, np.float32(np.sqrt(sum(o[5] ** 2 for o in out)) / colours), done.fwhm, k, cover=done.cover)
        if wide and len(done.stars):
            done.stars[:, :2] += done.corner
    return _blank(done)


def _one(a: np.ndarray, y: int, x: int) -> np.ndarray:
    """2×2 画素の並びの、(y, x) の画素だけを抜き出した、半分の大きさの写真"""
    return a[y:a.shape[0] // 2 * 2:2, x:a.shape[1] // 2 * 2:2, 0]


def _colours(load, seen: list[Seen], at: int, size: tuple, k: int, fwhm, gain, threads, stars, say, bayer: str, sure: np.ndarray, wide: bool = False) -> Done:
    """1 画素に 1 色だけ写るカラーカメラ：足りない色は補わず、写った画素だけを、色ごとに「間の空いた、少しずれた写真」として解く。

    seen は 2×2 画素をまとめた写真（間隔は元の 2 画素）で読んだもの。細かさは元の画素まで解き、k 倍の絵へは、なめらかに広げる
    （星の太さが 2 画素より細くなければ、それより細かい波は、もともと写っていない）。"""
    many, out, view = len(seen), [], _view(seen, size, 12 * k * k) if wide else None
    for c, name in enumerate("RGB"):
        where = [(q // 2, q % 2) for q in range(4) if bayer[q] == name]
        sets = len(where)
        ones = [scars(lambda i: _one(np.float32(load(i)), y, x), many) for y, x in where]             # noqa: B023

        def part(j):
            a, scar = _one(np.float32(load(j // sets)), *where[j % sets]), ones[j % sets]             # noqa: B023
            return a if scar is None else np.where(scar, np.nan, a)

        def again(j):
            s, (y, x) = seen[j // sets], where[j % sets]                 # noqa: B023
            move = None if s.move is None else np.column_stack([s.move[:, :2], s.move[:, 2] + [(.5 - x) / 2, (.5 - y) / 2]])
            q = _again(part(j), s, .5, _there(sure, move))         # noqa: B023
            q.move, q.clear, q.bend, q.base = move, s.clear, s.bend, s.base
            return q
        with ThreadPoolExecutor(min(threads, 4)) as pool:
            mine = list(pool.map(again, range(many * sets)))
        for y in range(sets):
            _share(mine[y::sets])
        slim = np.median([s.shape[0] for s in seen if s.move is not None]) < THIN
        if slim:                                                         # とても細い星：1 色だけでは写った画素が少なく、太さも明るさも 1 枚ごとに大きく揺れる。
            _steady(part, mine, seen, sets)                        # 雲とぼけの揺れは 3 色を合わせた読みから取り、色ごとの違いは全部の写真で 1 つだけ決める
        else:
            (_lights_wide if wide else _lights)(mine, at * sets)
        level(mine, at * sets, size)
        out.append(combine(part, mine, at * sets, size, 2, fwhm / 2 if fwhm else out[0][4] if out else None, None, gain, threads,
                           lambda b, tiles, turn, n, all_: say("重ねる", (c * tiles + b) * 2 * all_ + min(turn * all_ + n + 1, 2 * all_), 3 * tiles * 2 * all_), sets, view))           # noqa: B023
    pic, err = np.dstack([o[0] for o in out]), np.dstack([o[1] for o in out])
    used, score = np.minimum.reduce([o[2] for o in out]), np.float32(sum(o[3] for o in out) / np.sqrt(3))
    cover = _cover(seen, size, view, 2) if wide else None
    found = catalogue(np.float32(pic.mean(2)), np.float32(np.sqrt((err ** 2).sum(2)) / 3), score, used, np.float32(np.sqrt(sum(o[5] ** 2 for o in out)) / 3), out[0][4], 2, cover=cover) if stars else []
    if wide and len(found):
        found[:, :2] += view[1::-1]
    if len(found):                                                       # 2 画素の間隔での数値 → 元の画素での数値
        found[:, :2] = found[:, :2] * 2 + .5
        found[:, 2:4] *= 4
    for s in seen:
        s.stars = np.column_stack([s.stars[:, :2] * 2 + .5, s.stars[:, 2:4] * 4])
        s.shape, s.off = (s.shape[0] * 2, *s.shape[1:]), s.off * 2
        if s.move is not None:
            s.move = np.column_stack([s.move[:, :2], 2 * s.move[:, 2] + .5 - s.move[:, :2] @ [.5, .5]])
    if k > 1:
        pic, err, used, score = (cv2.resize(v, None, fx=k, fy=k, interpolation=how) for v, how in
                                 ((pic, cv2.INTER_LANCZOS4), (err, cv2.INTER_LINEAR), (used, cv2.INTER_NEAREST), (score, cv2.INTER_LANCZOS4)))
        cover = None if cover is None else cv2.resize(cover, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    return _blank(Done(pic, err, used, score, out[0][4] * 2, found, seen, at, (2 * view[1], 2 * view[0]) if wide else (0, 0), cover))


def _view(seen: list[Seen], size: tuple, much: int) -> tuple:
    """全部の写真が入る範囲（基準の座標での 上, 左, 高さ, 幅）。much：1 画素あたりにできる数の個数"""
    from . import room
    ends = np.float64([[0, 0], [size[1] - 1, 0], [0, size[0] - 1], [size[1] - 1, size[0] - 1]])
    q = np.concatenate([(ends - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T for s in seen if s.move is not None])
    (left, top), (right, low) = np.floor(q.min(0) + .01).astype(int), np.ceil(q.max(0) - .01).astype(int)
    view = int(top), int(left), int(low - top + 1), int(right - left + 1)
    if view[2] * view[3] * (much * 24 + 90) > .8 * room.free():
        raise SkyError(f"つないだ空が大きすぎて、メモリに入りません（元の画素で {view[3]}×{view[2]}）。--scale を小さくするか、写真を減らしてください")
    return view


def _cover(seen: list[Seen], size: tuple, view: tuple, k: int) -> np.ndarray:
    """場所ごとの、そこを写した写真の枚数"""
    out, one = np.zeros(view[2:], np.float32), np.ones(size, np.float32)
    for s in seen:
        if s.move is not None:
            out += cv2.warpAffine(one, _from(s.move, view[:2]), view[:1:-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)


def _blank(d: Done) -> Done:
    """1 枚も写していない所は、空白（NaN）のままにする"""
    if d.cover is not None:
        none = d.cover < .5
        d.picture[none], d.error[none], d.score[none], d.used[none] = np.nan, np.nan, 0, 0
    return d


def _sure(seen: list[Seen], at: int, table: np.ndarray | None = None, size: tuple | None = None) -> np.ndarray:
    """何枚もの同じ場所に写っている光＝確かな星。基準の写真での場所を、明るい順に。table：広い空では、全部の写真の星の表"""
    base = seen[at].stars if table is None else table[np.argsort(-table[:, 2], kind="stable")]
    use = [i for i, s in enumerate(seen) if s.move is not None and (i != at or table is not None)]
    count = np.zeros(len(base))
    for i in use:
        if len(seen[i].stars):
            count[_pairs(base[:, :2], seen[i].stars[:, :2], seen[i].move, .7)[0]] += 1
    if table is not None:
        return base[count >= np.maximum(2, .4 * _covers(seen, use, base[:, :2], size)), :2]
    return base[count >= max(1, .4 * len(use)), :2]


def _there(sure: np.ndarray | None, move: np.ndarray | None) -> np.ndarray | None:
    return None if sure is None or move is None else sure @ move[:, :2].T + move[:, 2]


def _again(a, s: Seen, box: float = 1., sure: np.ndarray | None = None) -> Seen:
    q = read(a, s.shape, box=box, sure=sure)
    q.move, q.off, q.why, q.bend, q.base = s.move, s.off, s.why, s.bend, s.base
    if not len(q.stars):
        q.shape = s.shape
    return q


def _steady(part, mine: list[Seen], seen: list[Seen], sets: int) -> None:
    ok = [j for j, q in enumerate(mine) if q.move is not None and len(q.stars) >= 3]
    if not ok:
        return
    wide = float(np.exp(np.median([np.log(mine[j].shape[0] / seen[j // sets].shape[0]) for j in ok])))
    tail = float(np.median([mine[j].shape[1] for j in ok]))
    for j, q in enumerate(mine):
        s = seen[j // sets]
        q.shape, q.clear = (s.shape[0] * wide, tail, *s.shape[2:]), s.clear
        if j not in ok:
            continue
        hot = np.isposinf(a := np.float32(part(j)))
        a = _seen(a)
        e = np.nan_to_num(a) - _wide(q.mesh, a.shape)
        bad = np.isnan(a)
        for name in ("stars", "over"):                                   # 決めた形で、明るさを読み直す
            t = getattr(q, name)
            if t is None or not len(t):
                continue
            if name == "over":
                p, f, err = _brim(e, t, hot, bad, q.shape, None, q.noise, q.box)
                q.over = np.column_stack([p, f, err])[f > 0]
                continue
            st = _Stamp(e, t, max(3, int(np.ceil(2 * q.shape[0])) + 1), bad, q.noise, q.box)
            f, err, _ = st.fit(q.shape, 5, .05)
            good = (f > 0) & (np.abs(st.p).max(1) < 1.9)
            setattr(q, name, np.column_stack([st.zero + st.p, f, err])[good])


def _lights(seen: list[Seen], at: int) -> None:
    base = seen[at].stars
    here = (base[:, :2] - seen[at].move[:, 2]) @ np.linalg.inv(seen[at].move[:, :2]).T
    for s in seen:
        if s.move is None or not len(s.stars) or not len(base):
            continue
        i, j = _pairs(here, s.stars[:, :2], s.move, 1.)
        if len(i):
            s.clear = float(np.median((s.stars[j, 2] / base[i, 2])[np.argsort(s.stars[j, 3] / s.stars[j, 2])[:40]]))


def _lights_wide(seen: list[Seen], at: int) -> None:
    """うす雲の濃さ：広い空では、基準の写真に無い星も使って、星の明るさと写真ごとの濃さを、かわるがわる求める"""
    use = [i for i, s in enumerate(seen) if s.move is not None and len(s.stars)]
    if at not in use:
        return
    base, links = _union([s if i in use else Seen(s.mesh, s.noise, np.zeros((0, 4)), s.shape) for i, s in enumerate(seen)], at)
    links = {n: (i, j) for n, (i, j) in links.items() if len(i)}
    for _ in range(8):
        lit = [[] for _ in base]
        for n, (i, j) in links.items():
            for a, v in zip(i, seen[n].stars[j, 2] / seen[n].clear):
                lit[a].append(v)
        light = np.array([np.median(v) if v else np.nan for v in lit])
        for n, (i, j) in links.items():
            v = seen[n].stars[j]
            top = np.argsort(v[:, 3] / v[:, 2])[:40]
            seen[n].clear = float(np.nanmedian((v[:, 2] / light[i])[top]))
        one = seen[at].clear
        for n in links:
            seen[n].clear /= one
