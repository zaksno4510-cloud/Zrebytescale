"""絵ごとに、描き直しの混ぜ具合を決める拡大（既定の方法）。

線を描き直す拡大（split）は、線のはっきりした絵では良いが、塗りの柔らかい絵では輪郭を硬く切りすぎて、ただの補間に負ける。どちらの絵かは、
絵そのものに聞ける：その絵を 1/k に縮めて、もう一度 k 倍にすれば、元の絵が答えになる。
  1. 二つ作る   なめらかな補間（Lanczos）と、描き直し（split）。どちらも「縮めたら入力に戻る」ように差し戻す
  2. 試す       縮めた絵でも同じ二つを作り、締め具合を変えた差も並べて、入力にいちばん近くなる混ぜ方を最小二乗で決める
  3. 混ぜる     その混ぜ方で本番の二つを混ぜ、もう一度差し戻す
2 倍より大きい時（far）は、2 倍ずつ大きくした絵と、いちどに大きくした絵の平均をとり、縁に沿った向きにだけならす。描き直しの線は、大きくするほど元の画素の
段々をなぞって波打つので。混ぜ方は 2 倍の試しで決めた物を使う。小さく切り抜いた絵では試しができないので、切り抜く前の絵（teach）で試す。
JPEG のます目の跡がある絵では、差し戻すと汚れまで戻るので、2 で二つの混ぜ具合だけを決めて、差し戻さない。
絵の外の物（学習済みのモデルや、ほかの絵）は使わない。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from . import rim, room
from .diagnose import BLOCKS, GRAIN, blocks_of
from .stack import noise_of

LEAST = 64           # px：試しの絵の短い辺が、これより小さくなる倍率では試さない
LOST = (14., 20.)    # 0〜255：試しの外れがこれを超える絵（網点など、縮めると別の物になる絵）は、試しを信じず描き直しに寄せる
THIN = (4.5, 8.5)    # 平らな面ばかりの絵での、同じ値。外れが大きいのは、縮めて線が細くなりすぎた時だけなので、早めに寄せる
FLAT = (.6, .8)      # となりとの差が 3 以下の px の割合。これより多ければ、平らな面ばかりの絵
CORE = 1.5           # 差し戻しで、雑音のこの倍までの食い違いは戻さない
TURNS = 20
FAR = 2.             # この倍率までは、いちどに大きくする
ONCE = 4.            # この倍率を超えたら、いちどに大きくした絵は混ぜない（2 倍ずつだけ）
WHOLE = 5_000_000    # px：仕上がりがこれより大きい描き直しは、升に分けて同時に進める（4K でも、メモリと時間が半分で済む）
PIECE, LAP = 320, 48 # 入力の px：升の大きさと、となりの升と重ねて、なめらかに混ぜる幅
NEED = 2400          # バイト：升の 1 px を描き直すのに使うメモリ。空きメモリに入る数だけ、同時に進める
BAND = 256           # px：混ぜる材料は、この高さの帯ごとに作る（絵全体の写しを、いくつも作らない）


@dataclass
class Way:
    """描く前に決めること。連番では、カットで一度だけ決めて、どのコマにも同じ物を使う（film）"""
    mix: np.ndarray                      # 材料（_parts）の混ぜ方
    noise: float                         # 雑音（0〜255）
    told: dict                           # 決めたこと（jpeg：ます目の跡がある　tried：試せた　redraw・miss）


def _blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s).reshape(a.shape)


def _small(a, size):
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], -1)


def settle(big: np.ndarray, pic: np.ndarray, turns: int = TURNS, noise: float = 0.) -> np.ndarray:
    """big を、縮めたら pic に戻る絵へ、なめらかに直す（差し戻し）"""
    h, w = pic.shape[:2]
    H, W = big.shape[:2]
    k, core = W / w, CORE * noise if noise > GRAIN else 0.
    X = np.float32(big).copy()
    for _ in range(turns):
        r = pic - _small(X, (w, h))
        if core:
            r = np.sign(r) * np.maximum(np.abs(r) - core, 0)
        X += _blur(cv2.resize(r, (W, H), interpolation=cv2.INTER_NEAREST).reshape(X.shape), k / 2)
        np.clip(X, 0, 255, out=X)
    return X


def along(a: np.ndarray, s: float) -> np.ndarray:
    """縁に沿った向きにだけならす（縁をまたがないので、ぼけない）。縁の向きは、まわりの明暗の傾きから。s：px のものさし"""
    g = _blur(np.float32(a[..., :3].mean(2)), .8)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    xx, yy, xy = (_blur(q, 2 * s) for q in (x * x, y * y, x * y))
    turn = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    sure = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 4)          # 向きのはっきりした所だけ（角や、模様の無い所はそのまま）
    X, Y = np.meshgrid(np.arange(a.shape[1], dtype=np.float32), np.arange(a.shape[0], dtype=np.float32))
    c, q = np.float32(np.cos(turn)), np.float32(np.sin(turn))
    fine = lambda v: np.float32(np.rint(v * 1024) / 1024)                # noqa: E731    ずれを 1/1024 px にそろえる：絵のどの行にあっても、同じずれは同じ画素の混ぜ方になる（帯に分けても同じ）
    out, all_ = a.copy(), 1.
    for t in (.7, 1.4, 2.1, 2.8):
        v = float(np.exp(-(t / 1.4) ** 2 / 2))
        for d in (-t * s, t * s):
            out += v * cv2.remap(a, X + fine(d * c), Y + fine(d * q), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(a.shape)
            all_ += v
    return a + (out / all_ - a) * sure[..., None]


def _firm(a, s, span=None):
    """縁を残してならした 1 色の絵。span：絵ぜんたいの（いちばん暗い値, 明るい値）。
    OpenCV の bilateralFilter は、渡した絵の明暗の幅から計算表を作る（4.x）。帯に分けた時も同じ表になるよう、ぜんたいの幅を下に 1 行足して教える"""
    if span is None:
        return cv2.bilateralFilter(a, 0, 20, 1.5 * s)
    n = min(int(np.ceil(1.5 * 1.5 * s)) + 1, len(a) - 1)
    more = cv2.copyMakeBorder(a, 0, n + 1, 0, 0, cv2.BORDER_REFLECT_101)
    more[-1, 0], more[-1, 1:] = span
    return cv2.bilateralFilter(more, 0, 20, 1.5 * s)[:len(a)]


def _parts(L, D, s, far=False, span=None):
    """混ぜる材料：描き直しとの差と、二つの絵の締め具合（far：縁に沿ってならした差も）。s：k / 2（材料の細かさを、倍率に合わせる）。span：色ごとの、L ぜんたいの明暗の幅"""
    return ([along(L, s) - L, along(D, s) - D] if far else []) + [D - L, L - _blur(L, .7 * s), L - _blur(L, 1.5 * s), D - _blur(D, .7 * s), D - _blur(D, 1.5 * s),
            L - np.dstack([_firm(L[..., i], s, span and span[i]) for i in range(L.shape[2])])]


def _bands(L, D, s, far=False):
    """材料を、横長の帯に分けて作る：(帯の場所, 材料)。上下に余分を付けて作るので、継ぎ目は出ない"""
    e = int(8 * s) + 8
    span = [(float(L[..., i].min()), float(L[..., i].max())) for i in range(L.shape[2])]
    for t in range(0, len(L), BAND):
        lo, b = max(t - e, 0), min(t + BAND, len(L))
        yield slice(t, b), [q[t - lo:b - lo] for q in _parts(L[lo:b + e], D[lo:b + e], s, far, span)]


def _flat(a):
    """平らな px の割合"""
    k = np.ones((3, 3), np.uint8)
    return float(((cv2.dilate(a, k) - cv2.erode(a, k)).reshape(a.shape).max(2) <= 3).mean())


def _both(pic, size, draw, noise, plain=False):
    L = cv2.resize(pic, size, interpolation=cv2.INTER_LANCZOS4).reshape(size[1], size[0], -1)
    if plain:
        return L, draw(pic, size)
    return settle(L, pic, noise=noise), settle(draw(pic, size), pic, noise=noise)


def _over(rgba):
    """透明な所のある絵は、色に不透明度を掛けた 4 色として扱う（ふちに、透明な所の色が混ざらない）"""
    a = np.float32(rgba)
    if rgba.shape[2] == 3 or (rgba[..., 3] == 255).all():
        return a[..., :3], False
    return np.dstack([a[..., :3] * a[..., 3:] / 255, a[..., 3]]), True


def _back(X, clear):
    if not clear:
        return np.dstack([np.uint8(np.clip(np.rint(X), 0, 255)), np.full(X.shape[:2], 255, np.uint8)])
    a = np.clip(X[..., 3:], 0, 255)
    rgb = np.where(a > .5, X[..., :3] * 255 / np.maximum(a, .5), 0)
    return np.uint8(np.clip(np.rint(np.dstack([rgb, a])), 0, 255))


def _learn(pic, k, draw, noise, plain, far):
    """(混ぜ方, 決めたこと)。pic を 1/k に縮めて k 倍に戻す試しで決める。混ぜ方：_parts の順の重さ（plain の時は、描き直しの割合だけ）"""
    only = np.eye(8)[2] if far else np.eye(6)[0]                         # 描き直しだけ
    h, w = pic.shape[:2]
    little = (int(round(w / k)), int(round(h / k)))
    if min(little) < LEAST:                                              # 小さすぎて試せない絵
        return only, {"redraw": 1., "tried": False}
    l, d = _both(_small(pic, little), (w, h), draw, noise, plain)        # noqa: E741
    if plain:
        t = float(np.clip(((d - l) * (pic - l)).sum() / max(float(((d - l) ** 2).sum()), 1e-6), 0, 1))
        return only * t, {"redraw": round(t, 2), "tried": True}
    G, v, all_ = np.zeros((len(only), len(only))), np.zeros(len(only)), 0.
    for at, parts in _bands(l, d, k / 2, far):
        A, e = np.stack([q.ravel() for q in parts]), (pic[at] - l[at]).ravel()
        G, v, all_ = G + A @ A.T, v + A @ e, all_ + float(e @ e)
    g = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), v)
    miss = float(np.sqrt(max(all_ - 2 * g @ v + g @ G @ g, 0) / pic.size))
    much = 0. if far else np.clip((_flat(pic) - FLAT[0]) / (FLAT[1] - FLAT[0]), 0, 1)       # far では本番の線も同じように細いので、試しを信じる
    lo, hi = np.float64(LOST) * (1 - much) + np.float64(THIN) * much
    doubt = float(np.clip((miss - lo) / (hi - lo), 0, 1))
    g = g * (1 - doubt) + only * doubt
    return g, {"redraw": round(float(g @ only), 2), "miss": round(miss, 1), "tried": True}


def _mix(pic, size, g, draw, noise, plain, far):
    L, D = _both(pic, size, draw, noise, plain)
    if plain:
        return L + (D - L) * float(g.max())
    X = L.copy()
    for at, parts in _bands(L, D, size[0] / pic.shape[1] / 2, far):
        for v, q in zip(g, parts):
            X[at] += np.float32(v) * q
    return X


def in_pieces(rgba: np.ndarray, m: int, draw) -> np.ndarray:
    """draw(升の絵, m 倍の大きさ) を、少しずつ重なる升ごとに進めて、m 倍の 1 枚につなぐ。同時に進める数は、空きメモリに入るだけ"""
    h, w = rgba.shape[:2]

    def cuts(n):
        many = max(1, int(np.ceil((n - LAP) / PIECE)))
        at = np.linspace(0, n - LAP, many + 1).round().astype(int)
        return [(int(a), int(b) + LAP) for a, b in zip(at[:-1], at[1:])]
    out, ys, xs = np.empty((h * m, w * m, 4), np.uint8), cuts(h), cuts(w)

    def ramp(n, first):
        """升の、となりと重なる側だけ 0→1 に上がる重さ"""
        r = np.ones(n * m, np.float32)
        if not first:
            r[:LAP * m] = np.clip((np.arange(LAP * m, dtype=np.float32) + .5) / (LAP * m) * 2 - .5, 0, 1)        # まん中の半分で入れ替わる
        return r

    def one(at):
        (t, b), (l, r) = at                                              # noqa: E741
        return at, draw(np.ascontiguousarray(rgba[t:b, l:r]), ((r - l) * m, (b - t) * m))
    with ThreadPoolExecutor(room.at_once(NEED * (PIECE + LAP) ** 2)) as ex:
        rows = {}
        for ((t, b), (l, r)), big in ex.map(one, [(y, x) for y in ys for x in xs]):                              # noqa: E741
            row = rows.setdefault(t, np.empty(((b - t) * m, w * m, 4), np.uint8))
            _lay(row[:, l * m:r * m], big, ramp(r - l, l == 0)[None, :, None])
            if r == w:                                                   # 横に 1 段そろったら、上の段につなぐ
                _lay(out[t * m:b * m], rows.pop(t), ramp(b - t, t == 0)[:, None, None])
    return out


def _lay(under, over_, v):
    """under の上に、over_ を重さ v で重ねる（v が 1 の所は、そのまま）"""
    v = np.broadcast_to(v, (*over_.shape[:2], 1))[..., 0]
    solid = v >= 1
    under[solid] = over_[solid]
    soft = ~solid
    if soft.any():
        q = v[soft][:, None]
        under[soft] = np.uint8(np.rint(under[soft] * (1 - q) + over_[soft] * q))


def _four(a, clear):
    """計算する絵。clear：同じカット・同じ絵のどこかに、透明な所がある"""
    out, has = _over(a)
    return out if has or not clear else np.dstack([out, np.full(a.shape[:2], 255, np.float32)])


def _drawer(clear, style):
    """描き直し（split）：(計算する絵, 大きさ) → 計算する絵"""
    from .draw.enlarge_set import over, shrink, split_picture

    def draw(p, to):
        f, p = over(to), _back(p, clear)
        if to[0] * to[1] > WHOLE:
            big = in_pieces(p, max(2, int(round(to[0] / p.shape[1] * f))), lambda q, s: split_picture(q, s, style))
        else:
            big = split_picture(p, (int(round(to[0] * f)), int(round(to[1] * f))), style)
        return _four(shrink(big, to), clear)
    return draw


def decide(rgba: np.ndarray, k: float, style: str = "cel") -> Way:
    """絵を縮めて試し、k 倍にする時の混ぜ方を決める"""
    far, (pic, clear) = k > FAR + 1e-6, _over(rgba)
    noise, plain = noise_of(pic), blocks_of(rgba) > BLOCKS
    g, how = _learn(pic, FAR if far else k, _drawer(clear, style), noise, plain, far)
    return Way(g, noise, {"noise": round(noise, 2), "jpeg": plain, **how})


def enlarge(rgba: np.ndarray, size: tuple[int, int], style: str = "cel", teach: np.ndarray | None = None, way: Way | None = None) -> tuple[np.ndarray, dict]:
    """(size に拡大した RGBA, 決めたこと)。teach：混ぜ方を決めるのに使う、切り抜く前の絵（RGBA。無ければ rgba 自身）。way：もう決めてある混ぜ方（連番）
    redraw：描き直しの混ぜ具合（0：補間だけ　1：描き直しだけ）　miss：試しの外れ（0〜255）"""
    k = size[0] / rgba.shape[1]
    way = way or decide(rgba if teach is None else teach, k, style)
    pic, clear = _over(rgba)
    draw = _drawer(clear, style)
    h, w = pic.shape[:2]
    far = k > FAR + 1e-6
    g, noise, how, plain = way.mix, way.noise, way.told, way.told["jpeg"]
    if not far:
        X = _mix(pic, size, g, draw, noise, plain, False)
        return rim.finish(_back(X if plain or not how["tried"] else settle(X, pic, 8, noise), clear), rgba), how
    X, at = pic, (w, h)
    while at != tuple(size):                                             # 2 倍ずつ
        now = tuple(size) if size[0] / at[0] <= FAR + 1e-6 else (int(at[0] * 2), int(at[1] * 2))
        Y = _mix(X, now, g, draw, noise if X is pic else 0., plain, True)
        X, at = Y if plain else settle(Y, X, 8, noise if X is pic else 0.), now
    if k <= ONCE + 1e-6:
        X = (X + _mix(pic, size, g, draw, noise, plain, True)) / 2
    X = along(X, k / 2)
    return rim.finish(_back(np.clip(X, 0, 255) if plain else settle(X, pic, 3, noise), clear), rgba), how
