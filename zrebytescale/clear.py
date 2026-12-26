"""ぼけを解く：1 枚の絵から傷みを読み、逆算して戻す。明るさと色を、同じ縁でいっしょに解く。

  read    ぼけの大きさは「どんなぼけなら、この絵の波の強さの落ち方になるか」の確からしさ（周辺尤度）で読む。答えの分かる絵 8 枚では、
          σ 0.6・1.0・1.6 を、どれも 0.15 px ほどの外れで当てた。色のまだらは、明るさの平らな所の色のむらから
          縮められた時の行き過ぎ（over）も読む。Lanczos や bicubic で縮めた絵は、輪郭のすぐ外が少し明るく（暗く）なっている。それを知らずに
          解くと、行き過ぎを本物の細かさと取り違えて、線のまわりに白いふちを、瞳の中に輪を作る
  solve   「ぼかして縮めたら入力に戻る」ことと「絵は平らな面と切れ味のよい縁でできている」ことを、交互に満たす。前者は波の上でぴったり解ける。
          色は明るさより広くにじんでいるので、色の面だけ大きいぼけで解く。縁の判定は明るさと色で共通なので、色が線の所でそろう。
          面の中のなだらかな変化（頬の赤み・空）は、縁と分けて取っておくので、段にならない
  Proof   証拠：入力の絵に跡の無い、明るい（暗い）すじを作らせない。細い線の外側に出る光りを切る
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import cv2
import numpy as np
import scipy.fft as FT
from scipy.optimize import minimize
from scipy.special import erf

from .diagnose import BLOCKS, blocks_of
from .stack import noise_of

LUMA = np.float32((.299, .587, .114))
TO = np.float32([[.299, .587, .114], [-.1687, -.3313, .5], [.5, -.4187, -.0813]])
BACK = np.float32(np.linalg.inv(TO))
SIDE, LOOKS, WAVES = 192, 3, 1200        # ぼけを読む升の大きさ・数、読む波の数
STRONG, REACH, SOME = (40., 24.), 6, 60  # 0〜255：強い縁と見なす段差（足りなければ、次を使う）。px：縁を片側へたどる長さ。縁の読みに要る縁の数
QUIET, STILL = 1.5, .5                   # 0〜255：雑音の下限。これより小さく見込むと、わずかな食い違いを追って面がざらつく。STILL は、線や縁のそばだけを解き直す時の下限
SOFTEST, SHARPEST = 2.4, .15             # px：解くぼけの範囲
STEPS = (.0003, .002, .012, .064)        # 縁の判定を、少しずつ厳しくする
TURNS, POWER = 3, .4
HOLD = 3e-4                              # 前の絵に留まる強さ（ごく低い波で、単精度の桁落ちを防ぐ）
PROOF = 12.                              # 入力に見える細い跡の、何倍の強さのすじまで許すか
SPOT, SPECK = 1.6, .8                    # px：色のまだらの、ひとつの広がり。0〜255：これより弱いまだらは、無いのと同じ
EVENLY, OWNED = .83, .47                 # いちばん静かな升と、ふつうの升の、色のむらの比：まだらだけの絵で .83、細かい絵柄だけの絵では .47 まで
WIDEST = 3.2                             # px：解く色のにじみの上限
PRESSED = 1.15                           # px：JPEG や動画が、色だけに足すにじみ（画質 40〜92 の絵 6 枚で決めた）
PAIRED, COLOURED = .16, 200              # となりの px との色の差が、ひとつおきにだけある：小さい方が、大きい方のこの割合より少ない。それを見るのに要る、色の境の数
SQUARED = .07                            # 8×8 の升にそろえた時だけ、細かい波が 0 になる割合がこれより多ければ、JPEG（圧縮していない絵は .03 まで、JPEG は画質 95 でも .2 から）
ROUND, ALIKE = 20, (8., 9., 1.2)         # px：まだらをならす広さ。0〜255：同じと見なす明るさ・色の差。px：先に色だけならす幅
MOVIE = 2.6                              # 0〜255：動画のコマに見込む雑音の下限。圧縮は、平らな所のざらつきは消すのに、線や縁のそばの値を狂わせるので、読みには出ない（crf 14〜32 の 50 枚で決めた）
CEL = .08, .2                            # 平らな塗りの割合が、これより少なければ塗りの絵、多ければセル塗り・字の絵
OWN, FADE = .35, (.4, .8)                # px：ぼけの無い絵でも、読みはこのくらいに出る（二乗で引く）。引くのは、読みがこの範囲より小さい時だけ
LINES, SLIM = 40, .35                    # 細い線の太り方を信じるのに要る線の数。px：ぼけがこれより大きければ、波の読みの方を使う
FOLDS = .08, .1, .4                      # 縁の折り返し（段差で割る）：両側ともこれより大きければ、ぼけの物差しにならない。これより小さければ塗りの境、これより大きければ細い線
SHY = .45, .75, .15                      # 縁の読みは、大きなぼけでは小さめに出る：この読みから、この読みにかけて、この割合まで足す
RIM = .12                                # 白いふちの量の、しきい（まわりの、いちばん明るい所をこえた分の合計÷線の深さの合計）
RIMS = (.33, .45, .503, .567, .655, .79, .924, 1.134, 1.434), (0., .1, .3, .45, .6, .8, 1., 1.3, 1.7)        # ふちがしきいに届く σ → 本当のぼけ（答えの分かる絵 22 枚の、まん中）
FAR = .15, .4                            # px：ふちの読みがほかの読みよりこれだけ小さければ、信じる割合を減らし始め、これだけ小さければ使わない（もともと明るいふちを描いた線など）
LEAN = .35, .8, 1.6                      # 圧縮された絵で、縁の読みへ寄せる割合：縁の読みがこれより小さい時の割合。px：この読みから、この読みにかけて、ぜんぶ寄せる
NEARBY, AGAIN = (1.5, 6.), (.45, .75)    # firmer：0〜255：この傾きから先を、線や縁のそばと見る。px：ぼけがこの範囲をこえたら使う（間は、なだらかに移る。小さなぼけは、読みの外れが響くので控えめに）
CELLS, TURN, OVERS = 24, 9, (0., .25, .5, .75, 1.)                       # 行き過ぎを読む時の、波の升の数・向きの区切り・試す量


def ycc(a: np.ndarray) -> np.ndarray:
    return np.float32(a) @ TO.T


def rgb(a: np.ndarray) -> np.ndarray:
    return np.float32(a) @ BACK.T


def soft(a: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(np.float32(a), (0, 0), float(s)).reshape(a.shape) if s > .05 else np.float32(a)


@dataclass
class Dirt:
    """絵から読んだ傷み"""
    blur: float          # 明るさのぼけ（ガウスの σ、px）
    noise: float         # 雑音（0〜255）
    bleed: float         # 色のぼけ（σ、px）
    blots: float         # 色のまだら（0〜255）
    jpeg: float          # JPEG のます目の跡（0〜1）
    paired: float = 0.   # 1：色が 2×2 px ずつ同じ値で並んでいる（動画の、半分の細かさの色を、そのまま引き伸ばした物）
    pressed: float = 0.  # 1：圧縮された絵（JPEG や動画。細かい波が消えている）
    over: float = 0.     # 縮められた時の、輪郭の行き過ぎ（0：面の平均で縮めた絵、.5：bicubic くらい、1：Lanczos）
    fine: float = QUIET  # 線や縁のそばを、もう一度強く解く時に見込む雑音（firmer）。測ったまま。noise の方は、面がざらつかないように、下限を付けた物

    def dict(self) -> dict:
        return {k: round(float(v), 2) for k, v in asdict(self).items()}


def _box(q, k):
    """k 倍の細かさの波が、k px の平均でどれだけ弱まるか"""
    z = np.where(np.abs(q) < 1e-9, 1., np.pi * q)
    return np.where(np.abs(q) < 1e-9, 1., np.sin(z) / (k * np.sin(z / k)))


@lru_cache(4)
def _lanczos(k):
    """k 倍の細かさの画素から 1 px を作る、Lanczos の重み（1 px あたりの位置, 重み）"""
    x = (np.arange(6 * k) + .5) / k - 3
    w = np.sinc(x) * np.sinc(x / 3)
    return x, w / w.sum()


def _passed(q, k, over=0.):
    """k 倍の細かさの波（入力の 1 px あたり q）が、縮めた後にどれだけ残るか"""
    flat = _box(q, k)
    if over <= 0:
        return flat
    x, w = _lanczos(k)
    return (1 - over) * flat + over * (np.cos(2 * np.pi * np.asarray(q, np.float64)[..., None] * x) @ w)


def shrink(q: np.ndarray, blur: float, over: float = 0.) -> np.ndarray:
    """2 倍の細かさの絵 q を、ぼかして（σ blur、縮めた後の px）縮めた絵。solve が思い描いているのと、同じ縮め方"""
    if over <= 0:
        return cv2.resize(soft(q, blur * 2), (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA).reshape(q.shape[0] // 2, q.shape[1] // 2, *q.shape[2:])
    w = over * _lanczos(2)[1]
    w[5:7] += (1 - over) / 2
    if blur > .03:
        r = int(np.ceil(6 * blur)) + 1
        g = np.exp(-(np.arange(-r, r + 1) / (2 * blur)) ** 2 / 2)
        w = np.convolve(w, g / g.sum())
    w, at = np.float32(w), (len(w) // 2 - 1,) * 2
    return cv2.sepFilter2D(np.float32(q), cv2.CV_32F, w, w, anchor=at, borderType=cv2.BORDER_REFLECT_101)[::2, ::2].reshape(q.shape[0] // 2, q.shape[1] // 2, *q.shape[2:])


def _shrunk(looks, noise) -> float:
    """縮められた時の行き過ぎ（Dirt.over）を、波の強さから読む。面の平均で縮めた絵の波は、細かいほどなだらかに弱まる。Lanczos や bicubic で
    縮めた絵の波は、中ほどまで弱まらず、いちばん細かい所で急に落ちる。絵の線の向きのかたよりに引かれないよう、波の強さは向きごとに自由にして比べる"""
    power = many = 0.
    for t in looks:
        h, w = t.shape
        win = np.float32(np.outer(np.hanning(h), np.hanning(w)))
        F = np.abs(np.fft.rfft2((t - t.mean()) * win / np.sqrt((win ** 2).mean()))) ** 2 / (h * w)
        i, j = (np.minimum((np.abs(q) * 2 * CELLS).astype(int), CELLS - 1) for q in (np.fft.fftfreq(h), np.fft.rfftfreq(w)))
        at = (i[:, None] * CELLS + j[None]).ravel()
        power, many = power + np.bincount(at, F.ravel(), CELLS ** 2), many + np.bincount(at, minlength=CELLS ** 2)
    fy, fx = (q.ravel() for q in np.meshgrid(*[(np.arange(CELLS) + .5) / (2 * CELLS)] * 2, indexing="ij"))
    go = (np.hypot(fy, fx) > .07) & (many > 0)
    p, n, fy, fx = power[go] / many[go], many[go], fy[go], fx[go]
    turn = np.minimum((np.arctan2(fy, fx) / (np.pi / 2) * TURN).astype(int), TURN - 1)
    Y, X = np.stack([fy, fy, 1 - fy, 1 - fy]), np.stack([fx, 1 - fx, fx, 1 - fx])                       # 縮めると重なる波
    r2, all_ = Y ** 2 + X ** 2, np.maximum(np.bincount(turn, n, TURN), 1)

    def cost(u, A):
        s, b, ln = u
        own, base = np.exp(2 * ln), (r2 ** (-b / 2) * A * np.exp(-4 * np.pi ** 2 * s * s * r2)).sum(0)
        g = np.bincount(turn, n * np.maximum(p - own, .05 * p) / base, TURN) / all_
        for _ in range(3):                                                        # 向きごとの強さ
            v = g[turn] * base + own
            z = g[turn] * base / v
            g = np.maximum(np.bincount(turn, n * z * g[turn] * (1 - z + z * p / v), TURN) / np.maximum(np.bincount(turn, n * z, TURN), 1e-9), 1e-9)
        v = g[turn] * base + own
        return float((n * (p / v + np.log(v))).sum()) + ((b - 2.8) / .7) ** 2 * 2 + ((ln - np.log(noise)) / .5) ** 2
    seen = [min((minimize(cost, (s, 2.8, np.log(noise)), args=(np.abs(_passed(Y, 2, a) * _passed(X, 2, a)) ** 2,), method="Nelder-Mead", options=dict(maxiter=150, xatol=.01, fatol=.05))
                 for s in (.3, .9)), key=lambda o: o.fun) for a in OVERS]
    fun = [o.fun for o in seen]
    i = int(np.argmin(fun))
    over = OVERS[i]
    if 0 < i < len(OVERS) - 1:                                                      # となりとの差から、間を読む
        lo, mid, hi = fun[i - 1:i + 2]
        over += OVERS[1] * .5 * (lo - hi) / max(lo - 2 * mid + hi, 1e-9)
    return over


def _busy(y, side=SIDE, many=LOOKS):
    """線の多い升（重ならないように）"""
    h, w = y.shape
    a, b = min(side, h), min(side, w)
    g = np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1))
    whole = cv2.integral(np.minimum(g, 200))
    at = [(j, i) for j in range(0, h - a + 1, max(a // 3, 1)) for i in range(0, w - b + 1, max(b // 3, 1))]
    score = [whole[j + a, i + b] - whole[j, i + b] - whole[j + a, i] + whole[j, i] for j, i in at]
    out = []
    for n in np.argsort(score)[::-1]:
        j, i = at[n]
        if all(abs(j - q) >= a * .6 or abs(i - r) >= b * .6 for q, r in out):
            out.append((j, i))
        if len(out) == many:
            break
    return [y[j:j + a, i:i + b] for j, i in out]


def _blur_of(y, noise, top=1., over=0.):
    """(ぼけ σ, 雑音)。2 倍の細かさの絵が、強さ exp(c)·f^-b の波でできているとして、それがぼけて縮んで、この絵になる確からしさを最大にする。
    top：読む波の細かさの上限（入力の 1 px あたり）"""
    k = 2
    h, w = y.shape
    win = np.float32(np.outer(np.hanning(h), np.hanning(w)))
    win /= np.sqrt((win ** 2).mean())
    F = (np.fft.fft2((y - y.mean()) * win) / np.sqrt(h * w)).ravel()
    fy, fx = np.fft.fftfreq(h * k) * k, np.fft.fftfreq(w * k) * k                 # 入力の 1 px あたりの波
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]).ravel()
    go = np.flatnonzero((r > .04) & (r < top))
    go = np.random.default_rng(0).choice(go, min(WAVES, len(go)), replace=False)
    j, i = np.divmod(go, w)
    Y = np.stack([fy[j + a * h] for a in range(k) for _ in range(k)])             # 縮めると重なる、k×k 個の波
    X = np.stack([fx[i + b * w] for _ in range(k) for b in range(k)])
    A = np.abs(_passed(Y, k, over) * _passed(X, k, over)) ** 2
    r2, f2 = Y ** 2 + X ** 2, np.abs(F[go]) ** 2

    def cost(t):
        s, c, b, ln = t
        v = (np.exp(c) * (r2 + 1e-3) ** (-b / 2) * A * np.exp(-4 * np.pi ** 2 * s * s * r2)).sum(0) + np.exp(2 * ln)
        return float((f2 / v + np.log(v)).mean()) + (((b - 2.8) / .5) ** 2 * 2 + ((ln - np.log(noise)) / .3) ** 2) / len(go)
    best = None
    for s in (.4, 1.1) if top == 1 else (.4, 1.1, 2.):
        p = np.float64((s, 5., 2.8, np.log(noise)))
        start = np.stack([p, p + (.25, 0, 0, 0), p + (0, 2, 0, 0), p + (0, 0, .4, 0), p + (0, 0, 0, .3)])
        o = minimize(cost, p, method="Nelder-Mead", options=dict(maxiter=120, xatol=.01, fatol=5e-4, initial_simplex=start))
        best = o if best is None or o.fun < best.fun else best
    return abs(float(best.x[0])), float(np.exp(best.x[3]))


def _rises(y):
    """一続きに上がる（下がる）所ごとに：いちばん急な 1 px が、段差ぜんたいの何割を受け持つか・段差・段の端から先の折り返し（段差で割る。小さい方, 大きい方）。
    塗りと塗りの境は折り返さず、細い線の縁は片側で折り返し、細い線が並ぶ所は両側で折り返す"""
    out = [np.zeros((4, 0), np.float32)]
    for a in (y, np.ascontiguousarray(y.T)):
        d = a[:, 1:] - a[:, :-1]
        if d.shape[1] < 2 * REACH + 3:
            continue
        m = np.abs(d)
        top = (m >= np.roll(m, 1, 1)) & (m > np.roll(m, -1, 1)) & (m > STRONG[-1] / 8)
        top[:, :REACH] = top[:, -REACH:] = False
        j, i = np.nonzero(top)
        sign, high, back = np.sign(d[j, i]), m[j, i].copy(), []
        for side in (-1, 1):
            on, end = np.ones(len(j), bool), i + (side > 0)
            for n in range(1, REACH + 1):
                v = d[j, i + side * n] * sign
                on &= v > 0
                high += np.where(on, v, 0)
                end = np.where(on, end + side, end)
            back.append(np.max([(a[j, end] - a[j, np.clip(end + n * side, 0, a.shape[1] - 1)]) * side * sign for n in (1, 2)], 0))
        out.append(np.stack([m[j, i], high, np.minimum(*back), np.maximum(*back)]) / np.stack([high, np.ones_like(high), high, high]))
    return np.hstack(out)


@lru_cache(1)
def _scales():
    """(ぼけ σ, その時の割合：塗りの境, その時の割合：ごく細い線)。線は、ぼけると痩せて低くなるので、同じぼけでも、1 px の受け持つ割合が大きい"""
    s = np.linspace(0, SOFTEST, 97)
    k = 1 / np.maximum(s, 1e-3)
    step = erf(k / 2 ** .5) - s * (2 / np.pi) ** .5 * (1 - np.exp(-k * k / 2))
    x = np.arange(9.)
    seen = []
    for at in np.linspace(0, .5, 11):                                              # 線が画素のどこに乗るか。いちばん鋭く見える所で比べる
        e = erf((np.arange(-.5, 9) - at) * k[:, None] / 2 ** .5)
        p = (e[:, 1:] - e[:, :-1])[:, :len(x)]
        seen.append(np.abs(np.diff(p, axis=1)).max(1) / p[:, 0])
    return s, np.minimum.accumulate(step), np.minimum.accumulate(np.max(seen, 0))


def _edged(rises):
    """ぼけ σ を、いちばん鋭い縁から。塗りと塗りの境（折り返さない縁）が足りれば、それだけで読む：答えの分かる絵 22 枚で、σ .3〜1.3 を .1 px ほどの外れで
    当てた。足りなければ、細い線の縁も、線の物差しで読んで使う（太い線では大きめに出るので、上限）。両側で折り返す所は、どれだけぼけても鋭く見えるので
    使わない。縁が足りなければ None"""
    share, high, less, more = rises
    s, step, line = _scales()
    much = np.clip((more - FOLDS[1]) / (FOLDS[2] - FOLDS[1]), 0, 1)
    flat = np.interp(-share, -step, s)
    for v, go, at in ((flat, more < FOLDS[1], .05), ((1 - much) * flat + much * np.interp(-share, -line, s), less < FOLDS[0], .1)):
        for least in STRONG:
            on = (high > least) & go
            if on.sum() >= SOME:
                got = float(np.quantile(v[on], at))
                return got * (1 + SHY[2] * float(np.clip((got - SHY[0]) / (SHY[1] - SHY[0]), 0, 1))) if at == .05 else got
    return None


def _rimmed(y, noise):
    """ぼけ σ を、戻しすぎた時に出る白いふちから：ぼけを σ と見て逆算すると、本当のぼけより大きい σ では、暗い線の両わきが、まわりのどこよりも明るくなる。
    そのふちの量（線の深さで割る）が RIM に届く σ を、答えの分かる絵で作った物差しで読み替える。絵の種類にほとんどよらず、JPEG やざらつきのある絵でも効く。
    暗い線が足りなければ None"""
    k, p = np.ones((5, 5), np.uint8), 10
    deep = cv2.morphologyEx(y, cv2.MORPH_CLOSE, k) - y
    line = deep > max(20, 8 * noise)
    if line.sum() < SOME:
        return None
    near, top, much = cv2.dilate(np.uint8(line), k) > 0, cv2.dilate(y, k) + 1.5 * noise, float(deep[line].sum())
    a = cv2.copyMakeBorder(y, p, p, p, p, cv2.BORDER_REFLECT)
    F = FT.rfft2(a)
    r2 = np.fft.fftfreq(a.shape[0])[:, None] ** 2 + np.fft.rfftfreq(a.shape[1])[None] ** 2

    def rim(s):
        G = np.exp(-2 * np.pi ** 2 * s * s * r2)
        return float(np.maximum(FT.irfft2(F * (G / (G * G + 1e-3)), a.shape)[p:-p, p:-p] - top, 0)[near].sum()) / much
    lo, hi = .1, 1.6
    if rim(hi) < RIM:
        return SOFTEST
    for _ in range(7):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if rim(mid) > RIM else (mid, hi)
    return float(np.interp((lo + hi) / 2, *RIMS))


def _agreed(own, edge, rim, wave) -> float:
    """三つの読み（波・縁・ふち）から、ぼけ σ をひとつに決める。大きく読み違えると線を削りすぎるので、低い方に寄せる。own：波の読み（圧縮で細かい波が
    消えた絵では None）"""
    if own is None and rim is not None and edge is not None:                       # JPEG や動画：小さなぼけはふちの読みが、大きなぼけは縁の読みが正しい
        return rim + (edge - rim) * (.5 if edge < rim else LEAN[0] + (1 - LEAN[0]) * (1 - _fall(edge, *LEAN[1:])))
    if own is None:
        return next(q for q in (edge, rim, wave) if q is not None)
    low = min(q for q in (own, edge) if q is not None)
    if rim is None:
        return low
    return low + (rim - low) / 2 * _fall(low - rim, *FAR)


def _squares(y) -> float:
    """JPEG の証拠：8×8 の升にそろえた時と、ずらした時の、細かい波が 0 になっている割合の差"""
    wave = np.float32([[np.sqrt((1 + (u > 0)) / 8) * np.cos((2 * x + 1) * u * np.pi / 16) for x in range(8)] for u in range(8)])
    fine, seen = np.add.outer(np.arange(8), np.arange(8)) >= 6, []
    for at in (0, 3, 4, 5):
        a = y[at:, at:]
        h, w = a.shape[0] // 8, a.shape[1] // 8
        b = a[:h * 8, :w * 8].reshape(h, 8, w, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
        b = b[np.ptp(b.reshape(-1, 64), 1) > 12]                                  # 平らな升は、どちらでも 0
        if len(b) < SOME:
            return 0.
        c = np.abs(wave @ b[np.linspace(0, len(b) - 1, min(len(b), 6000)).astype(int)] @ wave.T)
        seen.append(float((c[:, fine] < 1).mean()))
    return seen[0] - max(seen[1:])


def _fall(x, lo, hi):
    """lo までは 1、hi から先は 0"""
    return float(np.clip((hi - x) / (hi - lo), 0, 1))


def _own(blur, much):
    """読みから、ぼけの無い絵でも出る分を引く。はっきりぼけた物では、読みはそのままで正しいので、引かない"""
    return float(np.sqrt(max(blur ** 2 - much * _fall(blur, *FADE) * OWN ** 2, 0)))


def _thin(y, noise, over=0., r=3):
    """ぼけ σ（上限）を、細い線の太り方から直に測る：両側が同じ明るさで平らな、まっすぐな線だけを集め、変化の広がり（分散）から、画素の分と、
    線の太さの分（いちばん濃い線と同じ色だった時の太さ）を引く。線が足りない・ぼけが大きい時は None"""
    at, out = np.arange(-r, r + 1), {1: [], -1: []}
    for a in (y, np.ascontiguousarray(y.T)):
        if min(a.shape) < 2 * r + 3:
            return None
        lo, hi = a[:, :-2 * r], a[:, 2 * r:]
        base = (lo + hi) / 2
        high = np.abs(a[:, r:-r] - base)
        go = (high > max(30, 18 * noise)) & (np.abs(lo - hi) < .06 * high + 1.5 * noise)
        go &= np.maximum(np.abs(a[:, 1:1 - 2 * r] - lo), np.abs(a[:, 2 * r - 1:-1] - hi)) < .05 * high + 1.2 * noise
        go[[0, -1]] = False
        j, i = np.nonzero(go)
        sign = np.where(a[j, i + r] > base[j, i], 1, -1)
        up, w, down = ((a[(j + d)[:, None], i[:, None] + r + at] - base[j, i][:, None]) * sign[:, None] for d in (-1, 0, 1))
        much = [np.maximum(q.sum(1), 1e-3) for q in (up, w, down)]
        mid = [q @ at / m for q, m in zip((up, w, down), much)]                     # 線のまん中（上の行・この行・下の行）
        ok = (np.abs(mid[2] - mid[0]) < .4) & (np.abs(mid[0] + mid[2] - 2 * mid[1]) < .15) & (w[:, r] >= np.maximum(w[:, r - 1], w[:, r + 1])) & (w.min(1) > -.04 * high[j, i] - noise)
        v = np.stack([w @ (at * at) / much[1] - mid[1] ** 2, much[1], high[j, i]], 1)[ok]
        for s in out:
            out[s].append(v[sign[ok] == s])
    v = [np.concatenate(q) for q in out.values()]
    v = np.concatenate([q[:, 0] - np.minimum(q[:, 1] / np.quantile(q[:, 2], .98), 3) ** 2 / 12 for q in v if len(q)] or [np.zeros(0)])
    got = float(np.sqrt(max(np.median(v) - (1 - over) / 12, 0))) if len(v) >= LINES else SLIM
    return 1.15 * got if got < SLIM else None                                        # 1.15：窓の外へ広がった分


def _blots(y, c) -> float:
    """色のまだらの大きさ（0〜255）。明るさと連れ立って変わる色を引いて、升ごとの、いちばん静かな 1/4 で読む。

    まだらは絵じゅうに同じだけあり、絵の色は場所によって違う。静かな升とふつうの升の差から、絵の色の分を引く。平らな升がそろっていれば、そこでも読む
    """
    n, near = 24, 9
    h, w = (q // n for q in y.shape)
    if h * w < 9:
        return 0.

    def cells(q):
        return q[:h * n, :w * n].reshape(h, n, w, n).transpose(0, 2, 1, 3).reshape(h * w, -1)

    def band(q):
        return soft(q, 1.) - soft(q, 4.)

    def mean(q):
        return cv2.blur(np.float32(q), (near, near))
    g, five = soft(y, 1.), np.ones((5, 5), np.uint8)
    g = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8
    g = cells(cv2.blur(cv2.dilate(g, five), (5, 5)))
    calm = np.argpartition(g, n * n // 4, axis=1)[:, :n * n // 4]
    dy, whole, still = band(y), [], []
    v = mean(dy * dy) + 1.
    for q in c:
        d = band(q)
        e = cells(d - mean(d * dy) / v * dy) ** 2
        whole.append(np.sqrt(e.mean(1)))
        still.append(np.sqrt(np.take_along_axis(e, calm, 1).mean(1)))
    whole, still = np.mean(whole, 0), np.mean(still, 0)
    low, b, mid = np.quantile(still, (.05, .2, .5))
    fine = np.take_along_axis(g, calm, 1).mean(1)                                 # 静かな 1/4 の、絵柄の細かさ
    even = np.clip((b / max(np.quantile(whole, .2), .1) - .68) / .1, 0, 1)        # 静かな所にも同じだけあれば、まだら。輪郭のまわりにだけあれば、絵の色
    own = (OWNED * mid) ** 2 + (.15 * np.quantile(fine, .05)) ** 2                # 絵の色の分：升ごとの差と、絵柄の細かさから
    seen = [(min(b, np.sqrt(max(low ** 2 - own, 0) / (EVENLY ** 2 - OWNED ** 2))), even)]
    if (fine < 1.1).sum() >= max(6, .08 * len(fine)):
        seen.append((np.quantile(still[fine < 1.1], .25), 1.))
    return float(max(b / .36 * np.clip((b - .8) / .3, 0, 1) * e for b, e in seen))        # .36：広がり 1.6 px のまだらが、この読み方で残る割合


def _bleed_of(c, over=0.) -> float:
    """色のぼけ（σ、px）。明るさと同じ読み方を、縁の多い方の色の面に使う。c：(h, w, 2)"""
    much = [float(np.hypot(cv2.Sobel(q, cv2.CV_32F, 1, 0), cv2.Sobel(q, cv2.CV_32F, 0, 1)).mean()) for q in (c[..., 0], c[..., 1])]
    if max(much) < .4:                                                            # 色の縁が無い（白黒の絵など）
        return 0.
    q = np.ascontiguousarray(c[..., int(np.argmax(much))]) * 2                    # 色の差は明るさより小さいので、倍にして読む
    noise = max(float(noise_of(np.repeat(q[..., None], 3, 2))) / 1.3, .7)
    return float(np.median([_blur_of(t, noise, over=over)[0] for t in _busy(q)]))


def _paired(c) -> bool:
    """色が、2 px ずつ同じ値で並んでいるか。動画の色は半分の細かさで、多くの道具は、それをそのまま 2×2 px に並べる。c：(h, w, 2)"""
    def one(d):
        d = np.maximum(np.abs(d).max(2) - 3., 0)                                  # 3：0〜255 に丸めた時の揺れ
        a, b = d[:, ::2], d[:, 1::2]
        return max((a > 0).sum(), (b > 0).sum()) > COLOURED and min(a.sum(), b.sum()) < PAIRED * max(a.sum(), b.sum())
    return one(c[:, 1:] - c[:, :-1]) and one((c[1:] - c[:-1]).transpose(1, 0, 2))


def _unpair(Y) -> None:
    """2 px ずつ並んだ色を、なめらかにつなぐ（間を直線で埋めたのと、ちょうど同じになる）"""
    q = np.float32((.25, .5, .25))
    Y[..., 1:] = cv2.sepFilter2D(np.ascontiguousarray(Y[..., 1:]), cv2.CV_32F, q, q, borderType=cv2.BORDER_REPLICATE)


def flat_share(y) -> float:
    """平らな塗りの割合。塗りの絵は .07 まで、セル塗りや字の絵は .12 から"""
    g, k = soft(y, 1.), np.ones((5, 5), np.uint8)
    return float((cv2.dilate(g, k) - cv2.erode(g, k) < 1.5).mean())


def read(pic: np.ndarray) -> Dirt:
    """pic：RGB（0〜255）"""
    f = np.float32(pic[..., :3])
    if min(f.shape[:2]) < 24 or np.ptp(f) < 4:
        return Dirt(SHARPEST, QUIET, SHARPEST, 0., 0.)
    Y = ycc(f)
    y = Y[..., 0]
    paired = _paired(Y[..., 1:])
    if paired:
        _unpair(Y)
    rough, looks = noise_of(f), _busy(y)
    many = _busy(y, many=3 * LOOKS)
    over, rises = _shrunk(many, max(rough / 1.3, .5)), [_rises(t) for t in many]
    wave, noise = (float(np.median(q)) for q in zip(*(_blur_of(t, max(rough / 1.3, .5), over=over) for t in looks)))
    jpeg = float(np.clip((blocks_of(f) - BLOCKS) / .3, 0, 1))
    cel = float(np.clip((flat_share(y) - CEL[0]) / (CEL[1] - CEL[0]), 0, 1))
    m = _blots(y, (Y[..., 1], Y[..., 2]))
    pressed = paired or _squares(y) > SQUARED
    own = None if pressed else _own(wave, max(cel, (1 - jpeg) * (1 - min(m / 2.5, 1))))
    edges = sorted((q, i) for i, q in enumerate(map(_edged, rises)) if q is not None)
    rims = [q for q in (_rimmed(many[i], max(rough / 1.3, .5)) for i in ([i for _, i in edges] or range(len(many)))[:LOOKS]) if q is not None]
    blur = min(q for q in (_agreed(own, edges[0][0] if edges else None, float(np.median(rims)) if rims else None, wave), _thin(y, rough, over)) if q is not None)
    blur = float(np.clip(blur, SHARPEST, SOFTEST))
    bleed = float(np.hypot(blur, max(1.6 * min(m / 2.5, 1), PRESSED * max(min(2 * jpeg, 1), paired))))
    if m < SPECK and jpeg < .3:                                                   # まだらや JPEG の汚れの無い絵なら、色のにじみも直に読める
        got = _bleed_of(Y[..., 1:], over)
        bleed = max(bleed, min(got, WIDEST)) if got > max(blur, OWN) + .3 else bleed
    m = max(m, 2.5 * jpeg)
    much = max(noise * 1.2, QUIET + 3 * min(m / 2.5, 1), MOVIE * paired)          # 色の傷んだ絵は、明るさもざらついている
    return Dirt(blur, much, bleed, m, jpeg, float(paired), float(pressed), over, max(.7 * much if pressed or m > SPECK else noise, STILL))


def even(pic: np.ndarray, dirt: Dirt) -> tuple[np.ndarray, Dirt]:
    """(色のまだらを、近くの同じ明るさ・似た色の画素どうしで広くならした絵, 残った傷み)。まだらの無い絵は、そのまま。2×2 px ずつ並んだ色は、つなぐ"""
    if dirt.blots <= 0 and not dirt.paired:
        return pic, dirt
    Y, u = ycc(pic), 20.
    if dirt.paired:
        _unpair(Y)
    if dirt.blots <= 0:
        return rgb(Y), dirt
    seen = [soft(Y[..., 0], .6) * (u / ALIKE[0])] + [soft(Y[..., i], ALIKE[2]) * (u / ALIKE[1]) for i in (1, 2)]
    c = cv2.bilateralFilter(np.float32(np.dstack(seen)), 2 * ROUND + 1, u, ROUND / 2)[..., 1:] / (u / ALIKE[1])
    much = min(dirt.blots / 2.5, 1.)
    Y[..., 1:] += (c - Y[..., 1:]) * much
    return rgb(Y), replace(dirt, blots=dirt.blots * (1 - .7 * much), bleed=float(np.hypot(dirt.bleed, ALIKE[2] * much)))


def gaps(X):
    return np.roll(X, -1, 1) - X, np.roll(X, -1, 0) - X


class Wave:
    """縮め＋ぼけの逆を、波の上でぴったり解く。f：(h, w, 面)。blur・noise・blots：面ごと。実数の絵なので、波は半分だけ持つ"""

    def __init__(s, f, k, blur, noise, blots=None, over=0.):
        s.k = k
        s.h, s.w = f.shape[:2]
        H, W = s.h * k, s.w * k
        fy, fx = np.fft.fftfreq(H)[:, None] * k, np.fft.rfftfreq(W)[None] * k
        r2, c = fy ** 2 + fx ** 2, (k - 1) / 2 / k
        base = _passed(fy, k, over) * _passed(fx, k, over) * np.exp(2j * np.pi * (fy + fx) * c)
        s.A = np.complex64(np.stack([base * np.exp(-2 * np.pi ** 2 * b * b * r2) for b in blur], -1))
        s.D = np.float32(4 - 2 * np.cos(2 * np.pi * fy / k) - 2 * np.cos(2 * np.pi * fx / k))
        at = np.arange(s.w // 2 + 1) + s.w * np.arange(k)[:, None]                 # 細かい波の列 → 入力の波の列（右半分は、裏返しの共役）
        s.over, s.col = at > W // 2, np.where(at > W // 2, W - at, at)
        q = np.arange(W // 2 + 1) % s.w
        s.back, s.src = q > s.w // 2, np.where(q > s.w // 2, s.w - q, q)
        s.flip = -np.arange(s.h) % s.h
        y, x = np.fft.fftfreq(s.h)[:, None, None], np.fft.rfftfreq(s.w)[None, :, None]
        s.v = np.float64(noise) ** 2 * np.ones((1, 1, 1))
        if blots is not None and np.any(np.float64(blots) > 0):                   # まだらは、低い波ほど強い雑音
            s.v = s.v + np.float64(blots) ** 2 * 4 * np.pi * SPOT ** 2 * np.exp(-4 * np.pi ** 2 * SPOT ** 2 * (y * y + x * x))
        s.v = np.float32(np.broadcast_to(s.v, (s.h, s.w // 2 + 1, f.shape[2])))
        s.R = np.conj(s.A) * s.tile(FT.rfft2(np.float32(f), axes=(0, 1)) / s.v)
        s.AA = np.abs(s.A) ** 2

    def fold(s, a):
        """細かい波を、入力の波に重ねる"""
        a = a.reshape(s.k, s.h, *a.shape[1:]).sum(0)
        out = 0
        for over, col in zip(s.over, s.col):
            part = a[:, col]
            if over.any():
                part[:, over] = np.conj(part[:, over][s.flip])
            out = out + part
        return out

    def tile(s, z):
        """入力の波を、細かい波へ並べる"""
        out = z[:, s.src]
        out[:, s.back] = np.conj(out[:, s.back][s.flip])
        return np.tile(out, (s.k, 1, 1))

    def solve(s, den, more):
        """(AᴴA/v + den) X = Aᴴf/v + more。den：波ごと。more：絵の上の値"""
        den, vk = 1 / den[..., None], s.v * s.k ** 2
        q = (s.R + FT.rfft2(np.float32(more), axes=(0, 1))) * den
        z = s.fold(s.A * q) / (1 + s.fold(s.AA * den) / vk)
        return FT.irfft2(q - np.conj(s.A) * s.tile(z / vk) * den, s=(s.h * s.k, s.w * s.k), axes=(0, 1))


def _slow(d, m, k):
    """なだらかな変化だけの傾き（縁の所は、まわりから埋める）"""
    q = 1 / (1 + (m * k / 3) ** 4)
    n = soft(q, 2 * k) + 1e-3
    return soft(d * q, 2 * k) / n * np.minimum(n * 1.2, 1)


def _size(x, y):
    a = x * x + y * y
    return np.sqrt(cv2.transform(a, np.ones((1, a.shape[2]), np.float32)).reshape(*a.shape[:2], 1)) + np.float32(1e-6)


class Proof:
    """証拠：線を解くと、画素のます目に乗り切らない分が、線の外側の光り（明るいすじ）になって出る。入力の近くのどこよりも明るく、
    しかも細い明るい物があった跡も無い所は、光りとみなして切る（暗い方も同じ）"""

    def __init__(s, pic: np.ndarray, k: int, dirt: Dirt):
        f, near = ycc(pic), np.ones((5, 5), np.uint8)
        n = np.float32((dirt.noise, dirt.noise + dirt.blots, dirt.noise + dirt.blots))
        cross = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        def big(a):
            return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)

        def seen(q):                                                              # 細い物の跡の強さ
            return PROOF * big(cv2.dilate(np.maximum(q - n / 2, 0), near[:3, :3])) + n / 2
        s.up, s.down = seen(f - cv2.morphologyEx(f, cv2.MORPH_OPEN, cross)), seen(cv2.morphologyEx(f, cv2.MORPH_CLOSE, cross) - f)
        s.high, s.low = big(cv2.dilate(f, near)) + n, big(cv2.erode(f, near)) - n
        s.half = k >= 4 and k % 2 == 0                                            # 4 倍の細かさでは、すじを探すのは半分の大きさで足りる
        n = 3 * (k // 2 if s.half else k) | 1
        s.thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

    def cut(s, X: np.ndarray) -> np.ndarray:
        """X：明るさと色（ycc）、入力の k 倍"""
        q = cv2.resize(X, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) if s.half else X
        o, c = cv2.morphologyEx(q, cv2.MORPH_OPEN, s.thin), cv2.morphologyEx(q, cv2.MORPH_CLOSE, s.thin)
        if s.half:
            o, c = (cv2.resize(a, X.shape[1::-1], interpolation=cv2.INTER_LINEAR) for a in (o, c))
        return np.clip(X, np.minimum(s.low, c - s.down), np.maximum(s.high, o + s.up))


def solve(pic: np.ndarray, dirt: Dirt, k: int = 2, flat=.1, start: np.ndarray | None = None, steps=STEPS, turns: int = TURNS, power: float | None = None) -> np.ndarray:
    """k 倍の細かさで、ぼけ・にじみ・まだらを解いた絵（ふちの 16 px ほどは当てにならないので、広めに渡して切る）。
    flat：面を平らにする強さ（px ごとでもよい）。start：解き始めの絵（無ければ、なめらかに拡大した入力）。power：小さいほど、面は平らに、境は切り立つ"""
    f = ycc(pic)
    S = Wave(f, k, (dirt.blur, dirt.bleed, dirt.bleed), (dirt.noise, max(dirt.noise * .8, QUIET), max(dirt.noise * .8, QUIET)), (0, dirt.blots, dirt.blots), dirt.over)
    X = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if start is None else ycc(start)
    proof = Proof(pic, k, dirt)
    for be in steps:
        for _ in range(turns):
            x, y = gaps(proof.cut(X))
            m = _size(x, y)
            sx, sy = _slow(x, m, k), _slow(y, m, k)
            x, y = x - sx, y - sy
            t = np.maximum(1 - flat / be * _size(x, y) ** ((power or POWER) - 2), 0)                       # 小さな差は消し、大きな差は残す
            x, y = x * t + sx, y * t + sy
            X = S.solve(be * S.D + HOLD, be * (np.roll(x, 1, 1) - x + np.roll(y, 1, 0) - y) + HOLD * X)
    return np.clip(rgb(proof.cut(X)), 0, 255)


def firmer(pic: np.ndarray, dirt: Dirt, start: np.ndarray, k: int = 2) -> np.ndarray:
    """二度目。start：一度解いた絵。そこで線や縁のあった所のそばだけ、雑音を測ったまま（dirt.fine）に小さく見込んで、入力にもっと強く合わせて解き直す。
    面の中は、平らにする強さが前と変わらないので、ざらつかない。色の雑音は、はじめと同じに見込む（色まで強く合わせると、色の境が答えから離れる）。
    ぼけの無い絵では、そのまま返す"""
    much, noise = 1 - _fall(dirt.blur, *AGAIN), min(dirt.fine, dirt.noise)
    noise = dirt.noise * (noise / dirt.noise) ** much
    if noise > .95 * dirt.noise:
        return start
    g = soft(np.float32(start) @ LUMA, .5 * k)
    g = cv2.dilate(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) * (k / 8), np.ones((2 * k + 1,) * 2, np.uint8))
    near = np.clip((soft(g, k) - NEARBY[0]) / (NEARBY[1] - NEARBY[0]), 0, 1)[..., None]
    return solve(pic, replace(dirt, noise=noise), k, .1 * ((dirt.noise / noise) ** 2 * (1 - near) + near), start, STEPS[1:], 2)
