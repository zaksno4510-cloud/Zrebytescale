"""ぼけを解く：1 枚の絵から傷みを読み、逆算して戻す。明るさと色を、同じ縁でいっしょに解く。

  read    ぼけの大きさは「どんなぼけなら、この絵の波の強さの落ち方になるか」の確からしさ（周辺尤度）で読む。答えの分かる絵 8 枚では、
          σ 0.6・1.0・1.6 を、どれも 0.15 px ほどの外れで当てた。色のまだらは、明るさの平らな所の色のむらから
  solve   「ぼかして縮めたら入力に戻る」ことと「絵は平らな面と切れ味のよい縁でできている」ことを、交互に満たす。前者は波の上でぴったり解ける。
          色は明るさより広くにじんでいるので、色の面だけ大きいぼけで解く。縁の判定は明るさと色で共通なので、色が線の所でそろう。
          面の中のなだらかな変化（頬の赤み・空）は、縁と分けて取っておくので、段にならない
  Proof   証拠：入力の絵に跡の無い、明るい（暗い）すじを作らせない。細い線の外側に出る光りを切る
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np
import scipy.fft as FT
from scipy.optimize import minimize

from .diagnose import BLOCKS, blocks_of
from .stack import noise_of

LUMA = np.float32((.299, .587, .114))
TO = np.float32([[.299, .587, .114], [-.1687, -.3313, .5], [.5, -.4187, -.0813]])
BACK = np.float32(np.linalg.inv(TO))
SIDE, LOOKS, WAVES = 192, 3, 1200        # ぼけを読む升の大きさ・数、読む波の数
QUIET = 1.5                              # 0〜255：雑音の下限。これより小さく見込むと、わずかな食い違いを追って面がざらつく
SOFTEST, SHARPEST = 2.4, .15             # px：解くぼけの範囲
STEPS = (.0003, .002, .012, .064)        # 縁の判定を、少しずつ厳しくする
TURNS, POWER = 3, .4
HOLD = 3e-4                              # 前の絵に留まる強さ（ごく低い波で、単精度の桁落ちを防ぐ）
PROOF = 12.                              # 入力に見える細い跡の、何倍の強さのすじまで許すか
SPOT, SPECK = 1.6, .8                    # px：色のまだらの、ひとつの広がり。0〜255：これより弱いまだらは、無いのと同じ
EVENLY, OWNED = .83, .47                 # いちばん静かな升と、ふつうの升の、色のむらの比：まだらだけの絵で .83、細かい絵柄だけの絵では .47 まで
WIDEST = 3.2                             # px：解く色のにじみの上限
PRESSED = 1.15                           # px：JPEG や動画が、色だけに足すにじみ（画質 40〜92 の絵 6 枚で決めた）
PAIRED, COLOURED = .3, 40                # となりの px との色の差が、ひとつおきにだけある：小さい方が、大きい方のこの割合より少ない。それを見るのに要る、色の境の数
ROUND, ALIKE = 20, (8., 9., 1.2)         # px：まだらをならす広さ。0〜255：同じと見なす明るさ・色の差。px：先に色だけならす幅
CEL = .08, .2                            # 平らな塗りの割合が、これより少なければ塗りの絵、多ければセル塗り・字の絵
OWN, FADE = .3, (.35, .5)                # px：ぼけの無い絵でも、波の読みはこのくらいに出る（二乗で引く）。塗りの絵で引くのは、読みがこの範囲より小さい時だけ
CLEAN, SPREAD, TIGHT = 60, .18, .45      # 縁の幅を信じるのに要る縁の数。ぼけの無い縁の、変化の広がり（px²。画素の分）。ぼけがこれより大きければ、波の読みの方を使う
LINES, SLIM = 40, .35                    # 同じく、細い線の太り方を信じるのに要る数と、その上限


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

    def dict(self) -> dict:
        return {k: round(float(v), 2) for k, v in asdict(self).items()}


def _box(q, k):
    """k 倍の細かさの波が、k px の平均でどれだけ弱まるか"""
    z = np.where(np.abs(q) < 1e-9, 1., np.pi * q)
    return np.where(np.abs(q) < 1e-9, 1., np.sin(z) / (k * np.sin(z / k)))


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


def _blur_of(y, noise):
    """(ぼけ σ, 雑音)。2 倍の細かさの絵が、強さ exp(c)·f^-b の波でできているとして、それがぼけて縮んで、この絵になる確からしさを最大にする"""
    k = 2
    h, w = y.shape
    win = np.float32(np.outer(np.hanning(h), np.hanning(w)))
    win /= np.sqrt((win ** 2).mean())
    F = (np.fft.fft2((y - y.mean()) * win) / np.sqrt(h * w)).ravel()
    fy, fx = np.fft.fftfreq(h * k) * k, np.fft.fftfreq(w * k) * k                 # 入力の 1 px あたりの波
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]).ravel()
    go = np.flatnonzero(r > .04)
    go = np.random.default_rng(0).choice(go, min(WAVES, len(go)), replace=False)
    j, i = np.divmod(go, w)
    Y = np.stack([fy[j + a * h] for a in range(k) for _ in range(k)])             # 縮めると重なる、k×k 個の波
    X = np.stack([fx[i + b * w] for _ in range(k) for b in range(k)])
    A = np.abs(_box(Y, k) * _box(X, k)) ** 2
    r2, f2 = Y ** 2 + X ** 2, np.abs(F[go]) ** 2

    def cost(t):
        s, c, b, ln = t
        v = (np.exp(c) * (r2 + 1e-3) ** (-b / 2) * A * np.exp(-4 * np.pi ** 2 * s * s * r2)).sum(0) + np.exp(2 * ln)
        return float((f2 / v + np.log(v)).mean()) + (((b - 2.8) / .5) ** 2 * 2 + ((ln - np.log(noise)) / .3) ** 2) / len(go)
    best = None
    for s in (.4, 1.1):
        p = np.float64((s, 5., 2.8, np.log(noise)))
        start = np.stack([p, p + (.25, 0, 0, 0), p + (0, 2, 0, 0), p + (0, 0, .4, 0), p + (0, 0, 0, .3)])
        o = minimize(cost, p, method="Nelder-Mead", options=dict(maxiter=120, xatol=.01, fatol=5e-4, initial_simplex=start))
        best = o if best is None or o.fun < best.fun else best
    return abs(float(best.x[0])), float(np.exp(best.x[3]))


def _less(blur, cel, clean):
    """波の読みから、ぼけの無い絵でも出る分を引く。塗りの絵で、はっきりぼけた・汚れた物では引かない（少し強めに解いた方が、答えに近い）"""
    much = max(cel, clean * float(np.clip((FADE[1] - blur) / (FADE[1] - FADE[0]), 0, 1)))
    return float(np.sqrt(max(blur ** 2 - much * OWN ** 2, 0)))


def _step(y, noise, r=3):
    """ぼけ σ（上限）を、縁の幅から直に測る：両側が平らな、まっすぐな段の縁だけを集め、変化の広がり（分散）から画素の分を引く。
    縁のはっきりした絵ではほとんど正確で、塗りの絵では、いちばんはっきりした縁でもこれより甘い、という上限になる。縁が足りない・ぼけが大きい時は None"""
    out = []
    for a in (y, np.ascontiguousarray(y.T)):
        d = a[:, 1:] - a[:, :-1]
        if d.shape[1] < 2 * r + 3:
            return None
        slope = cv2.Sobel(a, cv2.CV_32F, 0, 1)[:, r:-r - 1]
        across = cv2.Sobel(a, cv2.CV_32F, 1, 0)[:, r:-r - 1]
        rise, far = a[:, 2 * r + 1:] - a[:, :-2 * r - 1], np.abs(d)
        high = np.abs(rise)
        here = far[:, r:-r]
        go = (high > max(24, 14 * noise)) & (np.abs(slope) < .2 * np.abs(across)) & (here >= cv2.dilate(far, np.ones((1, 2 * r + 1), np.uint8))[:, r:-r])
        go &= far[:, :-2 * r] + far[:, 2 * r:] < .03 * high + 1.2 * noise
        j, i = np.nonzero(go)
        w = d[j[:, None], i[:, None] + np.arange(2 * r + 1)] / rise[j, i][:, None]
        w = w[np.abs(w).sum(1) < 1.06 + 1.6 * noise / high[j, i]]                 # 行ったり来たりしない（線ではなく、段）
        at = np.arange(-r, r + 1)
        out.append(w @ (at * at) - (w @ at) ** 2)
    v = np.concatenate(out)
    got = float(np.sqrt(max(np.median(v) - SPREAD, 0))) if len(v) >= CLEAN else TIGHT
    return got if got < TIGHT else None


def _thin(y, noise, r=3):
    """同じく、細い線の太り方から：両側が同じ明るさで平らな、まっすぐな線だけを集め、変化の広がりから、画素の分と、線の太さの分（いちばん濃い線と同じ色だった時の太さ）を引く"""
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
    got = float(np.sqrt(max(np.median(v) - 1 / 12, 0))) if len(v) >= LINES else SLIM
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


def _bleed_of(c) -> float:
    """色のぼけ（σ、px）。明るさと同じ読み方を、縁の多い方の色の面に使う。c：(h, w, 2)"""
    much = [float(np.hypot(cv2.Sobel(q, cv2.CV_32F, 1, 0), cv2.Sobel(q, cv2.CV_32F, 0, 1)).mean()) for q in (c[..., 0], c[..., 1])]
    if max(much) < .4:                                                            # 色の縁が無い（白黒の絵など）
        return 0.
    q = np.ascontiguousarray(c[..., int(np.argmax(much))]) * 2                    # 色の差は明るさより小さいので、倍にして読む
    noise = max(float(noise_of(np.repeat(q[..., None], 3, 2))) / 1.3, .7)
    return float(np.median([_blur_of(t, noise)[0] for t in _busy(q)]))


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
    rough = noise_of(f)
    seen = [_blur_of(t, max(rough / 1.3, .5)) for t in _busy(y)]
    blur, noise = (float(np.median(q)) for q in zip(*seen))
    jpeg = float(np.clip((blocks_of(f) - BLOCKS) / .3, 0, 1))
    cel = float(np.clip((flat_share(y) - CEL[0]) / (CEL[1] - CEL[0]), 0, 1))
    m = _blots(y, (Y[..., 1], Y[..., 2]))
    blur = min(q for q in (_less(blur, cel, (1 - jpeg) * (1 - min(m / 2.5, 1))), _step(y, rough), _thin(y, rough)) if q is not None)
    blur = float(np.clip(blur + .2 * jpeg, SHARPEST, SOFTEST))                    # ます目の圧縮は、線のまわりに細かい汚れを足すので、ぼけが小さめに出る
    bleed = float(np.hypot(blur, max(1.6 * min(m / 2.5, 1), PRESSED * max(min(2 * jpeg, 1), paired))))
    if m < SPECK and jpeg < .3:                                                   # まだらや JPEG の汚れの無い絵なら、色のにじみも直に読める
        got = _bleed_of(Y[..., 1:])
        bleed = max(bleed, min(got, WIDEST)) if got > max(blur, OWN) + .3 else bleed
    m = max(m, 2.5 * jpeg)
    return Dirt(blur, max(noise * 1.2, QUIET + 3 * min(m / 2.5, 1)), bleed, m, jpeg, float(paired))          # 色の傷んだ絵は、明るさもざらついている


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

    def __init__(s, f, k, blur, noise, blots=None):
        s.k = k
        s.h, s.w = f.shape[:2]
        H, W = s.h * k, s.w * k
        fy, fx = np.fft.fftfreq(H)[:, None] * k, np.fft.rfftfreq(W)[None] * k
        r2, c = fy ** 2 + fx ** 2, (k - 1) / 2 / k
        base = _box(fy, k) * _box(fx, k) * np.exp(2j * np.pi * (fy + fx) * c)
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


def solve(pic: np.ndarray, dirt: Dirt, k: int = 2, flat: float = .1, start: np.ndarray | None = None, steps=STEPS, turns: int = TURNS) -> np.ndarray:
    """k 倍の細かさで、ぼけ・にじみ・まだらを解いた絵（ふちの 16 px ほどは当てにならないので、広めに渡して切る）。
    flat：面を平らにする強さ。start：解き始めの絵（無ければ、なめらかに拡大した入力）"""
    f = ycc(pic)
    S = Wave(f, k, (dirt.blur, dirt.bleed, dirt.bleed), (dirt.noise, max(dirt.noise * .8, QUIET), max(dirt.noise * .8, QUIET)), (0, dirt.blots, dirt.blots))
    X = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if start is None else ycc(start)
    proof = Proof(pic, k, dirt)
    for be in steps:
        for _ in range(turns):
            x, y = gaps(proof.cut(X))
            m = _size(x, y)
            sx, sy = _slow(x, m, k), _slow(y, m, k)
            x, y = x - sx, y - sy
            t = np.maximum(1 - flat / be * _size(x, y) ** (POWER - 2), 0)         # 小さな差は消し、大きな差は残す
            x, y = x * t + sx, y * t + sy
            X = S.solve(be * S.D + HOLD, be * (np.roll(x, 1, 1) - x + np.roll(y, 1, 0) - y) + HOLD * X)
    return np.clip(rgb(proof.cut(X)), 0, 255)
