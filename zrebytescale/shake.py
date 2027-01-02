"""手ぶれ：シャッターが開いている間にカメラが動いた道のりを、絵だけから読み、逆算して戻す。

  read    道のりを、時間を等分した 6 つの点（折れ線）で表す。その道のりで逆算した絵が「すっきりしていて」（弱い傾きが少ない）、しかも
          もう一度ぶれさせると元の絵に戻る（ずれが雑音くらい）ものを探す。正しい道のりで解いた絵には、余計なすじや二重の線が出ないので、
          すっきり度は、正しい所だけで谷になる。谷へ下り始める所は、はっきりした縁から粗く読んだ広がりと、いろいろな向き・長さの直線
  none    ぶれていない絵は、直さない。全方向に同じだけぼけていると見た時より、はっきり良く合い、絵の別の場所でも同じ道のりで合う時だけ、ぶれ
          と見なす
  steady  読んだ道のりで、ぶれだけを戻す。大きさは変えない。残ったぼけは、いつもの直し方（clear・kirei）に任せる

  light   カメラの手ぶれは、光の量で足し合わされるが、画像の数は、光を 1/2.2 乗した物。そのまま戻すと波紋が出るので、どちらの足し算かも読んで、合わせる

絵の全体が同じだけ流れた時の物。動いている人や車だけが流れた絵・回ってぶれた絵は、直さない"""
from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil
from os import cpu_count

import cv2
import numpy as np
import scipy.fft as FT
from scipy.optimize import OptimizeWarning, minimize

from .clear import QUIET, _size, gaps, rgb, ycc
from .stack import noise_of

HELP = ("カメラの手ぶれで流れた絵や写真を、拡大の前に戻す。ぶれの向きと長さは、絵から読む（写真では、カメラの回りによる、場所ごとの違いも）。"
        "ぶれていない絵・はっきり言えない絵・動いた物だけが流れた絵は、そのまま。1 枚に 10 秒〜1 分ほど余分にかかる。戻した絵には、--map の地図は作れない")

HAND = ("向きと長さを自分で決めて、手ぶれを戻す：長さ（px）,向き（度。0：横、90：縦、45：右下がり）。例 --shake 5,30。短くて --unshake では見つからないぶれに。長すぎると、かえって乱れるので、短い方から試す。"
        "3 つ目は、ざらつきの抑え方（1〜8、既定 2。ざらついた写真や、画面を撮った写真は 3 くらい。例 --shake 5,30,3）。描いた絵に、加工で付いたぶれは、終わりに ,絵 を付ける（--shake 5,30,絵）。"
        "画面（zrebytescale ui）では、見ながら合わせられる")

CELL = 1024                              # px：大きい絵を、分けて戻す時の一辺
SIDE, FEW, LEAST = 256, 160, 96          # px：ぶれを読む所の大きさ・出発点をしぼる時の大きさ・読める絵のいちばん小さい辺
MANY = 12                                # 道のりの点と点の間を、いくつに分けて足すか
POINTS, TIP = 6, .5                      # 道のりの点の数。px：道のりの太さ（レンズと画素のぼけ）
TIPS = .5, .8, 1.2, 1.7, 2.3             # px：ぶれのほかに、全体のぼけがある時の太さ
LENGTHS = 3., 5., 7., 10., 14., 19., 25.                                   # px：直線の候補の長さ
PAD = 20                                 # px：絵の外側に見込む幅
FARTHEST = 100                           # px：人が決められる長さの上限
LONGEST, SHORTEST = 30., 2.              # px：読む道のりの長さの上限、これより短ければ、ぶれとは見なさない
WEAK = 6.                                # 0〜255：これより弱い傾きが多いほど、すっきりしていない
NUDGE = .8                               # px：谷の鋭さを見る時に、道のりの端を動かす長さ
MISFIT, BEND = .03, .002                 # ずれ（雑音との比の二乗）と、道のりの急な曲がりの重さ
STEPS = .002, .008, .032, .128           # 縁の判定を、少しずつ厳しくする
TURNS = 2                                # そのそれぞれで、くり返す回数
FLAT, SHARP = .3, .5                     # 面を平らにする強さ・境目の鋭さ
KEEN, AGAIN, LOSE = .03, .012, .03       # 谷の鋭さが、これより大きければ、ぶれと見なす。別の場所では、これだけ。全体のぼけと見た時より、点がこれ以上悪ければ、見なさない
ROUND = .88                              # 広がりが、丸いぼけとこれより似ていれば、ぶれと見なさない（全方向のぼけとして、いつもの直し方に任せる）
NEARLY, GAIN = .76, .02                  # これより似ている時は、全体のぼけと見た時より、点が GAIN 以上良いこと
TONE = 2.2                               # 写真：光の量と画像の数の関係（数＝光の 1/2.2 乗）
CAMERA, FLATS = 2., (.2, .06)            # 写真に見込む雑音の下限（0〜255）。戻す時に、面を平らにする強さ（描いた絵, 写真）
PATCH, SPOTS, REACH = 200, 14, 14        # 写真：広がりを起こす所の一辺・1 つの設定で見る数・広がりの半径
VOTES = (1., 1., .006), (1., 1., .02), (1., 1., .002), (1.5, 1., .006), (.7, 1., .006), (1., .75, .006)                 # 起こし方：ならす強さ・一辺の割合・縁のきびしさ
SMOOTH = 2.                              # 人が決めて戻す時の、ざらつきの抑え方の既定（向きや長さが少しずれても、乱れにくい値）
HELD = 8                                 # px：人が決めたぶれを戻す時、写真を、ぶれがこれより短くなるまでは小さくしない
LONG = 1000                              # px：写真を読む時の長い辺（大きい絵は、ここまで小さくして読む）
PLENTY = .03                             # これより当たれば、光の量での読み直しはしない
TRUE, CLEARER, HALF = .002, .01, .4      # 手ぶれと言うのに要る、半分の場所から残りの場所を当てる力（全方向のぼけと見た時との差）・戻した絵のすっきり度の伸び・合う場所の割合
LOST = -.8                               # 読んだ動きで消えるはずの細かさが、残るはずの細かさと比べて、これ（10 の何乗か）より残っていたら、手ぶれとは言わない
BETTER, ENOUGH = .005, 20                # 場所で違う動きと見るのに要る、合いの伸び（これより小さければ、絵の全体が同じ道のりと見る）・広がりの数
PALE = 8.                                # 写真：FLATS の強さのままで良い、薄い絵の明暗の幅（0〜255）
COLOR = 3.                               # 色の雑音を、明るさの何倍と見るか
ROUNDS = 0, .7, 1, 1.5, 2, 2.5, 3, 4     # px：手ぶれと比べる、全方向に同じだけのぼけ
MIDDLE = 14                              # px：絵を小さくせずに読む、ぶれの長さの上限
HOLD = 1.                                # 動きを磨く時に、起こした広がりとの合いを、どれだけ守るか
STIFF = 1e-4                             # 場所での違いが大きい動きほど、選びにくくする強さ
EASY = .8                                # px：広がりを比べる時のゆるさ
GROW = .8, 1., 1.25, 1.5, 1.8, 2.2       # 起こした広がりは短めに出るので、長さだけを、絵のすっきり度で決め直す倍率
OFF = 1.6                                # 雑音の何倍までの「ずれ」なら、合っていると見るか
COARSE = (8, .0007), (8, .002), (12, .0007), (12, .002), (12, .005), (20, .0007), (20, .002)      # 粗く読む時の、広がりの半径・縁のきびしさ


class Look:
    """絵のひとつの場所で、道のりの良さを測る。y：明るさ（0〜255）。noise：雑音"""

    def __init__(s, y: np.ndarray, noise: float, pad: int = PAD):
        h, w = y.shape
        s.y, s.noise, s.pad = np.float32(y), float(noise), pad
        s.size = FT.next_fast_len(h + 2 * pad, True), FT.next_fast_len(w + 2 * pad, True)
        s.wide = np.float32(cv2.copyMakeBorder(s.y, pad, s.size[0] - h - pad, pad, s.size[1] - w - pad, cv2.BORDER_REFLECT_101))
        s.own = np.s_[pad:pad + h, pad:pad + w]
        s.D = _steep(*s.size)
        q = pad + 8
        s.seen = np.s_[q:q + h - 16, q:q + w - 16]

    def rates(s, paths: np.ndarray, tip: float = TIP) -> tuple[np.ndarray, np.ndarray]:
        """道のり（n, 点, 2）ごとの (点：小さいほど良い, ずれ：雑音との比)。まとめて解くと速い"""
        A = np.stack([wave(p, tip, *s.size) for p in paths])
        AA, B, c, two = np.abs(A) ** 2 / s.noise ** 2, np.conj(A) / s.noise ** 2, np.float32(FLAT), dict(s=s.size, axes=(1, 2))
        own, seen = np.s_[:, s.own[0], s.own[1]], np.s_[:, s.seen[0], s.seen[1]]
        Fa = FT.rfft2(s.wide)[None]
        X = np.broadcast_to(s.wide, (len(A), *s.size))
        for n, be in enumerate(np.repeat(STEPS, TURNS)):
            x, y = _gaps(X)
            g = x * x + y * y + np.float32(1e-12)
            t = np.sqrt(np.sqrt(g, out=g), out=None) * g                            # 傾きの大きさの 1.5 乗
            t = np.maximum(1 - (c / np.float32(be)) / t, 0)
            x *= t
            y *= t
            F = (B * Fa + np.float32(be) * FT.rfft2(_back(x, y), axes=(1, 2))) / (AA + np.float32(be) * s.D + np.float32(1e-6))
            X, a = FT.irfft2(F, **two), FT.irfft2(F * A, **two)
            off, a[own] = a[own] - s.y, s.y                                        # 絵の外は分からないので、解いた絵から埋める
            if n + 1 < len(STEPS) * TURNS:
                Fa = FT.rfft2(a, axes=(1, 2))
        x, y = (v[seen] for v in _gaps(X))
        off = np.sqrt((off ** 2).mean((1, 2))) / s.noise
        weak = np.minimum(np.sqrt(x * x + y * y) / np.float32(WEAK), 1).mean((1, 2))
        return np.log(np.maximum(weak, 1e-3)) + MISFIT * off ** 2 + BEND * (np.diff(paths, 2, axis=1) ** 2).sum((1, 2)), off

    def rate(s, path: np.ndarray, tip: float = TIP) -> tuple[float, float]:
        return tuple(float(v[0]) for v in s.rates(np.float64(path)[None], tip))

    def still(s) -> tuple[float, float]:
        """ぶれは無く、全方向に同じだけぼけていると見た時の、(いちばん良い点, その時の太さ)"""
        return min((s.rate(np.zeros((2, 2)), t)[0], t) for t in (.35, *TIPS))

    def sharp(s, path: np.ndarray, tip: float = TIP) -> float:
        """谷の鋭さ：道のりの端が NUDGE px 動くだけ、回す・伸ばす・縮めると、点がどれだけ悪くなるか（いちばん小さい物）。
        本当のぶれなら、少しずれただけではっきり悪くなる。縁の多い絵や模様がたまたま良く見えただけの所は、平らで、ほとんど変わらない"""
        t = NUDGE / max(float(np.hypot(*(_along(path) - _middle(path)).T).max()), 1.)
        ways = [path @ np.float64([[np.cos(t), v * np.sin(t)], [-v * np.sin(t), np.cos(t)]]) for v in (1, -1)] + [path * (1 + v * t) for v in (1, -1)]
        v = s.rates(np.stack([path, *ways]), tip)[0]
        return float(v[1:].min() - v[0])

    def down(s, start: np.ndarray, tip: float = TIP, turns: int = 10, step: float = .15, draw=None) -> tuple[float, np.ndarray]:
        """谷を下りる：(点, 道のり)。start：道のりの点。draw があれば、道のりを決める値（draw(値) が道のり）。turns：傾きを測る回数の上限"""
        draw, best = draw or (lambda q: q.reshape(-1, 2)), [np.inf, start, 0]

        def both(q):
            """点と、その傾き（まとめて測る）"""
            e = np.eye(q.size) * step                                              # 細かく取ると、小さなでこぼこに引っかかる
            tries = np.stack([draw(v) for v in q + np.concatenate([0 * e[:1], e, -e])])
            v = 10 * np.concatenate([s.rates(tries[i:i + 4], tip)[0] for i in range(0, len(tries), 4)])        # 4 本ずつが、いちばん速い
            best[2] += 1
            if v[0] < best[0]:
                best[:2] = v[0], q.copy()
            if best[2] >= turns:                                                   # 谷の底で、行きつ戻りつしない
                raise StopIteration
            return v[0], (v[1:len(e) + 1] - v[len(e) + 1:]) / (2 * step)
        try:
            minimize(both, np.ravel(start), jac=True, method="BFGS", options=dict(maxiter=turns, gtol=2e-2))
        except StopIteration:
            pass
        path = draw(best[1])
        return float(best[0]) / 10, path - _middle(path)


@dataclass
class Shake:
    """読んだぶれ"""
    move: np.ndarray       # 時間を等分した点ごとの動き（px）。(点, 2)：絵の全体が同じ道のり（x, y）。(点, 6)：真ん中の道のりと、右へ・下へ、絵の隅まで行った時の違い
    tip: float             # px：ぶれのほかの、全体のぼけ
    gain: float            # ぶれていないと見た時より、どれだけ良く合うか
    light: bool = False    # 光の量で足し合わされている（カメラで撮った写真）。False：明るさの数のまま（描いた絵や、加工で付いたぶれ）
    shape: tuple = (1, 1)  # 絵の高さと幅（px）
    sure: bool = True      # 手ぶれと言い切れるか
    told: float = 0.       # 半分の場所から、残りの場所を当てる力
    hand: bool = False     # 人が決めた
    smooth: float = 1.     # 雑音を、読んだ値の何倍と見込むか（大きいほど、ざらつきやさざ波が出ないが、ぼけが残る）

    @property
    def path(s) -> np.ndarray:
        return s.move[:, :2]

    def at(s, places) -> np.ndarray:
        """場所（x, y。px）ごとの道のり（場所, 点, 2）"""
        return _paths(s.move, _ways(s.shape, places)) if s.move.shape[1] > 2 else np.repeat(s.move[None], len(places), 0)

    def scaled(s, k: float) -> Shake:
        return replace(s, move=s.move * k, shape=tuple(int(round(v * k)) for v in s.shape))

    @property
    def lengths(s) -> np.ndarray:
        """絵の縦横 5 か所ずつでの、道のりの長さ（px）"""
        h, w = s.shape
        return np.hypot(*np.moveaxis(np.diff(s.at([(x * w, y * h) for y in (.1, .3, .5, .7, .9) for x in (.1, .3, .5, .7, .9)]), axis=1), 2, 0)).sum(1)

    @property
    def length(s) -> float:
        return float(s.lengths.mean())

    @property
    def angle(s) -> float:
        """度：いちばん長い向き（0：横、90：縦、下向きが正）"""
        v = np.linalg.eigh(np.cov(_along(s.path).T))[1][:, 1]
        return float(np.degrees(np.arctan2(v[1], v[0])) % 180)

    @property
    def round(s) -> float:
        """広がりが、全方向に同じだけのぼけと、どれだけ似ているか（1：同じ）"""
        n = ceil(np.abs(s.path).max() + 4 * s.tip)
        a = spread(s.path, s.tip, n)
        b = spread(np.zeros((2, 2)), (np.trace(np.cov(_along(s.path).T)) / 2 + s.tip ** 2) ** .5, n)
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

    def dict(s) -> dict:
        q = s.lengths
        return {**({"hand": True} if s.hand else {}), "length": float(np.round(q.mean(), 1)), "angle": int(np.round(s.angle)) % 180, "light": s.light, **({"least": float(np.round(q.min(), 1)), "most": float(np.round(q.max(), 1))} if s.move.shape[1] > 2 else {})}


@lru_cache(8)
def _steep(h: int, w: int) -> np.ndarray:
    return np.float32(4 - 2 * np.cos(2 * np.pi * np.fft.fftfreq(h))[:, None] - 2 * np.cos(2 * np.pi * np.fft.rfftfreq(w))[None])


def _gaps(X):
    """となりとの差（右・下。端は、反対の端へつなぐ）"""
    x, y = np.empty_like(X), np.empty_like(X)
    np.subtract(X[:, :, 1:], X[:, :, :-1], out=x[:, :, :-1])
    np.subtract(X[:, :, 0], X[:, :, -1], out=x[:, :, -1])
    np.subtract(X[:, 1:], X[:, :-1], out=y[:, :-1])
    np.subtract(X[:, 0], X[:, -1], out=y[:, -1])
    return x, y


def _back(x, y):
    """_gaps の転置"""
    out = -x - y
    out[:, :, 1:] += x[:, :, :-1]
    out[:, :, 0] += x[:, :, -1]
    out[:, 1:] += y[:, :-1]
    out[:, 0] += y[:, -1]
    return out


def _middle(path: np.ndarray) -> np.ndarray:
    return (path[:-1] + path[1:]).mean(0) / 2


def _along(path: np.ndarray, many: int = 24) -> np.ndarray:
    t = np.linspace(0, len(path) - 1, many * (len(path) - 1) + 1)
    return np.stack([np.interp(t, np.arange(len(path)), path[:, i]) for i in (0, 1)], 1)


def wave(path: np.ndarray, tip: float, h: int, w: int) -> np.ndarray:
    """道のりのぶれが、絵の波をどう弱めるか（真ん中は動かさない）。道のりを細かい点に分け、縦と横の波の積を足す"""
    q = _along(path, MANY)
    q = (q[1:] + q[:-1]) / 2
    q = q - q.mean(0)
    y, x = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[:, None]
    a, b = (np.complex64(np.exp(-2j * np.pi * f * q[:, i] - 2 * np.pi ** 2 * tip ** 2 * f ** 2)) for f, i in ((y, 1), (x, 0)))
    return a @ b.T / np.float32(len(q))


def spread(path: np.ndarray, tip: float, n: int) -> np.ndarray:
    """道のりの広がり（一辺 2n+1 px）"""
    q, g = _along(path) - _middle(path), np.arange(-n, n + 1)
    a, b = (np.exp(-(g[None] - q[:, i:i + 1]) ** 2 / (2 * tip * tip)) for i in (1, 0))
    k = a.T @ b
    return k / max(k.sum(), 1e-9)


def _few(y, k, lam):
    """広がり k を戻した、傾きの数の少ない（はっきりした縁だけの）絵"""
    A = _wave_of(k, *y.shape)
    AA, B, D, X, be = np.abs(A) ** 2, np.conj(A) * FT.rfft2(y), _steep(*y.shape), y, 2 * lam
    while be < .3:
        a, b = gaps(X)
        on = a * a + b * b >= lam / be
        a, b = a * on, b * on
        X = FT.irfft2((B + be * FT.rfft2(np.roll(a, 1, 1) - a + np.roll(b, 1, 0) - b)) / (AA + be * D), s=y.shape)
        be *= 2
    return X


def _wave_of(k, h, w):
    a = np.zeros((h, w), np.float32)
    a[:k.shape[0], :k.shape[1]] = k
    return FT.rfft2(np.roll(a, (-(k.shape[0] // 2), -(k.shape[1] // 2)), (0, 1)))


def _tidy(k):
    """弱い点と、離れた小さなかけらを消し、真ん中にそろえた広がり"""
    k = np.maximum(k, 0)
    if k.max() <= 0:
        k[k.shape[0] // 2, k.shape[1] // 2] = 1
    k[k < .05 * k.max()] = 0
    many, at = cv2.connectedComponents(np.uint8(k > 0), connectivity=8)
    each = np.bincount(at.ravel(), k.ravel(), many)
    k = np.where(each[at] >= .1 * k.sum(), k, 0)
    k = k / k.sum()
    c = [(k.sum(1 - i) * np.arange(k.shape[i])).sum() for i in (0, 1)]
    return np.roll(k, [int(round(k.shape[i] // 2 - c[i])) for i in (0, 1)], (0, 1))


def rough(y: np.ndarray, n: int, lam: float, turns: int = 7, first: np.ndarray | None = None) -> np.ndarray:
    """ぶれの広がり（一辺 2n+1 px）の、粗い読み。小さくした絵から始めて、はっきりした縁の絵と、広がりを、交互に求める。y：明るさ（0〜1）"""
    sizes, k = [1.], first
    while first is None and n * sizes[-1] > 1.6:
        sizes.append(sizes[-1] / 2 ** .5)
    for s in sizes[::-1]:
        q = cv2.resize(y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else y
        r = max(ceil(n * s), 1)
        q = np.float64(cv2.copyMakeBorder(q, *[r + 2] * 4, cv2.BORDER_REFLECT_101))
        win = np.sqrt(np.outer(np.hanning(q.shape[0]), np.hanning(q.shape[1])))
        k = spread(np.zeros((2, 2)), .6, r) if k is None else k if k.shape[0] == 2 * r + 1 else _tidy(cv2.resize(k, (2 * r + 1,) * 2, interpolation=cv2.INTER_CUBIC))
        much = lam
        for _ in range(turns):
            num = den = 0
            for a, b in zip(gaps(_few(q, k, much)), gaps(q)):
                a, b = FT.rfft2(a * win), FT.rfft2(b * win)
                num, den = num + np.conj(a) * b, den + np.abs(a) ** 2
            k = _tidy(np.roll(FT.irfft2(num / (den + .01 * den.mean()), s=q.shape), (r, r), (0, 1))[:2 * r + 1, :2 * r + 1])
            much = max(much * .9, 1e-4)
    return k


def traced(k: np.ndarray, points: int = POINTS) -> list[np.ndarray]:
    """広がり k に合う道のり：直線と、曲がった線（右・左）のうち、よく合う物"""
    n = k.shape[0] // 2 + 2
    K, g = np.pad(k, 2), np.arange(-n, n + 1)
    d = np.stack([np.tile(g, len(g)), np.repeat(g, len(g))]) * 1.
    e, v = np.linalg.eigh((d * K.ravel()) @ d.T)
    far, near, t = max(e[1] - TIP ** 2, .2) ** .5, max(e[0] - TIP ** 2, .05) ** .5, np.linspace(-1, 1, points)[:, None]
    line, best = 3 ** .5 * far * t * v[:, 1], None

    def off(q):
        q = q.reshape(-1, 2)
        return (1e3 * (spread(q, TIP, n) - K) ** 2).sum() + .002 * (np.diff(q, 2, axis=0) ** 2).sum()
    for side in (1, -1):
        o = minimize(off, (line + side * 2 * near * (t * t - .35) * v[:, 0]).ravel(), method="BFGS", options=dict(maxiter=40))
        best = o if best is None or o.fun < best.fun else best
    return [line, best.x.reshape(-1, 2) - _middle(best.x.reshape(-1, 2))]


def _busiest(y, side):
    """いちばん縁の多い、一辺 side の所"""
    h, w = (min(side, v) for v in y.shape)
    a, b = gaps(cv2.GaussianBlur(np.float32(y), (0, 0), 1.))
    g = cv2.integral(np.minimum(np.hypot(a, b), 12))
    g = (g[h:, w:] - g[:-h, w:] - g[h:, :-w] + g[:-h, :-w])[::8, ::8]
    j, i = (8 * v for v in np.unravel_index(g.argmax(), g.shape))
    return y[j:j + h, i:i + w]


def line(q: np.ndarray) -> np.ndarray:
    """同じ速さの、まっすぐな道のり。q：両端の開き（x, y。px）"""
    return np.linspace(-.5, .5, POINTS)[:, None] * np.float64(q)[None]


def _apart(found: list, many: int) -> list:
    """(点, 道のり…) の良い順に、似た物を除いて many 個"""
    out = []
    for q in sorted(found, key=lambda q: q[0]):
        if len(out) < many and np.ptp(q[1]) < LONGEST and not any(_alike(q[1], p[1]) for p in out):
            out.append(q)
    return out


def _places(y: np.ndarray) -> list[np.ndarray]:
    """縁の多い所から順に、重ならない場所（1〜3 か所）"""
    h, w = y.shape
    if h * w < 2 * SIDE * SIDE or min(h, w) < SIDE:
        q = [min(v, SIDE * 3 // 2) for v in (h, w)]
        return [y[(h - q[0]) // 2:(h + q[0]) // 2, (w - q[1]) // 2:(w + q[1]) // 2]]
    a, b = gaps(cv2.GaussianBlur(np.float32(y), (0, 0), 1.))
    g = cv2.integral(np.minimum(np.hypot(a, b), 12))
    at = [(float(g[j + SIDE, i + SIDE] - g[j, i + SIDE] - g[j + SIDE, i] + g[j, i]), j, i)
          for j in np.linspace(0, h - SIDE, max(2, ceil(h / SIDE * 2))).astype(int) for i in np.linspace(0, w - SIDE, max(2, ceil(w / SIDE * 2))).astype(int)]
    out = []
    for _, j, i in sorted(at, reverse=True):
        if all(abs(j - v) >= SIDE or abs(i - u) >= SIDE for v, u in out):
            out.append((j, i))
    return [y[j:j + SIDE, i:i + SIDE] for j, i in out[:3]]


def _alike(a: np.ndarray, b: np.ndarray) -> bool:
    """ほぼ同じ道のりか（向きの逆は、同じと見る）"""
    return min(np.abs(a - b).max(), np.abs(a - b[::-1]).max()) < 1. + .1 * np.ptp(a, axis=0).max()


def read(pic: np.ndarray) -> Shake | None:
    """pic：RGB（0〜255）。カメラの動きでぶれた絵なら、その動き。ぶれていなければ（はっきり言えなければ）None"""
    f = np.float32(pic[..., :3])
    if min(f.shape[:2]) < LEAST or np.ptp(f) < 24:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)                           # 谷の底で、それ以上進めない時の知らせ
        warnings.filterwarnings("ignore", "The line search algorithm")
        got = _read(f)
        k = max(1., max(f.shape[:2]) / LONG)
        return got if got and (not got.light or _lost(_small(f, k), got.scaled(1 / k)) < LOST) else None                  # 描いた絵の読み方（_flat）には、別の確かめがある


def _lost(f: np.ndarray, shake: Shake, cell: int = 128) -> float:
    """shake が本当なら消えているはずの細かさは、消えているか：同じ細かさの中で、消えるはずの向きと、残るはずの向きの、強さの比（10 の何乗か。小さいほど、本当に消えている）"""
    y = ycc(f)[..., 0]
    y = 255 * (np.clip(y, 0, 255) / 255) ** (TONE if shake.light else 1)
    h, w = y.shape
    c = min(cell, h, w)
    at = [(j, i) for j in range(0, h - c + 1, c // 2) for i in range(0, w - c + 1, c // 2)]
    paths = replace(shake, shape=(h, w)).at([(i + c / 2, j + c / 2) for j, i in at])
    win = np.outer(np.hanning(c), np.hanning(c))
    fine = np.int64(np.hypot(np.fft.fftfreq(c)[:, None], np.fft.rfftfreq(c)) * 32)                                  # 細かさで分けた輪
    rings = [np.flatnonzero(fine == r) for r in range(1, 14)]
    sums = np.zeros((len(rings), 4))
    for (j, i), path in zip(at, paths):
        q = y[j:j + c, i:i + c]
        if q.std() < 4:                                                            # 何も写っていない所
            continue
        has, keeps = (np.abs(v).ravel() ** 2 for v in (np.fft.rfft2((q - q.mean()) / q.std() * win), wave(path, .3, c, c)))
        for s, ring in zip(sums, rings):
            o = ring[np.argsort(keeps[ring])]
            n = max(len(o) // 4, 1)
            s += has[o[:n]].mean(), has[o[-n:]].mean(), keeps[o[:n]].mean(), keeps[o[-n:]].mean()
    if not sums.any():
        return 0.
    real, told = (np.log10(np.maximum(a, 1e-12) / np.maximum(b, 1e-12)) for a, b in ((sums[:, 0], sums[:, 1]), (sums[:, 2], sums[:, 3])))
    return float(real[told < -.5][:6].mean()) if (told < -.5).any() else 0.


def _read(f: np.ndarray) -> Shake | None:
    k = max(1., max(f.shape[:2]) / LONG)
    got = _camera(_small(f, k)) if min(f.shape[:2]) / k >= 2 * LEAST else None
    if got and got.length < 1:                                                     # どの場所も、動いていない：光の量でも、少しだけ読んで確かめる
        look = _camera(_small(f, k), lit=True, votes=VOTES[:2])
        if not look or look.length < 1:
            return None
    photo = False
    if got and got.told < PLENTY:                                                  # 明暗の強い写真は、光の量で読む方が合う
        lit = _camera(_small(f, k), lit=True)
        photo = bool(lit and lit.sure and lit.told > 2 * max(got.told, 0))          # 光の量の方が、はっきり良く合う：描いた絵ではなく、写真
        got = lit if lit and (lit.sure, lit.told) > (got.sure, got.told) else got
    if got is None:                                                                # 小さい絵：場所が足りないので、初めから探す
        return _flat(f)
    got = replace(got.scaled(k), shape=f.shape[:2])
    fine = _flat(f, got.length) if got.move.shape[1] == 2 and not (photo and k > 1) else None                # 絵の全体が同じ道のり：描いた絵なら、もっと細かく合う
    return fine or (got if got.sure else None)


def _small(f, k):
    return f if k == 1 else cv2.resize(f, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)


def _flat(f: np.ndarray, length: float = 0) -> Shake | None:
    """絵の全体が同じ道のりのぶれ。大きい絵の長いぶれは、絵を 1/2・1/4 にして読んでから、元の大きさで合わせ直す。
    length：長さの見当（px。0：分からないので、どの大きさでも試す）"""
    able = [k for k in (1, 2, 4) if k == 1 or min(f.shape[:2]) >= k * 2 * SIDE]
    for k in able if not length else [next((k for k in able if length < k * MIDDLE), able[-1])]:
        got = _drawn(_small(f, k))
        if got and k > 1:
            looks = _looks(f, PAD * k)
            got = _sure(looks, looks[0].down(got.path * k, turns=14)[1], TIP)
        if got:
            return replace(got, shape=f.shape[:2])
    return None


def _looks(f: np.ndarray, pad: int = PAD) -> list[Look]:
    noise = max(float(noise_of(f)), QUIET)
    return [Look(p, noise, pad) for p in _places(ycc(f)[..., 0])]


def _sure(looks: list[Look], path: np.ndarray, tip: float) -> Shake | None:
    """道のり path を、ぶれと言えるか：谷が鋭く、元の絵によく合い、絵の別の場所でも、同じ道のりの所が谷になっている"""
    score, off = looks[0].rate(path, tip)
    got = Shake(path, tip, looks[0].still()[0] - score)
    if got.length < SHORTEST or got.round > ROUND or got.gain < (GAIN if got.round > NEARLY else -LOSE) or off > OFF:
        return None
    return got if all(look.sharp(path, tip) >= (AGAIN if i else KEEN) for i, look in enumerate(looks)) else None


def _drawn(f: np.ndarray) -> Shake | None:
    """描いた絵 f の、ぶれ（明るさの数のまま足し合わされ、絵の全体が同じ道のり）"""
    looks = _looks(f)
    L, quick = looks[0], Look(_busiest(looks[0].y, FEW), looks[0].noise)
    with ThreadPoolExecutor(min(cpu_count() or 1, 8)) as pool:
        for path in _seek(pool, L, quick):                                         # 点の良い順に、ぶれと言える物を探す
            wide = min((L.rate(path, t)[0], t) for t in TIPS[:3])[1]
            if wide != TIP:
                path = L.down(path, wide, turns=8)[1]
            got = _sure(looks, path, wide)
            if got:
                return got
    return None


def _seek(pool, L: Look, quick: Look) -> list[np.ndarray]:
    """谷の底にある道のりを、点の良い順に 4 つまで。出発点は、直線と、粗く読んだ広がりから起こした物"""
    ends = [r * np.float64([np.cos(np.radians(t)), np.sin(np.radians(t))]) for r in LENGTHS for t in range(0, 180, 10)]
    lines = _apart([(r[0], line(q), q) for q, r in zip(ends, pool.map(lambda q: quick.rate(line(q)), ends))], 6)
    lines = _apart(list(pool.map(lambda q: quick.down(q[2], turns=8, draw=line), lines)), 3)
    bent = [p for got in pool.map(lambda q: traced(rough(L.y / 255, *q)), COARSE) for p in got]
    bent = _apart([(r[0], p) for p, r in zip(bent, pool.map(quick.rate, bent))], 5)
    bent = list(pool.map(lambda q: quick.down(q[1], turns=8), bent))
    first = _apart([q for q in lines + bent if q[0] < quick.still()[0] + .1 and Shake(q[1], 0, 0).length >= SHORTEST], 4)
    return [p for _, p in _apart(list(pool.map(lambda q: L.down(q[1], turns=14), first)), 4)]


# ── 写真：場所ごとに違うぶれ ─────────────────────────────

def _even(y: np.ndarray, soft: float) -> np.ndarray:
    """明かりのむらを除いた明るさ。soft：画面の網目や雑音をならす強さ（px）"""
    y = cv2.GaussianBlur(np.float32(y), (0, 0), soft)
    return y / (cv2.GaussianBlur(y, (0, 0), 25) + 8) - 1


def _spots(y: np.ndarray, side: int) -> list[tuple[int, int]]:
    """絵を縦横に区切り、それぞれでいちばん縁の多い、一辺 side の所（上, 左）。縁の多い順に SPOTS か所まで"""
    h, w = y.shape
    a, b = gaps(cv2.GaussianBlur(np.float32(y), (0, 0), 1.))
    g = cv2.integral(np.minimum(np.hypot(a, b), .1))
    g = g[side:, side:] - g[:-side, side:] - g[side:, :-side] + g[:-side, :-side]
    found, out = [], []
    for rows in np.array_split(np.arange(0, g.shape[0], 8), min(4, ceil(g.shape[0] / 8))):
        for cols in np.array_split(np.arange(0, g.shape[1], 8), min(6, ceil(g.shape[1] / 8))):
            q = g[np.ix_(rows, cols)]
            j, i = np.unravel_index(q.argmax(), q.shape)
            found.append((float(q[j, i]), int(rows[j]), int(cols[i])))
    for v, j, i in sorted(found, reverse=True):
        if v > .1 * max(found)[0] and all(max(abs(j - q), abs(i - p)) > side / 2 for q, p in out):
            out.append((j, i))
    return out[:SPOTS]


def _ways(shape: tuple, middles) -> np.ndarray:
    """絵の中の場所 middles（x, y）ごとに、カメラの動き（時刻, 6）から、そこの道のり（時刻, 2）を出す行列（場所, 2, 6）"""
    h, w = shape
    q = (np.float64(middles) - (w / 2, h / 2)) / (np.hypot(h, w) / 2)
    return np.stack([np.stack([one, no, u, no, v, no], 1) if x else np.stack([no, one, no, u, no, v], 1)
                     for u, v, one, no in [(q[:, 0], q[:, 1], np.ones(len(q)), np.zeros(len(q)))] for x in (True, False)], 1)


def _paths(move: np.ndarray, ways: np.ndarray) -> np.ndarray:
    return np.einsum("tk,nak->nta", move, ways)


def _fitted(shapes: np.ndarray, ways: np.ndarray, tips: np.ndarray, pool, others: tuple | None = None) -> tuple:
    """場所ごとに起こした広がり shapes に、いちばん多くの場所で合う、1 つのカメラの動き：(動き, 場所ごとの合い, 手ぶれではなく全方向に同じだけのぼけと見た時の合い, 動きの悪さを測る関数)。others：合いを調べる場所を、合わせた場所と別にする時（広がり, 行列, 太さ）"""
    n = shapes.shape[1] // 2 + 3
    g = np.arange(-n, n + 1)

    def ready(shapes, ways, tips):
        want = np.stack([cv2.GaussianBlur(np.pad(k, 3), (0, 0), EASY) for k in shapes])
        return want / np.sqrt((want ** 2).sum((1, 2), keepdims=True)), ways, 2 * (tips ** 2 + 2 * EASY ** 2)[:, None, None]
    mine = ready(shapes, ways, tips)
    fine = np.stack([np.interp(np.linspace(0, POINTS - 1, 8 * POINTS - 7), np.arange(POINTS), e) for e in np.eye(POINTS)], 1)

    def alike(move, slope=False, more=0., of=mine):
        want, ways, wide = of
        wide = wide + 2 * more
        q = np.einsum("ut,ntk->nuk", fine, _paths(move, ways))
        q = q - q.mean(1, keepdims=True)
        dx, dy = (g - q[:, :, i:i + 1] for i in (0, 1))
        x, y = np.exp(-dx ** 2 / wide), np.exp(-dy ** 2 / wide)
        k = y.transpose(0, 2, 1) @ x
        size = np.sqrt((k * k).sum((1, 2)))
        hit = (k * want).sum((1, 2)) / size
        if not slope:
            return hit
        G = (want - (hit / size)[:, None, None] * k) / size[:, None, None]         # 合いを、広がりの各点で微分した物
        a = np.stack([((y @ G) * x * dx).sum(2), ((x @ G.transpose(0, 2, 1)) * y * dy).sum(2)], 2) * 2 / wide
        a = (a - a.mean(1, keepdims=True)) * (hit > .5)[:, None, None]
        return hit, np.einsum("ut,nuk,nkm->tm", fine, a, ways)

    def cost(v, free, slope=True):
        m = np.zeros((POINTS, 6))
        m[:, :free] = v.reshape(POINTS, free)
        bend, far = np.diff(m, 2, axis=0), np.ptp(m[:, 2:], axis=0)
        got = alike(m, slope)
        J = -np.maximum((got[0] if slope else got) - .5, 0).mean() + 4e-4 * (bend ** 2).sum() + STIFF * (far ** 2).sum()
        if not slope:
            return J
        d = -got[1] / len(ways)
        for n, c in enumerate((1, -2, 1)):
            d[n:n + POINTS - 2] += 8e-4 * c * bend
        d[m[:, 2:].argmax(0), np.arange(2, 6)] += 2 * STIFF * far
        d[m[:, 2:].argmin(0), np.arange(2, 6)] -= 2 * STIFF * far
        return J, d[:, :free].ravel()
    t = np.linspace(-.5, .5, POINTS)[:, None]
    found = []
    for free, turns in ((2, (0,)), (6, (-12, -8, -4, -2, 0, 2, 4, 8, 12))):       # 絵の全体が同じ道のり・場所で違う道のり
        tries = [(t * np.float64([[r * np.cos(a), r * np.sin(a), 0, turn, -turn, 0]]))[:, :free] for r in (.1, 2, 4, 6, 10, 15, 20)
                 for a in np.radians(range(0, 180, 15)) for turn in turns]
        tries = [m for _, m in sorted(zip(pool.map(lambda m: cost(m, free, False), tries), tries), key=lambda q: q[0])[:12:3]]                       # noqa: B023
        found.append(min(pool.map(lambda m: minimize(cost, m.ravel(), (free,), jac=True, method="BFGS", options=dict(maxiter=60)), tries), key=lambda o: o.fun))                # noqa: B023
    same, each = found
    best = np.zeros((POINTS, 6))
    best[:, :2] = same.x.reshape(POINTS, 2)
    if len(ways) >= ENOUGH and each.fun < same.fun - BETTER:
        best = each.x.reshape(POINTS, 6)
    best = best - _middle(best)
    of = ready(*others) if others else mine
    return best, alike(best, of=of), max((alike(np.zeros((POINTS, 6)), more=q * q, of=of) for q in ROUNDS), key=np.mean), cost


def _sparse(y: np.ndarray, path: np.ndarray, size: tuple, pad: int) -> float:
    """道のりを戻した絵の、傾きの偏り（はっきりした縁だけが残るほど小さい。濃淡の強さに左右されない）"""
    X = _solved(y[..., None], path, 3., .2, pad, size)[..., 0]
    x, v = gaps(cv2.GaussianBlur(X, (0, 0), 1.))
    g = (x * x + v * v)[10:-10, 10:-10]
    return float(np.log(np.sqrt(g).mean() / np.sqrt(g.mean())))


class _Clear(Look):
    """写真の、ひとつの場所：道のりの良さを、戻した絵の傾きの偏り（_sparse と同じ）で測る"""

    def rates(s, paths: np.ndarray, tip: float = TIP) -> tuple[np.ndarray, np.ndarray]:
        A = np.stack([wave(p, tip, *s.size) for p in paths])
        AA, B, two = np.abs(A) ** 2 / s.noise ** 2, np.conj(A) / s.noise ** 2, dict(s=s.size, axes=(1, 2))
        own, seen = np.s_[:, s.own[0], s.own[1]], np.s_[:, s.seen[0], s.seen[1]]
        Fa, X = FT.rfft2(s.wide)[None], np.broadcast_to(s.wide, (len(A), *s.size))
        for be in np.float32(np.repeat((.002, .008, .032, .128), 2)):
            x, y = _gaps(X)
            t = np.maximum(1 - np.float32(.2) / be * (x * x + y * y + np.float32(1e-12)) ** np.float32(-.75), 0)
            F = (B * Fa + be * FT.rfft2(_back(x * t, y * t), axes=(1, 2))) / (AA + be * s.D + np.float32(1e-6))
            X, a = FT.irfft2(F, **two), FT.irfft2(F * A, **two)
            off, a[own] = a[own] - s.y, s.y
            Fa = FT.rfft2(a, axes=(1, 2))
        h, w = s.size
        soft = np.float32(np.exp(-2 * np.pi ** 2 * (np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None] ** 2)))
        x, y = (v[seen] for v in _gaps(FT.irfft2(F * soft, **two)))
        g, off = x * x + y * y, np.sqrt((off ** 2).mean((1, 2))) / s.noise
        return np.log(np.sqrt(g).mean((1, 2)) / np.sqrt(g.mean((1, 2)))) + .03 * np.maximum(off - 1, 0) ** 2, off


def _polished(looks: list[Look], ways: np.ndarray, move: np.ndarray, cost, pool) -> np.ndarray:
    """動きを、戻した絵がすっきりする向きへ磨く。cost：場所ごとに起こした広がりとの合い（離れすぎないように、いっしょに見る）"""
    free, near = move.shape[1], np.eye(2 * POINTS).reshape(-1, POINTS, 2) * .15
    time = np.stack([np.cos(np.pi * k * (np.arange(POINTS) + .5) / POINTS) for k in range(1, POINTS)], 1) * [1, .7, .5, .35, .25]                       # ゆっくりした動きほど、大きく動かす
    size, best = np.float64([1, 1, 2, 2, 2, 2])[:free], [np.inf, move, 0]

    def one(q):
        look, path = q
        v = np.concatenate([path[None], path + near])
        v = np.concatenate([look.rates(v[i:i + 5])[0] for i in range(0, len(v), 5)])
        return v[0], ((v[1:] - v[0]) / .15).reshape(POINTS, 2)

    def both(q):
        m = move + time @ q.reshape(-1, free) * size
        v, d = zip(*pool.map(one, zip(looks, _paths(m, ways[:, :, :free]))))
        far, pull = cost(m.ravel(), free)
        J, G = np.mean(v) + HOLD * far, np.einsum("ntx,nxk->tk", d, ways[:, :, :free]) / len(looks) + HOLD * pull.reshape(POINTS, free)
        best[2] += 1
        if J < best[0]:
            best[:2] = J, m
        if best[2] >= 15:
            raise StopIteration
        return 60 * J, 60 * (time.T @ G * size).ravel()
    try:
        minimize(both, np.zeros((POINTS - 1) * free), jac=True, method="BFGS", options=dict(maxiter=15))
    except StopIteration:
        pass
    return best[1] - _middle(best[1])


def _camera(f: np.ndarray, say=None, lit: bool = False, votes: tuple = VOTES) -> Shake | None:
    """写真 f の、カメラの動き：場所ごとに別々に起こしたぶれの広がりが、1 つの動きで説明できる時だけ返す"""
    y = ycc(f)[..., 0]
    if lit:                                                                        # 光の量（ぶれは、この上で足し合わされている）にしてから読む
        y = 255 * (np.clip(y, 0, 255) / 255) ** TONE
    side = min(PATCH, min(y.shape) * 2 // 3)
    with ThreadPoolExecutor(min(cpu_count() or 1, 8)) as pool:
        shapes, middles, tips = [], [], []
        for soft, part, lam in votes:
            q, n = _even(y, soft), int(side * part)
            at = _spots(q, n)

            def one(a):
                z = q[a[0]:a[0] + n, a[1]:a[1] + n]                                  # noqa: B023
                return rough(np.float32((z - z.mean()) / (4 * z.std() + 1e-6)), REACH, lam)                                 # noqa: B023
            shapes += pool.map(one, at)
            middles += [(i + n / 2, j + n / 2) for j, i in at]
            tips += [(TIP ** 2 + soft ** 2) ** .5] * len(at)
        shapes, ways, tips = np.stack(shapes), _ways(y.shape, middles), np.float64(tips)
        move, hit, none, cost = _fitted(shapes, ways, tips, pool)
        half = np.sum(np.int64(middles) // side, 1) % 2 == 0                       # 市松に分けて、片方の場所だけで読んだ動きが、もう片方の場所に合うか
        told = np.mean([v for a in (half, ~half) if 3 < a.sum() < len(a) - 3 for v in np.subtract(*_fitted(shapes[a], ways[a], tips[a], pool, (shapes[~a], ways[~a], tips[~a]))[1:3])] or [0.])
        at = _spots(_even(y, 1.), side)
        ways, pad = _ways(y.shape, [(i + side / 2, j + side / 2) for j, i in at]), REACH * 2
        size = (FT.next_fast_len(side + 2 * pad, True),) * 2
        cuts = [y[j:j + side, i:i + side] for j, i in at]
        clear = [np.mean(list(pool.map(lambda q: _sparse(q[0], q[1], size, pad), zip(cuts, _paths(move * k, ways))))) for k in (0, *GROW)]      # noqa: B023
        k = GROW[int(np.argmin(clear[1:]))]
        move = (move if move[:, 2:].any() else move[:, :2]) * k
        if lit and told > TRUE and clear[0] - min(clear[1:]) > CLEARER:
            move = _polished([_Clear(q, 2.) for q in cuts[:8]], ways[:8], move, cost, pool)
    got = Shake(move, TIP, clear[0] - min(clear[1:]), True, y.shape)
    if say:                                                                        # 境目を決め直す時に、数字を見る
        say(f"{'光' if lit else '数'} {'場所ごと' if move.shape[1] > 2 else '全体同じ'} 票 {len(hit)} 合い {np.median(hit):.2f} .8以上 {(hit > .8).mean():.0%} 丸との差 {(hit - none).mean():+.3f} 長さ×{k} {got.length:.1f}（{got.lengths.min():.0f}〜{got.lengths.max():.0f}） すっきり {got.gain:+.3f} 半分で当てる {told:+.4f}")
    got.told = float(told)
    got.sure = len(hit) >= ENOUGH and bool(got.length > SHORTEST and told > TRUE and got.gain > CLEARER and (hit > .8).mean() > HALF)
    return got if len(hit) * len(VOTES) >= ENOUGH * len(votes) else None


def shrunk(shake: Shake, h: int, w: int) -> float:
    """写真のぶれを、何分の 1 の大きさで戻すか"""
    k = max(1., max(h, w) / LONG)
    return min(k, max(1., shake.length / HELD)) if shake.hand else k                 # 人が決めた短いぶれは、小さくすると消えてしまう：ぶれが HELD px より短くならない所まで


def steady(pic: np.ndarray, shake: Shake, noise: float | None = None, flat: float | None = None, small: float | None = None) -> np.ndarray:
    """pic（RGB、0〜255）から、ぶれだけを戻した絵（float32。大きさは同じ）。分けて解いて、重なりでなめらかにつなぐ。small：写真を、何分の 1 にして解くか（省くと自分で決める）"""
    f = np.float32(pic[..., :3])
    h, w = f.shape[:2]
    noise, flat = max(float(noise or noise_of(f)), CAMERA if shake.light else QUIET) * shake.smooth, flat or FLATS[shake.light]
    shake = replace(shake, smooth=1.)
    k = small or shrunk(shake, h, w)
    if shake.light and k > 1:                                                      # 写真：読んだ大きさで戻し、それより細かい所（手ぶれで消えているか、雑音）は、元の写真のまま足す
        less = _small(f, k)
        return np.clip(f + cv2.resize(steady(less, replace(shake.scaled(1 / k), shape=less.shape[:2]), noise, flat, 1.) - less, (w, h), interpolation=cv2.INTER_CUBIC), 0, 255)
    cell = max(ceil(max(h, w) / 8), 128) if shake.move.shape[1] > 2 else CELL     # 場所で変わるぶれは、細かく分ける
    over = cell // 2 if shake.move.shape[1] > 2 else 0                             # となりと、なめらかに混ぜる幅
    cells = [(j, i) for j in range(-over // 2, h, cell) for i in range(-over // 2, w, cell)]
    paths = replace(shake, shape=(h, w)).at([(i + (cell + over) / 2, j + (cell + over) / 2) for j, i in cells])
    near = int(8 * np.abs(paths).max()) + 48 if not over else int(3 * np.abs(paths).max()) + 32                         # 解く時に、まわりまで見る幅（狭いと、継ぎ目が見える）

    def one(q):
        (j, i), path = q
        t, u, b, r = max(j, 0), max(i, 0), min(j + cell + over, h), min(i + cell + over, w)
        T, U = max(t - near, 0), max(u - near, 0)
        x = _steady(f[T:b + near, U:r + near], path, noise, flat, shake.light)[t - T:b - T, u - U:r - U]
        y, z = (np.clip(np.minimum(np.arange(a, c) - s + .5, s + cell + over - np.arange(a, c) - .5) / over, 1e-3, 1) if over else np.ones(c - a) for a, c, s in ((t, b, j), (u, r, i)))
        return t, b, u, r, x, np.float32(np.outer(y, z))[..., None]
    out, much = np.zeros_like(f), np.zeros((h, w, 1), np.float32)
    with ThreadPoolExecutor(min(cpu_count() or 1, 4)) as pool:
        for t, b, u, r, x, g in pool.map(one, zip(cells, paths)):
            out[t:b, u:r] += x * g
            much[t:b, u:r] += g
    return out / much


def _steady(f, path, noise, flat, light):
    h, w = f.shape[:2]
    p = int(np.abs(path).max()) + 12
    size = FT.next_fast_len(h + 2 * p, True), FT.next_fast_len(w + 2 * p, True)
    y = ycc(f)
    if light:                                                                      # 明暗の強い所ほど、さざ波が出やすいので、面を平らにする
        flat = flat * max(float((y[..., 0] - cv2.GaussianBlur(y[..., 0], (0, 0), 10)).std()) / PALE, 1) ** 2
    X = rgb(_solved(y, path, noise, flat, p, size))
    if light:                                                                      # 光の量で足し合わされた時の明るさとの差を、入力に足して、もう一度（何度もくり返すと、さざ波が増える）
        A = wave(path, TIP, *size)[..., None]

        def blur(x):
            x = cv2.copyMakeBorder(x, p, size[0] - h - p, p, size[1] - w - p, cv2.BORDER_REFLECT_101)
            return FT.irfft2(FT.rfft2(x, axes=(0, 1)) * A, s=size, axes=(0, 1))[p:p + h, p:p + w]
        x = np.clip(X, 0, 255) / 255
        X = rgb(_solved(ycc(f + 255 * (blur(x) - np.clip(blur(x ** TONE), 0, 1) ** (1 / TONE))), path, noise, flat, p, size))
    return np.clip(X, 0, 255)


def _solved(f, path, noise, flat, p, size):
    """明るさ（と色。h×w×層）の絵 f から、道のり path のぶれを戻す。flat：面を平らにする強さ。p：外側に見込む幅。size：そろえる大きさ"""
    h, w = f.shape[:2]
    a = X = cv2.copyMakeBorder(f, p, size[0] - h - p, p, size[1] - w - p, cv2.BORDER_REFLECT_101).reshape(*size, -1)
    A, D, own = wave(path, TIP, *size)[..., None], _steep(*size)[..., None], np.s_[p:p + h, p:p + w]
    noise = noise * np.float32([1, COLOR, COLOR])[:f.shape[2] if f.ndim > 2 else 1]                                     # 色は、しまが目立つので控えめに戻す
    AA, B = np.abs(A) ** 2 / noise ** 2, np.conj(A) / noise ** 2
    for be in (.0005, *STEPS):
        den = 1 / (AA + be * D + 1e-6)
        for _ in range(3):
            x, y = gaps(X)
            t = np.maximum(1 - flat / be * _size(x, y) ** (SHARP - 2), 0)
            x, y = x * t, y * t
            F = (B * FT.rfft2(a, axes=(0, 1)) + be * FT.rfft2(np.roll(x, 1, 1) - x + np.roll(y, 1, 0) - y, axes=(0, 1))) * den
            X, a = (FT.irfft2(q, s=size, axes=(0, 1)) for q in (F, F * A))
            a[own] = f
    return X[own]


class HandError(ValueError):
    pass


def by_hand(text: str, shape: tuple) -> Shake:
    """「長さ,向き」から。後ろに、ざらつきの抑え方（数）と、「絵」を足せる"""
    try:
        q = [v.strip() for v in str(text).split(",")]
        drawn = len(q) > 2 and q[-1] == "絵"
        long, turn, *rest = map(float, q[:-1] if drawn else q)
        smooth, = rest or [SMOOTH]
        if not (1 <= long <= FARTHEST and np.isfinite(turn) and 1 <= smooth <= 8):
            raise ValueError
    except ValueError:
        raise HandError(f"--shake は「長さ,向き」です（長さは 1〜{FARTHEST} px、向きは度。例 5,30。3 つ目は、ざらつきの抑え方 1〜8。描いた絵は、終わりに ,絵）") from None
    a = np.radians(turn % 180)
    return Shake(np.linspace(-.5, .5, POINTS)[:, None] * long * np.float64([[np.cos(a), np.sin(a)]]), TIP, 0., not drawn, tuple(shape[:2]), hand=True, smooth=smooth)


def unshaken(rgba: np.ndarray, hard: bool = False, hand: str | None = None) -> tuple[np.ndarray, dict]:
    """(ぶれを戻した RGBA（ぶれていなければ、渡された絵そのもの）, {"shake": 読んだぶれ。無ければ None})。hard：色数の決まった絵
    色数の決まった絵と、透明な所のある絵は、写した物ではないので、見ない。hand：人が決めた長さと向き（読まずに、その通りに戻す）"""
    clear = rgba.shape[2] == 4 and rgba[..., 3].min() < 255
    if hand:
        got = None if clear else by_hand(hand, rgba.shape)
    else:
        got = None if hard or clear else read(rgba)
    if got is None:
        return rgba, {"shake": None}
    out = steady(rgba, got)
    out = np.uint8(np.rint(out)) if rgba.dtype == np.uint8 else out.astype(rgba.dtype)
    return np.dstack([out, rgba[..., 3:]]), {"shake": got.dict()}


def told(shake: dict | None, maps: bool = False, hand: bool = False) -> str:
    """人への言葉。maps：由来の地図を頼まれている。hand：人が決めた長さと向きで戻すように頼まれている"""
    if not shake and hand:
        return "透明な所のある絵の手ぶれは、戻せません"
    if not shake:
        return "手ぶれは見つかりませんでした"
    wide = f"（場所により {shake['least']}〜{shake['most']}）" if "least" in shake else ""
    return f"手ぶれを{'、決めた通りに' if shake.get('hand') else ''}戻した：長さ {shake['length']} px{wide}・向き {shake['angle']}°" + ("。ぶれたままの元の絵とは比べられないので、由来の地図は作りません" if maps else "")
