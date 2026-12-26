"""消えた細部を、自分のはっきりした絵から借りる。

ぼけて消えた細部（まつ毛・瞳の光・布の柄）は、その絵だけからは戻せない。同じ物を描いた、はっきりした絵（カットのほかのコマ・縮める前の絵・清書した 1 枚）が
あれば、そこから借りられる。借りるのは、使う人が渡した絵からだけ。
  1. 重ねる    はっきりした絵を、ぼけた絵の場所へ重ねる（measure.align：ずれ・回り・大きさ）。残ったずれは、場所ごとに細かく寄せる。
               背景と人物のように別々に動く物は、重ならなかった所だけを見て、もう一度重ねる
  2. そろえる  はっきりした絵を、どれだけぼかすと、ぼけた絵になるかを測る。明るさと色は、場所ごとに、ぼけた絵の方に合わせる（夕方の光・影）
  3. 確かめる  ぼかしてそろえた物が、ぼけた絵と同じに見える所だけを信じる。閉じた目・動いた口・隠れていた所のような、変わった所は借りない
  4. 貼る      信じた所へ、はっきりした絵を、頼まれた大きさで貼る。ほかの所は、自分で直した絵（kirei など）のまま
同じ絵と確かめられない時は、何も借りない。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .clear import LUMA, Dirt, read, soft
from .measure import align as AL

SIGHT = 900              # px：ぜんたいを重ねる時に見る、長い辺
ALIKE = .5               # 重ねた後、形のある所のこの割合より多くが同じ形なら、同じ物を描いた絵
TURNS = 4                # 寄せて、測って、確かめるのを、くり返す回数
LOOSE, TIGHT = (12., .06), (4., .02)             # 場所ごとに寄せる量の上限（px と、絵の長い辺に対する割合の、大きい方）：はじめの重ね方・別に動く物
FAR, NEAR = 12., 5.      # px：明るさ・色を合わせる時に、ならす広さ（強さの比と、足す分）
FEW = .05                # 信じられる画素の割合が、これより少ない所では、もっと広い所の明るさ・色を使う
FLOOR, SLOPE = 2., .2    # 0〜255：許す差の下限。縁の所で許す差（傾きの何割か：わずかなずれの分）
CLOSE, CAP = 1.6, 3.     # px：差をならす広さ（この 3 倍の広さでも見る）。許す差のこの倍より大きな差は、同じに扱う（大きく違う所のまわりを、広く疑いすぎない）
SURE = 1.4, 1.9          # 差が、許す差のこの倍までなら信じ、この倍から先は信じない（答えの分かる絵 13 組で、2 倍を境に、借りた方が答えから遠くなった）
ODD = 1.3, 1.9           # ここまで差のある所が、ここから先の所とつながっていれば、その形ごと、変わった所と見る
APART, WIDER = 1.5, 12.  # px：ずれ方がこれより違う所は、別々に動く物と見る。それぞれのずれ方を、まわりへ広げて試す幅
BETTER = 1.3, .3         # 別の重ね方の差が、この倍（と、雑音の強さのこの割合）だけ小さい所は、そちらを使う
AROUND, STEADY = 14., (1.03, .01)                # px：同じ物の、もっと細かな寄せ方は、この広さで見て、続けて差が小さい所でも使う（1 画素ずつのでたらめな差には引かれない）
SLIDE, REACH = (128, 512), (.03, .35)            # px：別に動く物を探す時に見る、長い辺（広く、細かく）。探すずれの大きさ（絵の長い辺に対する割合）。もっと小さなずれは、細かく寄せれば合う
SHIFTS = 3               # px：別々に動く物の境目を、内と外へ、ここまでずらしてみる
PIECES, LEAST = 3, .02   # 別々に動く物を、いくつまで重ねるか。絵のこの割合より少なければ、もう重ねない
LEFT = 2., .03           # 差（許す差で割って二乗した物）がこれより大きい所を、まだ重なっていない所と見る。その間の、絵の長い辺のこの割合までの隙間は、ひと続きの物と見る
FINE = 4                 # 縮める時の、1 px の中を見る細かさの上限
BAND = 128               # 行：いちどに作る帯
TILE, TILES = 96, 8      # ぼけを測る升の大きさと数
ENLARGED = .8            # はっきりした絵の画素が、できあがりの画素より、この割合をこえて粗ければ、先に大きくしておく
TRIED = 6                # 1 枚の絵に試す、はっきりした絵の数。もっとあれば、色の似ている物から
SAME, KNOWN = .2, .3     # 重なった範囲の縁のうち、同じと確かめられた割合：SAME に届かなければ、別の絵と見て何も借りない（同じ絵では .67〜1、別の絵では 0〜.19 だった。ひどくぼけた絵どうしの、形の同じ別の顔だけは .42）。KNOWN をこえれば、比べて測ったぼけを、残りの所の直しにも使う
HALF = .7                # 測ったぼけが、読んだぼけのこの割合より小さければ、渡された絵もぼけているので、使わない


@dataclass(eq=False)
class Own:
    """はっきりした絵 1 枚"""
    rgb: np.ndarray                              # 色（uint8。透明な所の色は、近くの色で埋めてある）
    a: np.ndarray | None = None                  # 透明さ（uint8。None：どこも不透明）
    name: str = ""
    made: dict = field(default_factory=dict)     # 作った物の控え（ならした絵・大きくした絵）
    lock: object = field(default_factory=Lock, repr=False)

    def calmed(self, step: float) -> np.ndarray:
        """step px おきに拾っても、飛ばす画素の無い絵"""
        if step <= 1.05:
            return self.rgb
        s = round(.5 * float(np.sqrt(step ** 2 - 1)), 1)
        got = self.made.get(s)
        if got is None:
            got = cv2.GaussianBlur(self.rgb, (0, 0), max(s, .1))
            self.made = {n: v for n, v in self.made.items() if not isinstance(n, float)} | {s: got}
        return got

    def tints(self) -> np.ndarray:
        """色の分かれ方（6×6×6 段）"""
        if "tints" not in self.made:
            self.made["tints"] = _tints(self.rgb, self.a)
        return self.made["tints"]


def _tints(rgb: np.ndarray, a: np.ndarray | None) -> np.ndarray:
    small = cv2.resize(np.uint8(rgb), (96, 96), interpolation=cv2.INTER_AREA)
    on = None if a is None else np.uint8(cv2.resize(np.uint8(a), (96, 96), interpolation=cv2.INTER_AREA) > 127)
    q = cv2.calcHist([small], [0, 1, 2], on, [6] * 3, [0, 256] * 3)
    return q / max(float(q.sum()), 1.)


def own_of(rgba: np.ndarray, name: str = "") -> Own:
    """はっきりした絵（RGB か RGBA、uint8）"""
    from .kirei import _fill
    rgb = np.ascontiguousarray(rgba[..., :3])
    if rgba.shape[2] == 3 or (rgba[..., 3] == 255).all():
        return Own(rgb, None, name)
    return Own(np.ascontiguousarray(_fill(rgb, rgba[..., 3])), np.ascontiguousarray(rgba[..., 3]), name)


@lru_cache(maxsize=16)
def _opened(path: str, stamp: tuple) -> Own:
    from .draw import picfile
    return own_of(picfile.read(path)[0], Path(path).name)


def owns(clear: Iterable) -> list[Own]:
    """はっきりした絵の並び：ファイルの名前か、絵（RGB か RGBA）か、Own。ファイルは、一度だけ読む"""
    out = []
    for q in clear:
        if isinstance(q, (str, Path)):
            seen = Path(q).stat()
            q = _opened(str(q), (seen.st_mtime_ns, seen.st_size))
        out.append(q if isinstance(q, Own) else own_of(np.asarray(q)))
    return out


@dataclass
class Sheet:
    """重ねた 1 枚ぶん。地図はどれも、ぼけた絵の全体にわたる（細かさはそれぞれ）"""
    own: Own
    M: np.ndarray                                # ぼけた絵の画素 → はっきりした絵の画素（3×3）
    off: np.ndarray                              # 場所ごとに、さらに寄せる分（ぼけた絵の px。粗い地図でよい）
    gain: np.ndarray                             # 明るさ・色：はっきりした絵 × gain + lift
    lift: np.ndarray
    sure: np.ndarray                             # 借りる割合（0〜1、ぼけた絵の大きさ）


@dataclass
class Found:
    """ぼけた絵 1 枚に、重なった物"""
    size: tuple[int, int]                        # ぼけた絵の (幅, 高さ)
    sheets: list[Sheet]
    blur: float | None = None                    # 測ったぼけ（σ px）
    match: float = 0.                            # 重なった範囲の縁のうち、同じと確かめられた割合
    box: tuple[int, int, int, int] | None = None                 # 絵の一部（左, 上, 右, 下）だけに使う時の、その場所

    @property
    def share(self) -> float:
        """借りる割合"""
        x0, y0, x1, y1 = self.box or (0, 0, *self.size)
        return float(sum(s.sure[y0:y1, x0:x1].mean() for s in self.sheets))

    def within(self, box: tuple[int, int, int, int]) -> "Found":
        x, y = self.box[:2] if self.box else (0, 0)
        return replace(self, box=(box[0] + x, box[1] + y, box[2] + x, box[3] + y))


def _spread(a: np.ndarray, x: np.ndarray, y: np.ndarray, size: tuple[int, int], how=cv2.INTER_LINEAR) -> np.ndarray:
    """粗い地図 a（絵の全体、幅・高さ size にわたる）の、場所 x・y（絵の px）での値"""
    kx, ky = a.shape[1] / size[0], a.shape[0] / size[1]
    return cv2.remap(a, np.float32((x + .5) * kx - .5), np.float32((y + .5) * ky - .5), how, borderMode=cv2.BORDER_REPLICATE)


def _at(M: np.ndarray, x: np.ndarray, y: np.ndarray, off: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """ぼけた絵の場所 → はっきりした絵の場所"""
    if off is not None:
        x, y = x + off[..., 0], y + off[..., 1]
    z = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    return np.float32((M[0, 0] * x + M[0, 1] * y + M[0, 2]) / z), np.float32((M[1, 0] * x + M[1, 1] * y + M[1, 2]) / z)


def _inside(u, v, own: Own) -> np.ndarray:
    """はっきりした絵の中にある所（0〜1）"""
    h, w = own.rgb.shape[:2]
    return np.float32((u > -.5) & (v > -.5) & (u < w - .5) & (v < h - .5))


def _step(M: np.ndarray) -> float:
    """ぼけた絵の 1 px が、はっきりした絵の何 px か"""
    return float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))


def _seen(own: Own, M: np.ndarray, off: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """ぼけた絵と同じ大きさ・同じ場所に縮めた、はっきりした絵：(色, 絵の中の所 0・1, 透明さ 0〜1)"""
    w, h = size
    s = _step(M)
    n = int(np.clip(np.ceil(s / 1.2), 1, FINE))
    pic, how = own.calmed(s / n), cv2.INTER_CUBIC if s / n > .6 else cv2.INTER_LANCZOS4
    out, ok, a = np.empty((h, w, 3), np.float32), np.empty((h, w), np.float32), None if own.a is None else np.empty((h, w), np.float32)
    x = np.float32((np.arange(w * n) + .5) / n - .5)
    for t in range(0, h, BAND):
        b = min(t + BAND, h)
        X, Y = np.meshgrid(x, np.float32((np.arange(t * n, b * n) + .5) / n - .5))
        u, v = _at(M, X, Y, _spread(off, X, Y, size))

        def less(q):
            return q if n == 1 else cv2.resize(q, (w, b - t), interpolation=cv2.INTER_AREA)
        out[t:b] = less(np.float32(cv2.remap(pic, u, v, how, borderMode=cv2.BORDER_REPLICATE)))
        ok[t:b] = less(_inside(u, v, own)) > .99
        if a is not None:
            a[t:b] = less(np.float32(cv2.remap(own.a, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))) / 255
    return out, ok, a


def _light(P: np.ndarray, Q: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P ≈ gain·Q + lift になる、場所ごとにゆるやかに変わる明るさ・色（粗い地図）。w：信じる重さ。信じられる所が近くに無ければ、絵ぜんたいの変わり方を使う
    （合わない物の色を、無理に合わせない）"""
    h, wide = w.shape
    n = int(np.clip(min(h, wide) // 60, 1, 4))
    size = (max(1, round(wide / n)), max(1, round(h / n)))

    def less(a):
        return cv2.resize(a * (w if a.ndim == 2 else w[..., None]), size, interpolation=cv2.INTER_AREA)
    many, p, q, qq, pq = less(np.ones_like(w)), less(P), less(Q), less(Q * Q), less(P * Q)
    some = max(float(many.sum()), 1e-3)
    pa, qa = p.sum((0, 1)) / some, q.sum((0, 1)) / some                          # 絵ぜんたいの変わり方：P ≈ all_·Q + 足す分
    all_ = np.clip((pq.sum((0, 1)) / some - pa * qa + 30) / (qq.sum((0, 1)) / some - qa * qa + 30), .4, 2.)
    one = soft(many, FAR / n)[..., None]
    pm, qm = soft(p, FAR / n) / (one + 1e-6), soft(q, FAR / n) / (one + 1e-6)
    var, both = soft(qq, FAR / n) / (one + 1e-6) - qm * qm, soft(pq, FAR / n) / (one + 1e-6) - pm * qm
    gain = soft(all_ + (np.clip((both + 60 * all_) / (var + 60), .4, 2.) - all_) * one / (one + FEW), FAR / 2 / n)
    miss = p - gain * q
    far = (soft(miss, FAR / n) + FEW * (pa - all_ * qa)) / (one + FEW)
    return np.float32(gain), np.float32((soft(miss, NEAR / n) + FEW * far) / (soft(many, NEAR / n)[..., None] + FEW))


def _lit(Q: np.ndarray, gain: np.ndarray, lift: np.ndarray) -> np.ndarray:
    size = Q.shape[1::-1]
    return np.clip(Q * cv2.resize(gain, size, interpolation=cv2.INTER_LINEAR) + cv2.resize(lift, size, interpolation=cv2.INTER_LINEAR), 0, 255)


def _steep(q: np.ndarray) -> np.ndarray:
    return np.maximum(np.abs(cv2.Sobel(q, cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(q, cv2.CV_32F, 0, 1))) / 4


def _mean(a: np.ndarray) -> np.ndarray:
    """3 色の平均"""
    return cv2.transform(a, np.full((1, 3), 1 / 3, np.float32))


def _miss(P: np.ndarray, Q: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """(差の二乗, 許す差の二乗)。Q：ぼかして、明るさをそろえた、はっきりした絵"""
    let = noise ** 2 + FLOOR ** 2 + _mean((SLOPE * _steep(Q)) ** 2)
    return np.minimum(_mean((P - Q) ** 2), CAP ** 2 * let), let


def _trust(d: np.ndarray, let: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """場所ごとに、同じ絵と言えるか（0〜1）"""
    r = np.sqrt(np.maximum(soft(d, CLOSE) / soft(let, CLOSE), 1.3 * soft(d, 3 * CLOSE) / soft(let, 3 * CLOSE)))
    t = np.clip((SURE[1] - r) / (SURE[1] - SURE[0]), 0, 1) * ok
    n, form = cv2.connectedComponents(np.uint8((r > ODD[0]) & (ok > 0)), connectivity=8)
    if n > 1:
        most = np.zeros(n, np.float32)
        np.maximum.at(most, form.ravel(), r.ravel())
        most[0] = 0
        t = np.where(most[form] > ODD[1], 0, t)
    return soft(cv2.erode(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), 1.)


def _nearer(P: np.ndarray, Q: np.ndarray, ok: np.ndarray, most: float) -> np.ndarray:
    """場所ごとに、もっと寄せる分（P の画素 → Q のどこか、px）。most px より大きく動かそうとする所は、別の物に引かれているので、使わない"""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(0)
    grey = Q @ LUMA
    d = flow.calc(np.uint8(np.clip(P @ LUMA, 0, 255)), np.uint8(np.clip(grey, 0, 255)), None)
    g = cv2.Sobel(grey, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(grey, cv2.CV_32F, 0, 1) ** 2
    e = g / (g + 400) * ok * (np.hypot(d[..., 0], d[..., 1]) < most)                                                  # 形のある所の動きを、まわりへ広げる。手がかりの無い所は、動かさない
    return soft(d * e[..., None], 4.) / (soft(e, 4.) + .02)[..., None]


def _dull(P: np.ndarray, q: np.ndarray, w: np.ndarray, first: float, wide: bool = True) -> float:
    """はっきりした絵 q（ぼけた絵の大きさに縮めた物）を、どれだけぼかすと P になるか（σ px）。信じられて、縁の多い升だけで測る。first：見当。wide：広く探す"""
    h, w_ = w.shape
    a, b = min(TILE, h), min(TILE, w_)
    many = cv2.integral(np.minimum(_steep(q).max(2), 40) * w)
    at = [(j, i) for j in range(0, h - a + 1, max(a // 2, 1)) for i in range(0, w_ - b + 1, max(b // 2, 1))]
    at = sorted(at, key=lambda t: many[t[0] + a, t[1] + b] - many[t[0], t[1] + b] - many[t[0] + a, t[1]] + many[t[0], t[1]], reverse=True)[:TILES]
    cut = [(P[j:j + a, i:i + b], q[j:j + a, i:i + b], w[j:j + a, i:i + b, None]) for j, i in at]
    some = [float(e.sum()) + 1e-6 for *_, e in cut]

    def cost(s):
        miss = 0.
        for (p, r, e), n in zip(cut, some):
            r = soft(r, s)
            pm, rm = (p * e).sum((0, 1)) / n, (r * e).sum((0, 1)) / n            # 升の中では、明るさ・色の違いは、まっすぐな式で足りる
            x, y = p - pm, r - rm
            gain = np.clip(((x * y * e).sum((0, 1)) / n + 30) / ((y * y * e).sum((0, 1)) / n + 30), .4, 2.)
            miss += float((np.minimum((x - y * gain) ** 2, 900) * e).sum())
        return miss / sum(some)
    seen = {s: cost(s) for s in (first * v for v in ((.6, .8, 1, 1.25, 1.55) if wide else (.85, 1, 1.18)))}
    for _ in range(4 if wide else 2):
        s = sorted(seen)
        i = int(np.argmin([seen[v] for v in s]))
        for new in (np.sqrt(s[i] * (s[i - 1] if i else s[0] * .5)), np.sqrt(s[i] * (s[i + 1] if i + 1 < len(s) else s[-1] * 1.5))):
            seen[float(new)] = cost(new)
    return min(seen, key=seen.get)


def _left(d: np.ndarray, let: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(食い違う画素, まだ重なっていない所：それと、それに囲まれた中)（0・1）"""
    odd = cv2.morphologyEx(np.uint8((soft(d / let, 1.) > LEFT[0]) & (ok > .5)), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    off, (h, w) = np.where(ok > .5, odd, np.uint8(1)), odd.shape
    r = max(2, round(LEFT[1] * max(h, w)))
    n = max(1, r // 6)                                                           # 囲みを見るのは、縮めた絵で足りる
    small = np.uint8(cv2.resize(np.float32(off), (-(-w // n), -(-h // n)), interpolation=cv2.INTER_AREA) > .5 / n)
    r = max(2, round(r / n))
    small = cv2.copyMakeBorder(small, r, r, r, r, cv2.BORDER_REPLICATE)
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))[r:-r, r:-r]
    return odd, np.maximum(cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST), off)


def _place(own: Own, grey: np.ndarray, miss: np.ndarray, blur: float) -> tuple[np.ndarray | None, float]:
    """(ぜんたいの重ね方：ぼけた絵の画素 → はっきりした絵の画素（3×3）, 同じ形の割合)。同じ物を描いた絵と言えなければ None。miss：見ない所。blur：ぼけた絵のぼけ。
    はっきりした絵も、同じくらいぼかしてから比べる（そのままでは、ぼけて消えた細部の分だけ、違う絵に見える）"""
    def less(a, n):
        return a if n <= 1 else cv2.resize(a, (round(a.shape[1] / n), round(a.shape[0] / n)), interpolation=cv2.INTER_AREA)

    def back(small, a):
        """縮めた絵の画素 → 元の絵の画素"""
        x, y = a.shape[1] / small.shape[1], a.shape[0] / small.shape[0]
        return np.float64([[x, 0, x / 2 - .5], [0, y, y / 2 - .5], [0, 0, 1]])
    whole = np.float32(own.rgb) @ LUMA
    hole = np.zeros(whole.shape, np.float32) if own.a is None else np.float32(own.a < 128)
    n = max(grey.shape) / SIGHT
    b, b_miss, blur = less(grey, n), less(np.float32(miss), n) > .5, blur / max(n, 1)
    best, seen = 0., set()
    for top in (max(b.shape), SIGHT, 2 * max(b.shape)):                          # 写っている範囲が違って、同じ大きさでは重ならない時は、別の大きさでもう一度
        a = less(whole, max(whole.shape) / top)
        if a.shape in seen:
            continue
        seen.add(a.shape)
        a_miss, step = less(hole, max(whole.shape) / top) > .5, max(a.shape) / max(b.shape)
        for _ in range(2):
            c = soft(a, max(blur * step, .3))
            got = AL.align(c, b, a_miss, b_miss, True)
            if got.how == "確かめられない":
                break
            M = got.M if got.M.shape == (3, 3) else np.vstack([got.M, (0, 0, 1)])
            was, step = step, _step(M)
            if max(step / was, was / step) < 1.25:                               # 大きさの見当が違っていれば、ぼかし方を直して、もう一度
                same = AL.fits(c, b, a_miss, b_miss, got) or 0.
                if same >= ALIKE:
                    return back(a, whole) @ M @ np.linalg.inv(back(b, grey)), same
                best = max(best, same)
                break
    return None, best


@dataclass
class _Try:
    """重ねてみた、ひと通り"""
    sheet: Sheet
    q: np.ndarray                                # ぼけた絵の大きさ・場所・明るさにそろえた物（はっきりしたまま、uint8）
    Q: np.ndarray                                # それを、ぼけた絵と同じだけぼかした物（uint8）
    ok: np.ndarray                               # 比べられる所（0・1、uint8）
    odd: np.ndarray                              # 食い違う画素（0・1、uint8）
    left: np.ndarray                             # まだ重なっていない所（0・1、uint8）：食い違う画素と、それに囲まれた中
    blur: float
    piece: int = 0                               # 何番目の、別に動く物か


def _lay(P: np.ndarray, own: Own, M: np.ndarray, solid: np.ndarray, noise: float, blur: float, free: np.ndarray, off: np.ndarray | None = None, light: tuple | None = None,
         told: bool = False) -> _Try:
    """重ねた 1 枚を、細かく寄せて、そろえて、確かめる。free：まだ、どれとも重なっていない所。off：場所ごとの寄せ方が、もう決まっている時。
    light：はじめに使う明るさ（別に動く物。背景の分から始める）。told：ぼけ blur は、もう分かっている"""
    limit = LOOSE if light is None else TIGHT
    size, most = P.shape[1::-1], max(limit[0], limit[1] * max(P.shape[:2]))
    turns, t = TURNS if off is None else 1, None
    off = np.zeros((*P.shape[:2], 2), np.float32) if off is None else off
    for i in range(turns):
        q, ok, a = _seen(own, M, off, size)
        ok = ok * solid if a is None else ok * solid * np.float32(a > .99)
        w = ok * np.maximum(free if t is None else t, 1e-3)
        if i and not told:
            blur = _dull(P, q, w, max(blur, .15), i == 1)
        Q = soft(q, blur)
        gain, lift = light if light and not i else _light(P, Q, w)
        Q = _lit(Q, gain, lift)
        d, let = _miss(P, Q, noise)
        t = _trust(d, let, ok)
        if i < turns - 1:
            off = np.clip(off + _nearer(P, Q, ok if light is None else ok * free, most), -most, most)
    whole = lambda a: np.uint8(np.rint(a))       # noqa: E731
    return _Try(Sheet(own, M, off, gain, lift, t), whole(_lit(q, gain, lift)), whole(Q), whole(ok), *_left(d, let, ok), blur)


def _slide(P: np.ndarray, one: _Try, odd: np.ndarray, noise: float) -> np.ndarray | None:
    """いまの重ね方 one では食い違う画素 odd だけを見て、はっきりした絵を、どれだけずらすと合うか（(右へ, 下へ) px）。背景の上で別に動く人物は、これで見つかる。
    食い違った画素だけを、外れの大きさに上限を付けて比べるので、無地どうしの重なりには引かれない"""
    h, w = odd.shape
    q, ok, _ = _seen(one.sheet.own, one.sheet.M, np.zeros((2, 2, 2), np.float32), (w, h))
    q, best, was, most = _lit(q, one.sheet.gain, one.sheet.lift), None, 0., 6 * LEFT[0] * (noise ** 2 + FLOOR ** 2)
    odd = np.minimum(odd, _left(*_miss(P, soft(q, one.blur), noise), ok)[0])                     # 細かく寄せたせいで合わなくなった画素は、数えない
    for side in SLIDE:                                                           # 小さくして、広く探してから、細かく
        n = max(1., max(h, w) / side)
        size = (max(1, round(w / n)), max(1, round(h / n)))
        kx, ky = w / size[0], h / size[1]

        def less(a):
            return cv2.resize(np.float32(a), size, interpolation=cv2.INTER_AREA)
        a, b, m = less(soft(P, .4 * n)), less(soft(q, float(np.hypot(one.blur, .4 * n)))), less(odd)
        at = np.argwhere(m > .3)
        if len(at) < 30:
            return None
        at = at[np.random.default_rng(0).permutation(len(at))[:1500]]
        r = int(np.ceil(REACH[1] * max(size))) if best is None else int(np.ceil(2 * was / n)) + 1
        mid = (0, 0) if best is None else (round(best[1] / ky), round(best[0] / kx))
        b = np.where(less(ok)[..., None] > .5, b, 1e4)
        e = r + max(abs(v) for v in mid)
        b = cv2.copyMakeBorder(b, e, e, e, e, cv2.BORDER_CONSTANT, value=(1e4,) * 3)
        see, xs = a[at[:, 0], at[:, 1]][:, None], at[:, 1:] + e + mid[1] + np.arange(-r, r + 1)
        cost = np.stack([np.minimum(((b[(at[:, 0] + e + mid[0] + dy)[:, None], xs] - see) ** 2).sum(2), most).mean(0) for dy in range(-r, r + 1)])
        if best is None:
            y, x = np.mgrid[-r:r + 1, -r:r + 1]
            cost = np.where(np.hypot(y, x) < REACH[0] * max(size), np.inf, cost)
        y, x = np.unravel_index(np.argmin(cost), cost.shape)
        best, was = ((x - r + mid[1]) * kx, (y - r + mid[0]) * ky), n
    return np.float64(best)


def _even(off: np.ndarray, w: np.ndarray) -> np.ndarray:
    """寄せ方 off に、いちばん合う、ずれ・回り・大きさ・かたむき（まっすぐな式）。w：信じる重さ。外れた画素には引かれない"""
    h, wide = w.shape
    y, x = np.mgrid[:h, :wide].astype(np.float32)
    n = max(1, round((h * wide / 60000) ** .5))
    j, i = np.nonzero(w[::n, ::n] > .05)
    v, e = off[::n, ::n][j, i].astype(np.float64), w[::n, ::n][j, i].astype(np.float64)
    s = max(h, wide) / 2
    A = np.stack([np.ones(len(j)), (i * n - wide / 2) / s, (j * n - h / 2) / s], 1)
    k = np.zeros((3, 2))
    for turn in range(12):
        far = np.hypot(*(v - A @ k).T)
        g = e / (1 + (far / max(.2, 2 * .5 ** turn)) ** 2)
        k = np.linalg.solve((A * g[:, None]).T @ A + 1e-6 * e.sum() * np.eye(3), (A * g[:, None]).T @ v)
    return np.float32(k[0] + ((x - wide / 2) / s)[..., None] * k[1] + ((y - h / 2) / s)[..., None] * k[2])


def _plain(one: _Try) -> list[np.ndarray]:
    """細かく寄せた重ね方 one より単純な寄せ方を、単純な順に：ぜんたいで一つの、ずれ・回り・大きさ。なだらかに寄せる。同じくらい合うなら、単純な方が正確で、
    連番でも震えない。背景と人物のように、別々に動く物が見つかれば、それぞれの動きで作って、まわりへ広げる（細かく寄せた物は、となりとつなげてあるので、
    動きの違う物の境目では、どちらにも合わない。広げておけば、境目まで、どちらかがぴったり合う）"""
    off, t = one.sheet.off, one.sheet.sure
    w = t * np.minimum(_steep(np.float32(one.Q)).max(2) / 10, 1)
    go = w > .3
    if go.sum() < 200:
        return []
    v = off[go][::max(1, int(go.sum()) // 20000)]
    lean = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][0]
    at = np.float32([v[np.argsort(v @ lean)[int(q * (len(v) - 1))]] for q in (.02, .98)])
    for _ in range(10):
        near = ((v[:, None] - at) ** 2).sum(2).argmin(1)
        at = np.float32([v[near == i].mean(0) if (near == i).any() else at[i] for i in (0, 1)])
    if np.hypot(*(at[1] - at[0])) < APART or min((near == 0).mean(), (near == 1).mean()) < LEAST:
        at = v.mean(0)[None]
    part = ((off[..., None, :] - at) ** 2).sum(3).argmin(2)
    each = [w * (part == i) for i in range(len(at))]
    even = [_even(off, e) for e in each]
    return even + [np.float32(f + soft((off - f) * e[..., None], WIDER) / (soft(e, WIDER)[..., None] + 1e-2)) for f, e in zip(even, each)]


def _composed(part: np.ndarray, tries: list[_Try]) -> tuple[np.ndarray, np.ndarray]:
    """part（どこに、どの重ね方を使うか）のとおりに重ねた (はっきりした絵, 比べられる所)"""
    q, ok = tries[0].q.copy(), tries[0].ok.copy()
    for i, one in enumerate(tries[1:], 1):
        on = part == i
        q[on], ok[on] = one.q[on], one.ok[on]
    return np.float32(q), np.float32(ok)


def _nearest(on: np.ndarray, part: np.ndarray) -> np.ndarray:
    """画素ごとに、on の中のいちばん近い所の part"""
    _, lab = cv2.distanceTransformWithLabels(np.uint8(~on), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    name = np.zeros(lab.max() + 1, part.dtype)
    name[lab[on]] = part[on]
    return name[lab]


def _border(P: np.ndarray, part: np.ndarray, tries: list[_Try], noise: float, blur: float) -> np.ndarray:
    """別々に動く物の境目を、少しずつ内と外へずらして、重ねてからぼかした物が、ぼけた絵にいちばん合う場所に決める"""
    def cost(at):
        q, ok = _composed(at, tries)
        d, let = _miss(P, soft(q, blur), noise)
        return soft(d / let + CAP ** 2 * (1 - ok), 2.)
    piece = np.uint8([q.piece for q in tries])
    for i in range(1, piece.max() + 1):
        on = piece[part] == i
        if not LEAST / 2 < on.mean() < 1:
            continue
        inner, outer = cv2.distanceTransform(np.uint8(on), cv2.DIST_L2, 5), cv2.distanceTransform(np.uint8(~on), cv2.DIST_L2, 5)
        mine, beside = _nearest(on, part), _nearest(~on, part)
        best, now = cost(part), part
        for s in [q for n in range(1, SHIFTS + 1) for q in (-n, n)]:
            at = np.where(inner > -s, part, beside) if s < 0 else np.where(outer <= s, mine, part)
            c = cost(at) + .02 * abs(s)
            now, best = np.where(c < best, at, now), np.minimum(best, c)
        part = now
    return part


def _join(P: np.ndarray, tries: list[_Try], noise: float, told: bool = False) -> Found:
    """場所ごとに、いちばん合う重ね方を選んで、全体でもう一度確かめる。told：ぼけは、もう分かっている"""
    best = part = wide = None
    for i, one in enumerate(tries):
        d, let = _miss(P, np.float32(one.Q), noise)
        d = (d + CAP ** 2 * let * (1 - np.float32(one.ok))) / noise ** 2
        near, far = soft(d, 2.), soft(d, AROUND)
        if best is None:
            best, wide, part = near, far, np.zeros(near.shape, np.uint8)
            continue
        to = near * BETTER[0] + BETTER[1] < best
        if one.piece == tries[i - 1].piece:
            to |= (far * STEADY[0] + STEADY[1] < wide) & (near < best + .5)
        best, wide, part = np.where(to, near, best), np.where(to, far, wide), np.where(to, np.uint8(i), part)
    part = np.uint8(np.stack([soft(np.float32(part == i), 1.5) for i in range(len(tries))]).argmax(0))                 # 小さな飛び地は、まわりに合わせる
    part = _border(P, part, tries, noise, tries[0].blur)
    q, ok = _composed(part, tries)
    blur = tries[0].blur
    t = _trust(*_miss(P, soft(q, blur), noise), ok)                              # 重ねてから、ぼかす（別々にぼかすと、境目で、となりの物の色が混ざらない）
    if not told:                                                                 # いちばん良く重なった所で、ぼけを測り直す（ずれが残っていると、その分、大きく読む）
        blur = _dull(P, q, np.maximum(t, 1e-3), blur)
        t = _trust(*_miss(P, soft(q, blur), noise), ok)
    edge = np.maximum(_steep(soft(P, 1.)).max(2) - 2, 0)                         # 平らな所は、別の絵でも合ってしまうので、縁のある所で見分ける
    match = float((t * edge).sum() / max(float((ok * edge).sum()), 1e-3))
    if match < SAME:
        return Found(P.shape[1::-1], [])
    out = [replace(one.sheet, sure=t * soft(np.float32(part == i), .6)) for i, one in enumerate(tries)]
    return Found(P.shape[1::-1], [s for s in out if s.sure.max() > .05], blur, match)


def _tidy(one: _Try, piece: int, n: int) -> _Try:
    """しまっておく形：寄せる分の地図を、1/n に縮める（なだらかなので、変わらない。大きな絵でも、メモリを食わない）"""
    h, w = one.sheet.off.shape[:2]
    off = cv2.resize(one.sheet.off, (max(1, w // n), max(1, h // n)), interpolation=cv2.INTER_AREA)
    return replace(one, sheet=replace(one.sheet, off=off), piece=piece)


def alike(pics: Iterable[np.ndarray], clear: list[Own], most: int = TRIED) -> list[Own]:
    """clear から、絵 pics と色の似ている物を、似ている順に most 枚まで"""
    if len(clear) < 2:
        return clear
    seen = [_tints(np.clip(p[..., :3], 0, 255), p[..., 3] if p.shape[2] == 4 else None) for p in pics]
    return sorted(clear, key=lambda q: -max(float(np.minimum(q.tints(), s).sum()) for s in seen))[:most]


def fitting(pics: list[np.ndarray], clear: list[Own], blur: float) -> list[Own]:
    """同じカットの何コマか pics（ぼけ blur）の、どれかと重なる物だけを、よく重なる順に。連番の、ほかのコマで、むだな絵を試さないように"""
    from collections import Counter
    many, looks = Counter(), [(np.float32(p[..., :3]) @ LUMA, np.zeros(p.shape[:2], bool) if p.shape[2] == 3 else p[..., 3] < 255) for p in pics]
    for i, own in enumerate(alike(pics, clear, 2 * TRIED)):
        for grey, miss in looks:
            many[i, own] += _place(own, grey, miss, blur)[0] is not None
    return [own for (i, own), n in sorted(many.items(), key=lambda q: (-q[1], q[0][0])) if n]


def find(rgba: np.ndarray, clear: Iterable, dirt: Dirt | None = None, box: tuple[int, int, int, int] | None = None, blur: float | None = None) -> Found:
    """ぼけた絵 rgba（RGB か RGBA）に重なる所を、はっきりした絵 clear（owns と同じ）から探す。dirt：ぼけた絵から読んだ傷み（clear.read。省くと、読む）。
    box（左, 上, 右, 下）：そこだけを調べる（ぜんたいの重ね方は、絵ぜんたいで決める）。返す物は、box の中だけの絵としての物。
    blur：ぼけが、もう測ってある時（連番の、2 枚目から）"""
    clear, grey = alike([rgba], owns(clear)), np.float32(rgba[..., :3]) @ LUMA
    solid = np.ones(grey.shape, np.float32) if rgba.shape[2] == 3 else np.float32(rgba[..., 3] == 255)
    x0, y0, x1, y1 = box or (0, 0, *grey.shape[::-1])
    P, see = np.float32(rgba[y0:y1, x0:x1, :3]), solid[y0:y1, x0:x1]
    dirt = dirt or read(P)
    noise, free, tries, pieces, told, blur = max(dirt.noise, 1.), see.copy(), [], 0, blur is not None, blur or max(dirt.blur, .3)
    for own in clear:
        if free.mean() < LEAST:
            break
        miss = solid < .5
        miss[y0:y1, x0:x1] |= free < .5
        M, _ = _place(own, grey, miss, blur)
        if M is None:
            continue
        M = at = M @ np.float64([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
        first = None
        for _ in range(PIECES):
            if first is None:
                one = first = _lay(P, own, at, see, noise, blur, free, told=told)
            else:
                one = _lay(P, own, at, see, noise, first.blur, free, None, (first.sheet.gain, first.sheet.lift), told)
            if (one.sheet.sure * free).mean() < LEAST:
                break
            new = [_tidy(_lay(P, own, at, see, noise, one.blur, free, off, (one.sheet.gain, one.sheet.lift)), pieces, 4) for off in _plain(one)]
            tries += [*new, _tidy(one, pieces, 2)]
            for q in tries[-len(new) - 1:]:
                free = np.minimum(free, q.left)
            pieces += 1
            to = _slide(P, first, np.minimum.reduce([q.odd for q in tries]), noise) if free.mean() > LEAST else None
            if to is None:
                break
            at = M @ np.float64([[1, 0, to[0]], [0, 1, to[1]], [0, 0, 1]])
    return _join(P, tries, noise, told) if tries else Found(P.shape[1::-1], [])


def surer(way, found: Found):
    """kirei・kukkiri の way（傷みの読み）の、ぼけを、はっきりした絵と比べて測った物に置きかえる。1 枚から読むより確かなので、借りられない所（閉じた目など）も、よく直る。
    動画から取った絵（paired）では、圧縮で細部がならされていて、測ったとおりに戻すと圧縮の跡まで目立つので、読んだ方を使う"""
    dirt = getattr(way, "dirt", None)
    if dirt is None or way.stretched != 1 or dirt.paired or not found.blur or found.match < KNOWN or found.blur < HALF * dirt.blur:
        return way
    return replace(way, dirt=replace(dirt, blur=found.blur))


def lend(big: np.ndarray, found: Found, bigger: Callable | None = None) -> np.ndarray:
    """自分で直した絵 big（RGBA、uint8。頼まれた大きさ）の、信じられる所へ、はっきりした絵を貼る。
    bigger(RGBA, 倍率)：はっきりした絵の画素が、できあがりより粗い時に、先に大きくする方法（無ければ、そのまま引き伸ばす）"""
    if not found.sheets:
        return big
    x0, y0, x1, y1 = found.box or (0, 0, *found.size)
    H, W = big.shape[:2]
    kx, ky = W / (x1 - x0), H / (y1 - y0)
    out, xs = big.copy(), np.float32((np.arange(W) + .5) / kx - .5 + x0)
    for s in found.sheets:
        step = _step(s.M) / np.sqrt(kx * ky)
        own, U = s.own, np.eye(3)
        if step < ENLARGED and bigger is not None:
            own, U = _grown(s, (x0, y0, x1, y1), found.size, step, bigger)
            step *= np.sqrt(np.linalg.det(U[:2, :2]))
        pic, how, M = own.calmed(step), cv2.INTER_CUBIC if step > .6 else cv2.INTER_LANCZOS4, U @ s.M
        for t in range(0, H, BAND):
            b = min(t + BAND, H)
            X, Y = np.meshgrid(xs, np.float32((np.arange(t, b) + .5) / ky - .5 + y0))
            sure = _spread(s.sure, X, Y, found.size)
            if not sure.any():
                continue
            u, v = _at(M, X, Y, _spread(s.off, X, Y, found.size))
            sure = sure * _inside(u, v, own)
            c = np.float32(cv2.remap(pic, u, v, how, borderMode=cv2.BORDER_REPLICATE)) * _spread(s.gain, X, Y, found.size) + _spread(s.lift, X, Y, found.size)
            old = np.float32(big[t:b, :, :3])
            new = np.float32(out[t:b, :, :3]) + (np.clip(c, 0, 255) - old) * sure[..., None]
            out[t:b, :, :3] = np.uint8(np.rint(np.clip(new, 0, 255)))
    return out


def _grown(s: Sheet, box, size, step: float, bigger: Callable) -> tuple[Own, np.ndarray]:
    """(できあがりと同じくらいの細かさまで大きくした、はっきりした絵, 元の画素 → 大きくした画素)。使う所が一部なら、そこだけを大きくする"""
    n = int(np.clip(np.ceil(ENLARGED / step), 2, 8))
    h, w = s.own.rgb.shape[:2]
    x, y = (np.float32(q) for q in np.meshgrid(np.linspace(box[0], box[2], 33), np.linspace(box[1], box[3], 33)))
    u, v = _at(s.M, x, y, _spread(s.off, x, y, size))
    l, t = (int(max(np.floor(q.min()) - 24, 0) // 32 * 32) for q in (u, v))
    r, b = (int(min(-(-(np.ceil(q.max()) + 24) // 32) * 32, m)) for q, m in ((u, w), (v, h)))
    if (r - l) * (b - t) > .5 * w * h:
        l, t, r, b = 0, 0, w, h
    with s.own.lock:                                                             # 同時に描いている、ほかのコマが作っていれば、それを使う
        have = next((q for q in s.own.made if isinstance(q, tuple) and q[0] == n and q[1] <= l and q[2] <= t and q[3] >= r and q[4] >= b), None)
        if have is None:
            have = (n, l, t, r, b)
            a = np.full((h, w), 255, np.uint8) if s.own.a is None else s.own.a
            pic = bigger(np.dstack([s.own.rgb, a])[t:b, l:r], n)
            s.own.made = s.own.made | {have: Own(np.ascontiguousarray(pic[..., :3]), None, s.own.name)}
    _, l, t, _, _ = have
    return s.own.made[have], np.float64([[n, 0, (n - 1) / 2 - l * n], [0, n, (n - 1) / 2 - t * n], [0, 0, 1]])
