"""見本で描く：形の見本を渡して、ぼけた・小さすぎる物を、その形で描き直す（字の letter の、物の版）。

    zrebytescale sample 写真.png -o 出力.png --with 見本.png --box 120,80,60,60 --scale 8          枠は、物がちょうど入るくらいに
    zrebytescale sample 写真.png -o 出力.png --with 見本A.png 見本B.png --box … --view 100,60,90,90 --width 2048
    見本が何枚かあれば、いちばん合う物を選ぶ。--view は、仕上がりに見せる所（省くと、絵の全体）

数画素しか無い物の形は、1 枚の絵からは決まらない。けれど、何が写っているかを人が知っていれば、残りは絵から決められる：
  1. 物差し      枠のまわりから、背景の色とざらつきの揺れ方を測り、「背景の揺れ何個ぶん」で食い違いを数えられるようにする
  2. 探す        見本を、向き・大きさ・場所を変えて置き、この絵と同じだけぼかして、いちばんよく説明できる所を探す。影も同時に
  3. 競わせる    ほかの見本、ほかの向き、「ただの楕円のかたまり」とも競わせる。差が小さければ、形までは決まらないので、そう知らせる
  4. 描く        絵から物と影の分を引いて地面だけに戻し、大きくした地面の上へ、見本をくっきり描く。色と影の濃さは、絵に合わせる
見本は、背景の透明な絵（PNG）。背景が一色の絵なら、その色を透明とみなす。形の変わる物（人の姿勢など）には使えない。
できた絵の細かい所は見本の物で、写っていた物ではない。証拠や計測には使えないので、絵のファイルの中（説明欄）にもそう書く。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from scipy import fft as FT
from scipy.optimize import minimize

from . import origin
from .clear import LUMA, Dirt, read, soft
from .retype import _under

METHODS = ("kirei", "auto", "そのまま")
ROUGH, FINE = 22, 56                 # 升目：物の長い辺を、これだけの升に分ける（あらく探す時・細かく詰める時）。入力の画素より細かくはしない
FILLS = (1.03, .92, .82, .73, .65, .58)                                        # 枠に対する、物の大きさの候補
SUNS = [(q, a) for q in (.08, .16, .3) for a in range(0, 360, 45)]              # 影の候補：（ずれ／物の長い辺, 向き）
BLOBS = ((1., 1.), (1., .6), (1., .35), (1., .18))                              # 「ただのかたまり」の候補（縦横の比）
KEEP = 10                            # 影も付けて見直す向きと大きさの数
LOOSE, SLACK = 1.12, .22             # 人の描く枠は、物より 1.12 倍ほど大きい。その揺れ（比の対数）
EXTRA = 4.                           # 影を足す分の割り引き（影はいつでも少しは当てはまるので）
SHARE = .002                         # 影を足すのは、この割合と、背景の揺れを超えて良くなる時だけ（大きく写った物では、わずかな形の違いが影に見える）
FIRM = 16.                           # 見本の色の模様は、見本と同じ強さのはず、という決めつけの強さ
OPPOSITE = 4.                        # 見本は地面より明るいのに、絵では暗い（またはその逆）時の割り引き
SURE = 6.                            # 2 番目の候補との差（確からしさの対数。見本と実物が食い違う分だけ割り引く）が、これより大きければ、決まったとみなす
OTHER = 2.                           # 見本で説明した残りが、背景の揺れのこの倍数を超えたら、「形の近い、別の物かもしれない」と知らせる（見本どおりの物なら 1〜1.4）
LENS = .45                           # px：ふつうの写真のぼけ
SHORT = 7.                           # 入力の px：物の長い辺がこれより短ければ、いつも「言い切れない」
SIDES = (32, 40, 48, 60, 64, 72, 80, 96, 108, 120, 128, 144, 160, 192, 216, 240, 256, 288, 320, 384, 432, 512)
LONGEST = 16384
NOTE = "見本で描いた絵です。細かい所は、渡された形の見本の物で、写真に写っていた物ではありません"


class SampleError(ValueError):
    pass


@dataclass
class Shape:
    """見本 1 枚：色（不透明度を掛けた物）と不透明度を、大きさを半分ずつにした並びで持つ"""
    name: str
    full: np.ndarray                 # RGBA（uint8）
    steps: list = field(default_factory=list)
    mean: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    plain: bool = True               # 色の模様が無い（一色のシルエット）
    wide: np.ndarray | None = None   # 向きごとの、幅と高さ

    @property
    def long(self) -> int:
        return max(self.full.shape[:2])

    def near(self, px: float):
        """長い辺が px くらいの大きさの物を描くのに、ちょうどよい段"""
        for a in self.steps[::-1]:
            if max(a.shape[:2]) >= 1.2 * px:
                return a
        return self.steps[0]


@dataclass
class Found:
    """見つけた置き方"""
    shape: int                       # 何番目の見本か（負：ただのかたまり）
    turn: float                      # 度（左回り）
    size: float                      # 入力の px：見本の長い辺
    x: float
    y: float                         # 入力の px：見本のまん中
    sun: tuple | None = None         # 影のずれ（px, 向きの度）
    good: float = 0.                 # 確からしさの対数（大きいほどよい。「何も無い」と比べた値）


# ---- 見本

def shape_of(rgba: np.ndarray, name: str = "") -> Shape:
    """RGBA（か RGB）→ 見本。背景が一色なら、ふちからつながった所を透明にする。余白は落とす"""
    a = np.uint8(rgba)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    if a.shape[2] == 3 or (a[..., 3] == 255).all():
        a = np.ascontiguousarray(a[..., :3])
        rim = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        back = np.median(rim, 0)
        if (np.abs(rim - back).max(1) > 24).mean() > .1:
            raise SampleError(f"見本「{name}」の背景が、透明でも一色でもありません。背景を透明にした PNG を渡してください")
        same = np.uint8(np.abs(np.float32(a) - back).max(2) < 24)
        _, lab = cv2.connectedComponents(np.pad(same, 1, constant_values=1), connectivity=4)
        a = np.dstack([a, np.uint8(np.where(lab[1:-1, 1:-1] == lab[0, 0], 0, 255))])
    ys, xs = np.nonzero(a[..., 3] > 16)
    if not len(ys) or min(np.ptp(ys), np.ptp(xs)) < 3:
        raise SampleError(f"見本「{name}」に、形がありません")
    a = np.ascontiguousarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    q = np.float32(a)
    q = np.dstack([q[..., :3] * q[..., 3:] / 255, q[..., 3] / 255])
    much = max(float(q[..., 3].sum()), 1e-3)
    mean = q[..., :3].sum((0, 1)) / much
    rough = float(np.sqrt(((q[..., :3] - mean * q[..., 3:]) ** 2).sum((0, 1)).max() / much))
    steps = [q]
    while max(q.shape[:2]) > 40:
        q = cv2.resize(q, (max(q.shape[1] // 2, 2), max(q.shape[0] // 2, 2)), interpolation=cv2.INTER_AREA)
        steps.append(q)
    return Shape(name, a, steps, np.float32(mean), rough < 6)


def _blob(ratio) -> Shape:
    a = np.zeros((int(96 * ratio[1]) + 2, 98, 4), np.uint8)
    cv2.ellipse(a, (49, a.shape[0] // 2), (48, a.shape[0] // 2 - 1), 0, 0, 360, (255, 255, 255, 255), -1, cv2.LINE_AA)
    return shape_of(a)


def _put(s: Shape, turn, size, x, y, n, sun=None, only=False):
    """(n, n) の絵に、見本を置く（x, y：まん中の画素、size：長い辺の画素）。(色×不透明度, 不透明度) の 4 面、only なら不透明度だけ。sun：影の分だけずらす"""
    q = s.near(size)
    h, w = q.shape[:2]
    f, t = size / max(h, w), np.deg2rad(turn)
    c, d = f * np.cos(t), f * np.sin(t)
    if sun is not None:
        x, y = x + sun[0] * np.cos(np.deg2rad(sun[1])), y - sun[0] * np.sin(np.deg2rad(sun[1]))
    M = np.float64([[c, d, x - c * (w - 1) / 2 - d * (h - 1) / 2], [-d, c, y + d * (w - 1) / 2 - c * (h - 1) / 2]])
    return cv2.warpAffine(np.ascontiguousarray(q[..., 3]) if only else q, M, (n, n) if np.isscalar(n) else n, flags=cv2.INTER_LINEAR)


def _reach(s: Shape, turn) -> tuple[float, float]:
    """長い辺を 1 とした時の、回した見本の（幅, 高さ）"""
    if s.wide is None:                                                               # 1 度ごとの表
        a = s.steps[-1]
        ys, xs = np.nonzero(a[..., 3] > .3)
        t = np.deg2rad(np.arange(360))[:, None]
        more = (np.abs(np.cos(t)) + np.abs(np.sin(t)))[:, 0] - .3
        s.wide = np.stack([np.ptp(np.cos(t) * xs + np.sin(t) * ys, 1) + more, np.ptp(np.cos(t) * ys - np.sin(t) * xs, 1) + more], 1) / max(a.shape[:2])
    a, b = s.wide[int(round(turn)) % 360]
    return float(a), float(b)


# ---- 物差し

class Ground:
    """枠のまわりを升目に直した絵と、背景の揺れ（色と、細かさごと）を 1 にそろえる物差し"""

    def __init__(s, pic: np.ndarray, box, dirt: Dirt, long: float, cells: int, least: float = 0.):
        x, y, w, h = box
        g = max(1., long / cells, dirt.blur / 1.5)                                   # 升目 1 つの px（ぼけた絵は、粗い升目で足りる）
        s.blur = float(np.hypot(dirt.blur, .29 if g > 1 else 0.)) / g                # 升目での、ぼけ
        s.more = float(np.sqrt(max(least ** 2 - s.blur ** 2, 0)))                    # あらく探す時に、絵と見本の両方へ足すぼけ
        n = next((q for q in SIDES if q >= (1.5 * long + .5 * max(w, h)) / g + 6 * max(s.blur, least)), SIDES[-1])
        R = max(n, int(max(w, h) / g) + 64)
        R += (R - n) % 2
        W = int(round(R * g))
        s.g, s.n, s.at = W / R, n, (R - n) // 2                                      # at：窓の左上
        s.x0, s.y0 = int(round(x + w / 2 - W / 2)), int(round(y + h / 2 - W / 2))
        f = np.float32(pic[..., :3])
        H_, W_ = f.shape[:2]
        p = max(0, -s.x0, -s.y0, s.x0 + W - W_, s.y0 + W - H_)
        m = np.zeros((H_, W_, 1), np.float32)                                        # 枠の中（物のある所）
        m[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = 1
        f = np.pad(np.dstack([f, m]), ((p, p), (p, p), (0, 0)), mode="symmetric" if p < min(H_, W_) else "edge")          # 絵の外は、折り返した絵で（物の写しも一緒に折り返る）
        f = f[s.y0 + p:s.y0 + p + W, s.x0 + p:s.x0 + p + W]
        f = cv2.resize(f, (R, R), interpolation=cv2.INTER_AREA) if g > 1 else np.array(f)
        s.f, far = np.ascontiguousarray(f[..., :3]), f[..., 3] < .01                 # far：背景だけの所
        a, b = (np.floor((np.float64(q) - (s.x0, s.y0)) / s.g).astype(int) for q in ((x, y), (x + w, y + h)))
        at = np.s_[max(a[1], 0):b[1] + 1, max(a[0], 0):b[0] + 1]
        s._even(far, dirt.noise, max(x, y, W_ - x - w, H_ - y - h) / s.g)             # 背景だけの幅が広いほど、大きなうねりまで測れる
        ring = np.zeros((R, R), np.uint8)
        ring[at] = 1
        ring = cv2.dilate(ring, np.ones((3, 3), np.uint8), iterations=max(int(.18 * np.sqrt(ring.sum())), 1)) > 0
        s.low, s.high = np.quantile(s.f[ring & far], (.1, .9), axis=0) if (ring & far).any() else (s.f.min((0, 1)), s.f.max((0, 1)))        # 物のまわりの、地面の色の範囲

    def _even(s, far, noise, wide):
        d = s.f - soft(s.f, 3 * s.blur + 2)
        d, v = d[far], None
        for _ in range(4):                                                           # 道路や建物の縁に引っ張られないように
            q = d if v is None else d * np.sqrt(v)[:, None]
            c = np.float64(q.T @ q) / (len(d) if v is None else float(v.sum())) + np.eye(3) * .5
            v = np.float32(1 / np.maximum(np.einsum("ij,jk,ik->i", d, np.linalg.inv(c), d) / 3, 1))
        e, U = np.linalg.eigh(c)
        s.even, s.back = np.float32(U * e ** -.5 @ U.T), np.float32(U * e ** .5 @ U.T)       # 色の揺れをそろえる・戻す
        s.light = s.back @ LUMA                                                      # そろえた色での足し引き → 明るさの足し引き
        V = (s.f - np.median(s.f[far], 0)) @ s.even
        side = int(np.clip(wide, 8, 24))
        win = np.float32(np.outer(np.hanning(side + 2)[1:-1], np.hanning(side + 2)[1:-1]))
        P, many = np.zeros((side, side // 2 + 1)), 0
        for least in (1., .8, .6, 0.):                                               # 背景だけの升から、細かさごとの揺れの強さを
            for j in range(0, len(V) - side + 1, side // 4):
                for i in range(0, len(V) - side + 1, side // 4):
                    if far[j:j + side, i:i + side].mean() >= least:
                        q = V[j:j + side, i:i + side]
                        P += (np.abs(FT.rfft2((q - q.mean((0, 1))) * win[..., None], axes=(0, 1))) ** 2).mean(2)
                        many += 1
            if many >= 6:
                break
        P /= max(many, 1) * float((win ** 2).sum())
        r = np.hypot(np.fft.fftfreq(side)[:, None], np.fft.rfftfreq(side)[None])
        at = np.arange(1, side) / side
        near = np.exp(-((r[None] - at[:, None, None]) / (.6 / side)) ** 2 / 2) * (r > 0)
        line = np.log((near * P).sum((1, 2)) / np.maximum(near.sum((1, 2)), 1e-9) + 1e-9)
        line = np.concatenate([[line[0] + 2.2 * np.log(4)], line])                    # いちばん大きなうねり（窓より広い分）は、同じ坂で延ばす
        quiet = np.log((max(noise, 1.) * .6) ** 2 * float(np.trace(s.even @ s.even)) / 3)
        n = s.n
        f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
        s.half = np.full(n // 2 + 1, 2 ** .5 / n, np.float32)                        # 波を半分だけ持つので、その分の重み（内積が、絵の上の内積と同じになる）
        s.half[0] = s.half[-1] = 1 / n
        W = np.exp(-.5 * np.interp(np.log(np.maximum(f, 1 / n / 2)), np.log(np.concatenate([[1 / side / 4], at])), np.maximum(line, quiet))) * np.exp(-2 * np.pi ** 2 * s.more ** 2 * f * f)
        W[0, 0] = 0
        s.early = s.blur < .9                                                        # 小さなぼけは、縮める前にかける（細かい波が折り返さないように）。大きなぼけは、波の上で
        s.W = np.float32(W * s.half)
        s.soft = s.W if s.early else np.float32(s.W * np.exp(-2 * np.pi ** 2 * s.blur ** 2 * f * f))
        t = np.minimum(np.arange(n) + .5, n - .5 - np.arange(n)) / (.08 * n)
        t = np.float32(np.sin(np.pi / 2 * np.minimum(t, 1)) ** 2)
        V = V[s.at:s.at + n, s.at:s.at + n]
        s.D = FT.rfft2(np.ascontiguousarray(((V - np.median(V, (0, 1))) * (t[:, None] * t[None])[..., None]).transpose(2, 0, 1)), axes=(1, 2)) * s.W
        s.free = s.D / s.half ** 2

    def odd(s, p, r=None):
        """物の色 p・影の色 r（そろえた色での、地面からの足し引き。(3,) か (3, 場所)）が、ありえない分の割り引き"""
        def over(q, low, high):
            q = s.back @ q
            return ((q - np.clip(q.T, low, high).T) ** 2).sum(0)
        out = over(p, -s.high - 10, 265 - s.low) / (2 * 15 ** 2)
        return out if r is None else out + over(r, -s.high - 5, 2.) / (2 * 6 ** 2)

    def to(s, x, y):
        """入力の画素の場所 → 窓の升"""
        return (x - s.x0 + .5) / s.g - .5 - s.at, (y - s.y0 + .5) / s.g - .5 - s.at

    def out(s, x, y):
        return (x + s.at + .5) * s.g - .5 + s.x0, (y + s.at + .5) * s.g - .5 + s.y0

    def seen(s, shape: Shape, f: Found, only=False):
        """この絵での見え方（ぼけて、升目に縮んだ形）を、揺れを 1 にそろえた波で：(不透明度, 影（f.sun があれば）, 色の模様 3 面（あれば）) の並び。only：影だけ"""
        n = s.n
        u, v = s.to(f.x, f.y)
        where = (f.turn, 2 * f.size / s.g, 2 * u + .5, 2 * v + .5, 2 * n)            # 2 倍の細かさで置いて、縮める
        flat = only or shape.plain
        a = _put(shape, *where, only=flat)

        def small(a):
            return cv2.resize(cv2.GaussianBlur(a, (0, 0), 2 * s.blur) if s.early else a, (n, n), interpolation=cv2.INTER_AREA)
        q = small(a)
        out = [] if only else [q if flat else q[..., 3]]
        if f.sun:
            out.append(small(_put(shape, *where, sun=(2 * f.sun[0] / s.g, f.sun[1]), only=True) * (1 - (a if flat else a[..., 3]))))
        if not flat:
            out += cv2.split(cv2.transform(q, np.hstack([s.even, -(s.even @ shape.mean)[:, None]])))
        out = np.stack(out)
        return FT.rfft2(out, axes=(1, 2)) * s.soft

    @staticmethod
    def dots(a, b):
        """波の並びどうしの、内積の表（揺れ 1 個ぶんを単位に）"""
        return np.float64(a.reshape(len(a), -1).view(np.float32) @ b.reshape(len(b), -1).view(np.float32).T)


# ---- 探す

def _size_prior(s: Shape, turn, size, box) -> float:
    """枠の描き方から：物の（幅, 高さ）は、枠より少し小さいくらいのはず"""
    a, b = _reach(s, turn)
    p, q = np.log(box[2] / (a * size * LOOSE)), np.log(box[3] / (b * size * LOOSE))
    return -.5 * float(p * p + q * q) / SLACK ** 2


def _sign(G: Ground, s: Shape, no: int) -> float:
    """見本が地面より明るいか（1）、暗いか（-1）、どちらとも言えないか（0）"""
    if no < 0:
        return 0.
    y = G.f @ LUMA
    d = float(s.mean @ LUMA) - float(np.median(y))
    return float(np.sign(d)) if abs(d) > 30 + .5 * float(np.std(y)) else 0.


def _explain(M, V, u, dark: bool):
    """この絵の、どこまでを説明できるか。M：見本の波どうしの内積（不透明度, 影（dark の時）, 色の模様 3 面）。V：不透明度と影の、絵との内積（(1 か 2, 色)）。u：模様と絵の内積（合計）。
    V と u は、場所ごとの並びでもよい → (確からしさの対数, 係数（不透明度・影・模様の強さ）)"""
    k = 2 if dark else 1
    tt = max(M[0, 0], 1e-6)
    if dark:
        det = max(tt * M[1, 1] - M[0, 1] ** 2, 1e-3 * tt * tt)
        inv = np.float64([[M[1, 1], -M[0, 1]], [-M[0, 1], tt]]) / det
    else:
        inv = np.float64([[1 / tt]])
    coef = np.tensordot(inv, V, 1)                                                   # 色は、最小二乗で決まる
    good, g = (V * coef).sum((0, 1)) / 2, None
    if len(M) > k:                                                                   # 模様の強さは、1 くらいのはず
        W = M[:k, k:]
        own = inv @ W
        much = float(np.trace(M[k:, k:]) - (W * own).sum())
        g = (u - np.tensordot(W, coef, 2) + FIRM) / (much + FIRM)
        good = good + (g * g * (much + FIRM) - FIRM) / 2
        coef = coef - np.multiply.outer(own, g)
    return good, coef, g


def _look(G: Ground, shapes, box, size, shadow, colour) -> list[Found]:
    """見本ごとの、いちばん合う置き方（向き・大きさ・場所・影を総当たり）"""
    x, y, w, h = box
    n, lag = G.n, 2 if max(w, h) / G.g < 16 else 1                                  # 小さな物では、半画素ずつ動かして見る
    N = n * lag
    far = [max(int(np.ceil(lag * (.24 * q + 1) / G.g)), 1) for q in (w, h)]
    J, I = np.meshgrid(np.arange(-far[1], far[1] + 1), np.arange(-far[0], far[0] + 1), indexing="ij")
    J, I = J.ravel(), I.ravel()
    c = G.out((n - 1) / 2, (n - 1) / 2)
    mid = np.float32(-.5 * (((I * G.g / lag + c[0] - x - (w - 1) / 2) / (.16 * w + .5)) ** 2 + ((J * G.g / lag + c[1] - y - (h - 1) / 2) / (.16 * h + .5)) ** 2))
    blur, out = max(G.blur, G.more), []

    def slide(Z):
        """見本をどこへずらすと、絵と重なるか。Z：見本の波の共役 × 絵の波（(面, 波)）"""
        if lag > 1:
            Z = np.fft.ifftshift(np.pad(np.fft.fftshift(Z, 1), ((0, 0), ((N - n) // 2,) * 2, (0, N // 2 - n // 2))), 1)
        return (FT.irfft2(Z, s=(N, N), axes=(1, 2)) * lag ** 2)[:, J % N, I % N]
    for no, s in shapes:
        px = size[no] if no >= 0 else None
        long = max((px or max(w, h)) / G.g, 4)
        step = float(np.clip(np.degrees(blur / (long / 2)) * .8, 5, 15 if no >= 0 else 22.5))
        ways = np.arange(0, 360 if no >= 0 else 180, 360 / round(360 / step))
        want = _sign(G, s, no) if colour else 0.
        poses = []
        for t in ways:
            a, b = _reach(s, t)
            for z in ((px,) if px else [np.sqrt(w / a * h / b) * q for q in FILLS]):
                if px or z * max(a / w, b / h) < 1.35:
                    poses.append(Found(no, float(t), float(z), *c))

        def best(f, Z, V, u):
            good, q, _ = _explain(G.dots(Z, Z), V, u, bool(f.sun))
            good = good + mid - G.odd(*q[:2]) - (OPPOSITE * (G.light @ q[0] * want < 0) if want else 0.) - (EXTRA if f.sun else 0.)
            i = int(good.argmax())
            return float(good[i]) + _size_prior(s, f.turn, f.size, box), i, f
        first, seen = [], []
        for f in poses:
            Z = G.seen(s, f)
            maps = slide(np.concatenate([np.conj(Z[0]) * G.free] + ([(np.conj(Z[1:]) * G.free).sum(0)[None]] if len(Z) > 1 else [])))
            V, u = maps[None, :3], maps[3] if len(Z) > 1 else None
            first.append((*best(f, Z, V, u), Z, V, u))
        for _, _, f, Z, V, u in sorted(first, key=lambda q: -q[0])[:KEEP if shadow else 0]:
            for sun in SUNS:
                q = replace(f, sun=(sun[0] * f.size, float(sun[1])))
                H = G.seen(s, q, only=True)
                seen.append(best(q, np.concatenate([Z[:1], H, Z[1:]]), np.concatenate([V, slide(np.conj(H[0]) * G.free)[None]]), u))
        tops = []
        for good, i, f in sorted(seen + [q[:3] for q in first], key=lambda q: -q[0]):
            if all(abs((f.turn - q.turn + 180) % 360 - 180) > 1.6 * step for q in tops):
                tops.append(replace(f, x=f.x + I[i] * G.g / lag, y=f.y + J[i] * G.g / lag, good=good))
            if len(tops) == (3 if no >= 0 else 1):
                break
        out += tops
    return out


class Closer:
    """見つけた置き方を、画素より細かく詰める"""

    def __init__(s, G: Ground, shape: Shape, no: int, box, size, colour: bool, shadow: bool):
        s.G, s.shape, s.box, s.size, s.shadow = G, shape, box, size, shadow
        s.want = _sign(G, shape, no) if colour else 0.
        s.unit = max(G.g * G.blur, .5)

    def explain(s, f: Found):
        G = s.G
        Z, k = G.seen(s.shape, f), 2 if f.sun else 1
        V = G.dots(Z[:k], G.D)
        good, coef, g = _explain(G.dots(Z, Z), V, float((Z[k:].reshape(-1).view(np.float32) @ G.D.reshape(-1).view(np.float32))) if len(Z) > k else None, k == 2)
        return float(good), Z, coef, g

    def good(s, f: Found) -> float:
        (x, y, w, h), G = s.box, s.G
        out, _, coef, _ = s.explain(f)
        off = abs(f.x - x - (w - 1) / 2) / (.16 * w + .5), abs(f.y - y - (h - 1) / 2) / (.16 * h + .5)
        out += _size_prior(s.shape, f.turn, f.size, s.box) - .5 * (off[0] ** 2 + off[1] ** 2) - 20 * max(max(off) - 1.6, 0) - float(G.odd(*coef))
        if s.want and float(G.light @ coef[0]) * s.want < 0:
            out -= OPPOSITE
        if s.size:
            out -= .5 * (np.log(f.size / s.size) / .02) ** 2
        if f.sun:
            out -= EXTRA + 40 * max(f.sun[0] / f.size - .5, 0) + 400 * max(.05 - f.sun[0] / f.size, 0)
        return out

    def climb(s, f: Found, many: int, step: float) -> Found:
        """山登り（many：1 つの物差しあたりの回数）"""
        def posed(p):
            return replace(f, turn=f.turn + p[0] * 5, size=f.size * float(np.exp(p[1] * .08)), x=f.x + p[2] * s.unit, y=f.y + p[3] * s.unit,
                           sun=None if f.sun is None else (f.sun[0] * float(np.exp(p[4] * .3)), f.sun[1] + p[5] * 20))
        dim = 4 if f.sun is None else 6
        o = minimize(lambda p: -s.good(posed(p)), np.zeros(dim), method="Nelder-Mead",
                     options=dict(maxfev=many * dim, xatol=.01, fatol=.02, initial_simplex=np.vstack([np.zeros(dim), np.eye(dim) * step])))
        return replace(posed(o.x), good=-float(o.fun))

    def rest(s, f: Found) -> float:
        """見本で説明した残りの、物と影のあたりでの強さ（背景の揺れと同じなら 1。見本と実物の形が違うほど大きい）"""
        G, n = s.G, s.G.n
        _, Z, coef, g = s.explain(f)
        coef = np.complex64(np.vstack([coef, np.eye(3) * g]) if g is not None else coef)
        left = FT.irfft2((G.D - np.tensordot(coef.T, Z, 1)) / G.half, s=(n, n), axes=(1, 2))
        u, v = G.to(f.x, f.y)
        near = _put(s.shape, f.turn, f.size / G.g, u, v, n, only=True)
        if f.sun:
            near = np.maximum(near, _put(s.shape, f.turn, f.size / G.g, u, v, n, (f.sun[0] / G.g, f.sun[1]), True))
        near = cv2.dilate(np.uint8(near > .2), np.ones((3, 3), np.uint8)) > 0
        return max(float((left[:, near] ** 2).mean()), 1.) if near.any() else 1.

    def __call__(s, f: Found, fine=False) -> Found:
        many, step = (28, .4) if fine else (14, 1.)
        bare = s.climb(replace(f, sun=None), many, step)
        if not s.shadow:
            return bare
        first = max([replace(bare, sun=(a * bare.size, float(b))) for a, b in SUNS] + ([f] if f.sun else []), key=s.good)
        if s.good(first) < bare.good - EXTRA:
            return bare
        dark = s.climb(first, many, step * .7)
        gain = dark.good + EXTRA - bare.good
        return dark if gain > EXTRA and gain > (EXTRA + 3) * s.rest(dark) + SHARE * bare.good else bare  # 影を足して、はっきり良くなる時だけ


def _same(a: Found, b: Found) -> bool:
    """同じ答えと言えるほど、近い置き方か"""
    return a.shape == b.shape and abs((a.turn - b.turn + 180) % 360 - 180) <= 25 and np.hypot(a.x - b.x, a.y - b.y) <= .3 * a.size


def _near(shape, boxes, side: int = 512):
    """枠を全部含む、side px 以上の窓（絵が小さければ、絵の全体）：(縦の範囲, 横の範囲)"""
    out = []
    for i, n in ((1, shape[0]), (0, shape[1])):
        a, b = min(q[i] for q in boxes), max(q[i] + q[i + 2] for q in boxes)
        more = max(side - (b - a), b - a) // 2
        out.append(slice(max(min(a - more, n - side), 0), min(max(b + more, side), n)))
    return tuple(out)


def dirt_of(pic: np.ndarray) -> Dirt:
    """ぼけと雑音。大きなぼけは、絵を縮めて読む"""
    first = d = read(np.float32(pic[..., :3]))
    k = 1
    while d.blur > 2 and min(pic.shape[:2]) >= 96 * k:
        k *= 2
        d = read(cv2.resize(np.float32(pic[..., :3]), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA))
    blur = max(d.blur * k, LENS if min(pic.shape[:2]) < 40 else .3)                  # 小さすぎて読めない絵は、ふつうの写真のぼけとみなす
    return replace(first, blur=blur, bleed=max(first.bleed, blur))


def find(pic: np.ndarray, shapes: list[Shape], box, dirt: Dirt | None = None, size=None, shadow: bool = True, colour: bool = True) -> tuple[Found, dict]:
    """(いちばん合う置き方, 決めたこと)。pic：RGB(A)。box：左, 上, 幅, 高さ（px）。size：見本の長い辺が、この絵で何 px か（分かっている時。見本ごとの並びでもよい）。
    colour：見本の明るさ（地面より明るいか暗いか）も手がかりにする"""
    dirt = dirt or dirt_of(pic)
    many = [(i, s) for i, s in enumerate(shapes)] + [(-1 - i, _blob(r)) for i, r in enumerate(BLOBS)]
    size = list(size) if isinstance(size, (list, tuple)) else [size] * len(shapes)
    long = max([q for q in size if q] or [max(box[2:])])
    tops = _look(Ground(pic, box, dirt, long, ROUGH, min(1., .045 * long)), many, box, size, shadow, colour)
    G = Ground(pic, box, dirt, long, FINE)
    close = {no: Closer(G, s, no, box, size[no] if no >= 0 else None, colour, shadow) for no, s in many}
    tuned = sorted((close[f.shape](f) for f in tops), key=lambda f: -f.good)
    last = [f for i, f in enumerate(tuned) if not any(_same(f, q) for q in tuned[:i])]
    tuned = sorted([close[f.shape](f, True) for f in last[:3]] + last[3:], key=lambda f: -f.good)
    best = next(f for f in tuned if f.shape >= 0)
    rest = close[best.shape].rest(best)

    def next_best(ok):
        f = next((f for f in tuned if f is not best and ok(f)), None)
        if f is None:
            return None, 99.
        return "ただのかたまり" if f.shape < 0 else f"{shapes[f.shape].name}・{f.turn % 360:.0f} 度", round((best.good - f.good) / rest, 1)
    kind, posture = next_best(lambda f: f.shape >= 0 and f.shape != best.shape), next_best(lambda f: f.shape < 0 or f.shape == best.shape and not _same(f, best))
    told = {"sample": shapes[best.shape].name, "turn": round(float(best.turn % 360), 1), "size": round(float(best.size), 2), "at": [round(float(best.x), 2), round(float(best.y), 2)],
            "shadow": [round(float(q), 1) for q in best.sun] if best.sun else None, "other_sample": kind, "other_way": posture,
            "sure": bool(min(kind[1], posture[1]) > SURE and best.size >= SHORT and rest < OTHER), "blur": round(float(dirt.blur), 2), "good": round(float(best.good), 1), "rest": round(rest, 1)}
    return best, told


# ---- 描く

def _lift(pic: np.ndarray, s: Shape, f: Found, blur: float):
    """絵から、物と影の分を引く → (左, 上, 地面だけの絵, 物の色, 模様の強さ, 影の濃さ（地面の明るさの倍率、色ごと）)"""
    H_, W_ = pic.shape[:2]
    far = .72 * f.size + (f.sun[0] if f.sun else 0) + 6 * blur + 4
    l, t, r, b = max(int(f.x - far), 0), max(int(f.y - far), 0), min(int(f.x + far) + 2, W_), min(int(f.y + far) + 2, H_)      # noqa: E741
    D, k = np.float32(pic[t:b, l:r, :3]), 3 if f.size < 300 else 2 if f.size < 900 else 1
    where = (f.turn, k * f.size, k * (f.x - l) + (k - 1) / 2, k * (f.y - t) + (k - 1) / 2, (k * (r - l), k * (b - t)))

    def small(a):
        return cv2.resize(cv2.GaussianBlur(a, (0, 0), max(k * blur, .3)), (r - l, b - t), interpolation=cv2.INTER_AREA)
    a = _put(s, *where)
    H = small(_put(s, *where, sun=(k * f.sun[0], f.sun[1]), only=True) * (1 - a[..., 3]))[..., None] if f.sun else None
    a = small(a)
    A, P = a[..., 3:], a[..., :3] - a[..., 3:] * s.mean
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cover = cv2.dilate(np.maximum(A, H if H is not None else 0)[..., 0], ball)
    G = _under(D, np.clip(1 - 14 * cover, 0, 1), np.median(D[cover < .03], 0) if (cover < .03).any() else np.median(D, (0, 1)))  # 物と影の下の地面
    under = (A * G).sum((0, 1)) / max(float(A.sum()), 1e-3)
    y, C, S, g = D - G * (1 - A), under, np.zeros(3), 1.
    aa, ah, hh = float((A * A).sum()) + 1e-3, float((A * H).sum()) if H is not None else 0., float((H * H).sum()) + 4 if H is not None else 1.
    for _ in range(4):
        q = y - g * P
        p, d = (A * q).sum((0, 1)), (H * q).sum((0, 1)) - 4 * .6 * under if H is not None else np.zeros(3)                      # 影は、地面の .4 倍くらいの暗さ
        S = np.clip((d * aa - p * ah) / max(aa * hh - ah * ah, 1e-3), -.85 * under, 0) if H is not None else S
        C = np.clip((p - ah * S) / aa, 0, 255)
        if not s.plain:
            left = y - A * np.float32(C) - (H * np.float32(S) if H is not None else 0)
            g = float(np.clip(((P * left).sum() + 400) / ((P * P).sum() + 400), .3, 1.5))
    dark = H * np.float32(S) if H is not None else 0
    ground = D - A * np.float32(C) - g * P - dark + A * G
    n = 2 * int(np.ceil(1.2 * blur)) + 3
    m = soft(np.clip(6 * cv2.dilate(A[..., 0], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))), 0, 1), .6)[..., None]
    return l, t, np.clip(ground * (1 - m) + G * m, 0, 255), np.float32(C), g, np.float32(np.clip(1 + S / np.maximum(under, 8), .15, 1))


def _large(s: Shape, px: float) -> Shape:
    """長い辺が px になるまで、見本も描き上げて大きくする"""
    from .kirei import enlarge
    while s.long < .8 * px and s.long < 2048:
        s = shape_of(enlarge(np.pad(s.full, ((4, 4), (4, 4), (0, 0))), (2 * (s.full.shape[1] + 8), 2 * (s.full.shape[0] + 8)))[0], s.name)
    return s


def _draw(big: np.ndarray, s: Shape, f: Found, k: float, view, C, g, dark) -> None:
    """k 倍にした地面の絵 big（RGBA、view の所）の上に、影と見本をくっきり描く（その場で書きかえる）"""
    X, Y, long = (f.x - view[0] + .5) * k - .5, (f.y - view[1] + .5) * k - .5, f.size * k
    sun = (f.sun[0] * k, f.sun[1]) if f.sun else None
    haze = .3 + .012 * long if sun else 0.                                           # 影のふちは、わずかに甘い
    far = .72 * long + (sun[0] + 4 * haze if sun else 0) + 2
    H, W = big.shape[:2]
    y0, y1, x0, x1 = max(int(Y - far), 0), min(int(Y + far) + 2, H), max(int(X - far), 0), min(int(X + far) + 2, W)
    s = _large(s, long)
    grow = max(2 * long / s.long, 1.)
    side = 768
    for t in range(y0, y1, side):
        for l in range(x0, x1, side):                                                # noqa: E741
            b, r = min(t + side, y1), min(l + side, x1)
            B = np.float32(big[t:b, l:r, :3])
            if sun:
                e = int(np.ceil(3 * haze)) + 1
                q = _put(s, f.turn, long, X - l + e, Y - t + e, (r - l + 2 * e, b - t + 2 * e), sun, True)
                B *= 1 - soft(q, haze)[e:-e, e:-e, None] * (1 - dark)
            a = _put(s, f.turn, 2 * long, 2 * (X - l) + .5, 2 * (Y - t) + .5, (2 * (r - l), 2 * (b - t)))
            if grow > 1.5:                                                           # 見本の細かさが足りない時は、ふちだけを立て直す
                v = np.clip((a[..., 3:] - .5) * grow * .7 + .5, 0, 1)
                a = np.dstack([a[..., :3] / np.maximum(a[..., 3:], 1e-3) * v, v])
            a = cv2.resize(a, (r - l, b - t), interpolation=cv2.INTER_AREA)
            A = a[..., 3:]
            big[t:b, l:r, :3] = np.uint8(np.rint(np.clip(B * (1 - A) + g * (a[..., :3] - A * s.mean) + A * C, 0, 255)))
            if big.shape[2] == 4:
                big[t:b, l:r, 3] = np.maximum(big[t:b, l:r, 3], np.uint8(np.rint(A[..., 0] * 255)))


def redraw(rgba: np.ndarray, shapes: list[Shape], boxes, k: float = 1., view=None, method: str | None = None, size=None, shadow: bool = True, own: bool = False, marks: list | None = None) -> tuple[np.ndarray, list[dict]]:
    """(k 倍にして、枠の物を見本で描き直した RGBA, 枠ごとに決めたこと)。view：仕上がりに見せる所（左, 上, 幅, 高さ。省くと絵の全体）。
    method：見本の外の描き方（kirei・auto・そのまま。省くと、1 倍はそのまま、拡大は auto）。size：見本の長い辺が、この絵で何 px か。own：色を絵に合わせず、見本のまま"""
    from .crop import MOST, crop
    if not 1 <= k <= MOST:
        raise SampleError(f"倍率は 1〜{MOST:g} です")
    view = tuple(view or (0, 0, rgba.shape[1], rgba.shape[0]))
    if max(view[2:]) * k > LONGEST:
        raise SampleError(f"仕上がりが大きすぎます（長い辺が {max(view[2:]) * k:.0f} px。{LONGEST} px までにしてください。--view で、見せる所をしぼれます）")
    method = method or ("そのまま" if k == 1 else "auto")
    if method not in METHODS:
        raise SampleError(f"--method は {'・'.join(METHODS)} です")
    if not shapes or not boxes:
        raise SampleError("--with で見本を、--box で物のある所を指定してください")
    ground, dirt, put, told = rgba.copy(), dirt_of(rgba[_near(rgba.shape, boxes)]), [], []
    for box in boxes:
        f, how = find(ground, shapes, box, dirt, size, shadow)
        l, t, clean, C, g, dark = _lift(ground, shapes[f.shape], f, dirt.blur)        # noqa: E741
        ground[t:t + clean.shape[0], l:l + clean.shape[1], :3] = np.uint8(np.rint(clean))
        put.append((f, shapes[f.shape].mean if own else C, 1. if own else g, dark))
        told.append({**how, "colour": [int(round(float(q))) for q in C]})
    if method == "そのまま":
        x, y, w, h = view
        big = cv2.resize(ground[y:y + h, x:x + w], (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_CUBIC) if k > 1 else ground[y:y + h, x:x + w].copy()
    else:
        big = crop(ground, view, k, method=method)[0]
    under = big.copy() if marks is not None else None
    for f, C, g, dark in put:
        _draw(big, shapes[f.shape], f, k, view, C, g, dark)
    if marks is not None:                                # 見本で描いた所と、写っていた物を消した所
        x, y, w, h = view
        gone = np.uint8((ground != rgba)[y:y + h, x:x + w].any(2))
        marks.append((big != under).any(2) | (cv2.resize(gone, big.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0))
    return big, told


def run_cli(a) -> int:
    from .crop import CropError, box_of
    from .draw import picfile as PF
    from .draw.enlargefolder import FolderError
    try:
        if PF.covers([a.out, *([origin.beside(a.out)] if a.map else [])], [a.item, *a.sample]):
            raise SampleError("出力が、元の絵か見本と同じです。別の名前にしてください")
        if a.out.suffix.lower() not in PF.NOTED:
            raise SampleError(f"-o は {'・'.join(s[1:] for s in PF.NOTED)} のどれかにしてください（見本で描いたことを、絵のファイルに書き込みます）")
        rgba, info = PF.read(a.item)
        shapes = [shape_of(PF.read(q)[0], q.stem) for q in a.sample]
        if a.size and len(a.size) not in (1, len(shapes)):
            raise SampleError("--size は、1 つか、見本と同じ数だけ並べてください")
        wide = rgba.shape[1::-1]
        boxes, view = [box_of(b, wide) for b in a.box], box_of(a.view, wide) if a.view else None
        k = a.width / (view[2] if view else wide[0]) if a.width else a.scale
        big, told = redraw(rgba, shapes, boxes, k, view, a.method, (a.size * len(shapes) if len(a.size) == 1 else a.size) if a.size else None, a.shadow == "自動", a.colour == "見本", marks := [])
        a.out.parent.mkdir(parents=True, exist_ok=True)
        PF.write(a.out, big, replace(info, note=NOTE))
        if a.map:
            o = origin.trace(rgba, big, box=view, given=marks[0])
            o.write(origin.beside(a.out))
    except (SampleError, CropError, FolderError, PF.PicFileError, OSError) as error:
        print(f"sample: {error}")
        return 2
    for q in told:
        print(f"{q['sample']}：向き {q['turn']:.0f} 度・長さ {q['size']:.1f} px・場所 {q['at'][0]:.1f}, {q['at'][1]:.1f}{'・影あり' if q['shadow'] else ''}")
        near = min((q["other_sample"], q["other_way"]), key=lambda v: v[1])
        if near[0] and near[1] <= SURE:
            print(f"  この形だとは言い切れません：「{near[0]}」とも、ほとんど同じくらい合います")
        elif q["size"] < SHORT:
            print(f"  この形だとは言い切れません：物が小さすぎます（{q['size']:.1f} px）")
        if q["rest"] >= OTHER:
            print(f"  見本と、写っている物とは、細かい所が違います（背景の揺れの {q['rest']:.0f} 倍）。形の近い、別の物かもしれません")
    print(f"{big.shape[1]}×{big.shape[0]} px（{k:.2f} 倍）　→ {a.out}")
    if a.map:
        print(f"由来：{origin.told(o.shares())}　→ {origin.beside(a.out)}")
    print(NOTE)
    return 0


def arguments(p) -> None:
    p.add_argument("item", type=Path, help="元の絵")
    p.add_argument("-o", "--out", type=Path, required=True, help="書く絵")
    p.add_argument("--with", dest="sample", type=Path, nargs="+", required=True, help="形の見本：背景の透明な PNG（背景が一色の絵でもよい）。何枚か渡すと、いちばん合う物を選ぶ")
    p.add_argument("--box", action="append", required=True, help="物のある所：左,上,幅,高さ（px か %%）。物がちょうど入るくらいに。いくつでも並べられる")
    p.add_argument("--map", action="store_true", help=origin.HELP)
    p.add_argument("--view", help="仕上がりに見せる所：左,上,幅,高さ（px か %%）。省くと、絵の全体")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--scale", type=float, default=4., help="倍率（1〜8192、既定 4。仕上がりは、長い辺が 16384 px まで）")
    how.add_argument("--width", type=int, help="仕上がりの幅（px）。--scale の代わり")
    p.add_argument("--size", type=float, nargs="+", help="見本の長い辺が、元の絵で何 px か（分かっている時。小さな物が、ずっと当たりやすくなる）")
    p.add_argument("--shadow", choices=("自動", "なし"), default="自動", help="自動（既定）：影も探して、描く")
    p.add_argument("--colour", choices=("絵", "見本"), default="絵", help="絵（既定）：物の色を、元の絵に合わせる。見本：見本の色のまま")
    p.add_argument("--method", choices=METHODS, help="見本の外の描き方。kirei：描き上げたようにきれいに、auto：元に忠実に、そのまま：ふつうの拡大。省くと、1 倍はそのまま、拡大は auto")
