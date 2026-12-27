"""月・惑星・太陽の動画を、1 枚に重ねる。

空気のゆらぎは、コマごと・場所ごとに、絵をゆがめて、ぼかす。
  1. 全部のコマの、大きなずれを合わせる。はっきり写ったコマだけで、見本を作る
  2. 見本と比べて、場所ごとのゆがみを読み、まっすぐに戻して重ねる（はっきり写った場所ほど、少し重く）
  3. 残ったぼけの強さを、コマどうしのばらつきから読む（空気のゆらぎの統計の表と比べる）
  4. 空気のぼけと、望遠鏡そのもののぼけを戻す。雑音に埋もれた細かさと、望遠鏡の限界より細かい所は、戻さない
何も描き足さない。黒い空がある時は「光はマイナスにならない」ことだけを使って、縁のまわりの波を消す。"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import fft as FT

from . import proof
from .shift import slide

ROUGH = np.float64([1, 1.5, 2, 3, 4, 5, 6, 8, 10])       # 空気の粗さ（口径 / r0）
FINE = np.arange(13) / 12                                # 細かさ（望遠鏡の限界を 1 として）
# 粗さごと・細かさごとの、M：平均の応答、S：1 コマごとの応答の 2 乗の平均、V：応答のばらつき（平均で割った物）。
# 波面の乱れ（Kolmogorov）から計算した。口径のまん中の 1/4 は副鏡の影。1/10000（V は 1/1000）
TABLE = {
  "M": (
    "10000 8337 6679 5203 4200 3388 2973 2621 2027 1389 787 297 9",
    "10000 8095 6199 4619 3632 2896 2535 2245 1760 1231 710 270 8",
    "10000 7810 5668 4014 3060 2402 2090 1853 1473 1046 610 232 7",
    "10000 7110 4484 2800 1989 1506 1289 1142 929 681 406 153 4",
    "10000 6268 3306 1838 1246 913 766 673 538 387 223 80 2",
    "10000 5469 2408 1213 799 555 447 382 296 208 117 41 1",
    "10000 4664 1716 862 587 403 300 235 179 123 62 20 1",
    "10000 3283 814 419 288 165 108 81 55 33 14 5 0",
    "10000 2199 363 216 158 87 56 36 17 14 8 2 0",
  ),
  "S": (
    "10000 6962 4474 2724 1791 1182 915 709 424 200 66 10 0",
    "10000 6572 3870 2175 1375 905 704 551 336 164 57 9 0",
    "10000 6130 3261 1685 1028 676 526 414 259 131 47 8 0",
    "10000 5127 2111 905 522 354 284 230 151 82 33 6 0",
    "10000 4077 1241 470 276 197 163 136 92 53 23 5 0",
    "10000 3185 725 262 162 122 104 88 62 37 17 4 0",
    "10000 2417 435 173 113 86 73 60 42 26 13 3 0",
    "10000 1312 174 87 62 48 41 35 25 15 8 2 0",
    "10000 674 89 52 38 30 26 22 16 10 5 2 0",
  ),
  "V": (
    "0 7 26 51 69 81 87 86 78 66 54 47 59",
    "0 14 49 97 130 151 162 159 143 119 94 84 117",
    "0 23 81 157 214 253 271 270 244 211 179 171 220",
    "0 46 154 282 381 462 504 509 475 433 407 421 536",
    "0 82 256 419 534 647 717 741 746 755 803 915 1226",
    "0 108 341 547 687 883 1029 1100 1139 1195 1305 1528 2046",
    "0 150 449 653 758 961 1187 1352 1415 1470 1864 2448 3662",
    "0 213 737 963 1106 1612 2221 2670 3099 3688 5129 6154 20924",
    "0 299 1185 1338 1406 2062 2756 3970 6507 5708 6349 10386 16887",
  ),
}
IDEAL = np.float64("10000 8602 7232 5908 4906 4009 3530 3100 2363 1586 884 331 10".split()) / 1e4   # ゆらぎなしの時の応答
LOG2 = .6931            # 雑音の強さは指数分布なので、真ん中の値は平均の .69 倍
AGAIN = 2                 # 場所ごとのゆがみを読む回数
DOUBT, WIDE = 3., 2.5     # 増えた細かさを足す条件：雑音の強さの何倍を引くか・どのくらいの広さで比べるか
AGREE = .9                # 偶数番目と奇数番目のコマの一致が、これ以上の細かさを「確かめた」と言う
SPREAD = 12.              # px：ゆがみを、このくらいなめらかにならす
KEEP = .35                # 全体の一致がこれより低いコマ（雲・別の物）は使わない


class MoonError(ValueError):
    pass


@dataclass
class Moon:
    picture: np.ndarray                  # (h, w, 色)：ぼけを戻した絵
    plain: np.ndarray                    # ぼけを戻す前の、重ねただけの絵
    one: np.ndarray                      # いちばんはっきり写った 1 コマ
    used: int
    many: int
    rough: float                         # 読んだ空気の粗さ（口径 / r0）
    shake: float                         # 残った揺れ（px）
    reach: float                         # 雑音に埋もれずに戻せた細かさ（望遠鏡の限界を 1 として）
    warp: float                          # 場所ごとのゆがみの大きさ（px）
    agreed: float                        # 偶数番目と奇数番目のコマを別に重ねて、一致した細かさ（望遠鏡の限界を 1 として）
    left: list = field(default_factory=list)
    off_map: np.ndarray | None = None           # (h, w)：もう一度ぼかして、重ねた絵と比べた食い違い。1 を超えた所は、雑音では説明できない
    top: int = 0                         # いちばんはっきり写ったコマの番号
    off: list = field(default_factory=list)     # 赤・青の、緑からのずれ（px）


def _ring(h: int, w: int) -> np.ndarray:
    return np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None])


def _window(h: int, w: int) -> np.ndarray:
    def side(n):
        e = min(24, n // 4)
        k = np.arange(n) + .5
        return np.sin(np.pi / 2 * np.minimum(1, np.minimum(k, n - k) / e)) ** 2
    return np.float32(side(h)[:, None] * side(w)[None])


def _peak(c: np.ndarray, near=None):
    """山のてっぺん（周期の絵の並び）：右・下・高さ・とがり具合。near：探す範囲"""
    n, h, w = c.shape
    y, x = np.divmod((c if near is None else np.where(near, c, -np.inf)).reshape(n, -1).argmax(1), w)
    i = np.arange(n)
    v, l, r, u, d = c[i, y, x], c[i, y, x - 1], c[i, y, (x + 1) % w], c[i, y - 1, x], c[i, (y + 1) % h, x]
    sx, sy = np.maximum(2 * v - l - r, 0), np.maximum(2 * v - u - d, 0)
    dx = np.clip(.5 * (r - l) / (sx + 1e-12), -.5, .5) + x
    dy = np.clip(.5 * (d - u) / (sy + 1e-12), -.5, .5) + y
    return (dx + w / 2) % w - w / 2, (dy + h / 2) % h - h / 2, v, np.minimum(sx, sy)


class _Whole:
    """絵全体のずれを、見本と比べて読む"""
    def __init__(self, ref: np.ndarray):
        h, w = ref.shape
        self.w, f = _window(h, w), _ring(h, w)
        self.band = np.float32(np.exp(-(f / .2) ** 2) * (1 - np.exp(-(f * min(h, w) / 1.5) ** 2)))
        self.R = self._turn(ref)
        self.r = self._size(self.R)

    def _turn(self, a):
        return FT.rfft2((a - a.mean()) * self.w) * self.band

    @staticmethod
    def _size(A):
        return float(np.sqrt((np.abs(A[:, 1:-1]) ** 2).sum() * 2 + (np.abs(A[:, [0, -1]]) ** 2).sum()))

    def __call__(self, a: np.ndarray):
        A = self._turn(a)
        x, y, v, _ = _peak(FT.irfft2(A * self.R.conj(), self.w.shape)[None])
        return float(x[0]), float(y[0]), float(v[0]) * self.w.size / max(self.r * self._size(A), 1e-12)


def _steps(n: int, p: int, s: int) -> np.ndarray:
    return np.unique(np.rint(np.linspace(0, n - p, max(1, int(np.ceil((n - p) / s))) + 1)).astype(int))


class _Places:
    """場所ごとのずれを、見本と比べて読む"""
    def __init__(self, ref: np.ndarray, p: int, far: float = 5.):
        self.shape = h, w = ref.shape
        self.p = p = min(p, h, w)
        self.ys, self.xs = _steps(h, p, max(p * 2 // 5, 1)), _steps(w, p, max(p * 2 // 5, 1))
        t = np.hanning(p + 2)[1:-1]
        self.w = np.float32(np.outer(t, t))
        self.R = FT.rfft2(self._cut(ref))
        q = np.minimum(np.arange(p), p - np.arange(p)) <= far
        self.near = q[:, None] & q[None]
        self.soft = np.float32(np.exp(-(_ring(p, p) / .25) ** 2))
        k = lambda n, c: np.float32(np.exp(-.5 * ((np.arange(n)[:, None] - c[None] - (p - 1) / 2) / (SPREAD * p / 40)) ** 2))  # noqa: E731
        self.ky, self.kx = k(h, self.ys), k(w, self.xs)

    def _cut(self, a):
        out = np.stack([a[y:y + self.p, x:x + self.p] for y in self.ys for x in self.xs])
        return (out - out.mean((1, 2), keepdims=True)) * self.w

    def __call__(self, a: np.ndarray):
        """画素ごとのずれ（右・下）と、画素ごとの、はっきり具合"""
        A = FT.rfft2(self._cut(a))
        x, y, _, curve = _peak(FT.irfft2(A * self.R.conj() * self.soft, (self.p, self.p)), self.near)
        grid = len(self.ys), len(self.xs)
        m = curve.reshape(grid)
        mid = np.median(m[m > 0]) if (m > 0).any() else 1.
        m = np.float32(np.minimum(m / mid, 4) + 1e-3)                    # 模様の多い場所の読みを、重く見る
        den = self.ky @ m @ self.kx.T
        u, v = (np.float32(self.ky @ (m * np.float32(q).reshape(grid)) @ self.kx.T / den) for q in (x, y))
        return u, v, np.float32(self.ky @ np.float32(curve).reshape(grid) @ self.kx.T)


def _grey(a: np.ndarray, bayer: bool) -> np.ndarray:
    """ずれを読むための、白黒の絵。色の格子は、2×2 の平均でならす"""
    g = a.mean(2) if a.shape[2] > 1 else a[..., 0]
    return cv2.sepFilter2D(g, -1, np.float32([.25, .5, .25]), np.float32([.25, .5, .25])) if bayer else g


def _body(a: np.ndarray):
    """黒い空の中に写った物の枠（上・左・高さ・幅。どれも偶数）。画面いっぱいの時は None"""
    h, w = a.shape
    g = cv2.GaussianBlur(a, (0, 0), 4)
    low = float(np.percentile(g, 10))
    on = g > low + .06 * (float(np.percentile(g, 99.8)) - low)
    many, lab, stat, _ = cv2.connectedComponentsWithStats(np.uint8(on), connectivity=8)
    if many < 2:
        return None
    x, y, ww, hh, _ = stat[1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))]
    room = max(40, int(.25 * max(ww, hh)))
    y0, x0 = max(y - room, 0) // 2 * 2, max(x - room, 0) // 2 * 2
    high, wide = (min(y + hh + room, h) - y0) // 2 * 2, (min(x + ww + room, w) - x0) // 2 * 2
    return None if high * wide > .7 * h * w or min(high, wide) < 64 else (y0, x0, high, wide)


def _table(s: float, name: str, u: np.ndarray) -> np.ndarray:
    rows = np.float64([np.interp(u, FINE, r) for r in TABLES[name]])
    i = int(np.clip(np.searchsorted(ROUGH, s) - 1, 0, len(ROUGH) - 2))
    t = (s - ROUGH[i]) / (ROUGH[i + 1] - ROUGH[i])
    return np.exp((1 - t) * np.log(np.maximum(rows[i], 1e-6)) + t * np.log(np.maximum(rows[i + 1], 1e-6)))


TABLES = {n: [np.float64(r.split()) / (1e3 if n == "V" else 1e4) for r in rows] for n, rows in TABLE.items()}


def _read(f, pair, total, noise, count, vary, cut):
    """残ったぼけの強さ：（粗さ・揺れ px）。f：細かさ（1 px あたりの波の数）。pair：重ねた絵の、雑音を除いた強さ。total：1 コマの強さの平均。vary：（細かさ, コマごとのばらつき）

    先に、大まかな模様のコマごとのばらつきから、粗さを決める。細かい所のばらつきは、合わせ残した揺れでふくらむので使わない（使うと、荒れた空でも 5 くらいと読む）。
    そのあと、1 コマの強さに比べて、重ねた絵がどれだけ弱くなったかから、合わせ残した揺れを決める"""
    share = np.log(np.clip(pair / np.maximum(total, 1e-12), 1e-4, 1))
    ok = (f > .02) & (f < min(cut * .95, .48)) & (total > .05 * noise["one"]) & (pair > 3 * noise["mean"] / np.sqrt(20))
    if ok.sum() < 4:
        return None
    lost = lambda s: 2 * np.log(_table(s, "M", f / cut)) - np.log(_table(s, "S", f / cut))          # noqa: E731  この粗さだけで弱まる分
    err = np.sqrt(4 * noise["mean"] / np.maximum(pair, 1e-12) / count + .03 ** 2 + (.05 * noise["one"] / np.maximum(total, 1e-12)) ** 2)
    fair = [s for s in np.arange(1, 10.01, .1) if np.average((lost(s) - share)[ok], weights=1 / err[ok]) > -EXCUSE] or [1.]
    broad = (vary[0] > .03) & (vary[0] <= max(BROAD * cut, .08))
    if broad.any():
        seen = np.log(np.maximum(vary[1][broad], 1e-2))
        rough = min(fair, key=lambda s: np.abs(seen - np.log(np.maximum(_table(s, "V", vary[0][broad] / cut) * SMALL, 1e-2))).mean())
    else:
        rough = min(fair, key=lambda s: (np.abs(share - lost(s)) / err)[ok].mean())
    gap = (lost(rough) - share)[ok]
    shake = min(np.arange(0, 3.01, .05), key=lambda q: (f[ok] * np.abs(gap - 4 * np.pi ** 2 * q ** 2 * f[ok] ** 2)).sum())
    return float(rough), float(shake)


SMALL, MOST = .4, 12.                 # コマごとのばらつきの、表との比（効く波の数でそろえた後）・戻す強さの上限
BROAD = .16                           # 粗さを読む、大まかな模様の範囲（望遠鏡の限界を 1 として、ここまで）
EXCUSE = .25                          # 重ねても弱まっていないのに、ばらつきだけが大きい時（雲で明るさが変わった、など）は、ばらつきを信じない。その食い違いの上限（対数）
LENS = 20.                # 望遠鏡のぼけまで戻す時の、強さの上限


def _undone(a: np.ndarray, f: np.ndarray, back: np.ndarray, trust: np.ndarray, read: float, most: float = MOST, sky: float | None = None) -> np.ndarray:
    """ぼけを戻す。絵の外は、いったん折り返しで埋めてから「戻した絵をもう一度ぼかした物」に置きかえていく（端の波を出さない）。
    read：画素を読む式でなまった分（読んだ画素の幅。0 なら無し）。
    sky：黒い空の明るさ（あれば、それより暗い所を作らない）"""
    e = 32
    p = np.pad(np.float32(a), e, mode="reflect")
    h, w = (FT.next_fast_len(n) for n in p.shape)
    soft = _window(h, w)
    p = np.pad(p, ((0, h - p.shape[0]), (0, w - p.shape[1])), mode="edge")
    level = float(a.mean()) if sky is None else sky
    p = (p - level) * soft
    ring = _ring(h, w)
    gain, keep = np.float32(np.interp(ring, f, back)), np.float32(np.interp(ring, f, trust))
    if read:
        gain = gain * np.float32(np.minimum(1 / (np.sinc(np.fft.fftfreq(h) * read)[:, None] * np.sinc(np.fft.rfftfreq(w) * read)[None]) ** 2, 4))
    gain = np.minimum(gain, most)
    here = np.s_[e:e + a.shape[0], e:e + a.shape[1]]
    known = p[here].copy()
    for _ in range(6):
        P = FT.rfft2(p) * keep
        p = FT.irfft2(P, (h, w)) * soft                                  # 戻してから、またぼかすと、ここに来る
        p[here] = known
    X = FT.rfft2(p) * gain * keep
    if sky is None:
        return np.float32(FT.irfft2(X, (h, w))[here] + level)
    # 空より暗くならない絵のうち、X にいちばん近い物。近さは、細かさごとの確かさで量る（確かな所ほど動かさない）
    sure = keep / np.maximum(1 - keep, 1e-4) / np.maximum(gain, 1e-3) ** 2
    sure = np.clip(sure / sure[ring < .02].max(), 1e-3, 1)
    z, v = np.maximum(FT.irfft2(X, (h, w)), 0), np.zeros((h, w), np.float32)
    for _ in range(30):
        x = FT.irfft2((sure * X + .01 * FT.rfft2(z - v)) / (sure + .01), (h, w))
        z = np.maximum(x + v, 0)
        v = v + x - z
    return np.float32(z[here] + level)


def _dark(a: np.ndarray):
    """黒い空の所（無ければ None）：低い所にかたまった、平らな広がり"""
    g = cv2.GaussianBlur(np.float32(a.mean(2)), (0, 0), 2)
    low, high = np.percentile(g, 1), np.percentile(g, 99.5)
    on = g < low + .03 * (high - low)
    return on if on.mean() > .15 else None


def _finish(plain, gap, f, u, back, trust, read, lens, dot, tidy=True) -> np.ndarray:
    """ぼけを戻した絵。u：細かさ（望遠鏡の限界を 1 として）。gap：雑音の見本。dot：望遠鏡の見分けられる大きさ（この絵の px）。tidy：空に残った雑音の、暗い側をならす

    望遠鏡のぼけは、限界に近いほど控えめに戻す。そこで増えた細かさを、同じように戻した雑音と場所ごとに比べて、雑音より強い所だけを足す"""
    if not lens:
        return np.stack([_undone(plain[..., c], f, back, trust, read) for c in range(plain.shape[2])], 2)
    dark = far = _dark(plain)
    if dark is not None:                                                 # 空の明るさは、ぼけを戻した絵の、惑星から遠い半分で読む（戻す前の絵では、荒れた空で惑星の光がにじんで明るい。それより暗い所を消すと、輪郭が痩せる）
        away = cv2.distanceTransform(np.uint8(np.pad(dark, 1, mode="edge")), cv2.DIST_L2, 5)[1:-1, 1:-1]
        far = dark & (away >= np.median(away[dark]))
    gain = back * (np.clip(1 - u ** 2, 0, 1) / np.maximum(np.interp(u, FINE, IDEAL), 1e-4)) ** lens
    even = lambda a: cv2.GaussianBlur(a ** 2, (0, 0), WIDE * dot)          # noqa: E731
    out = []
    for c in range(plain.shape[2]):
        a, n = plain[..., c], gap[..., c]
        sky = None if far is None else float(np.median(_undone(a, f, gain, trust, read, LENS)[far]))
        air = _undone(a, f, back, trust, read)
        more = _undone(a, f, gain, trust, read, LENS, sky) - air
        noise = _undone(n, f, gain, trust, read, LENS) - _undone(n, f, back, trust, read)
        x = air + more * np.clip(1 - DOUBT * even(noise) / np.maximum(even(more), 1e-12), 0, 1)
        out.append(x if sky is None else np.maximum(x, max(sky, float(np.median(x[far]))) if tidy else sky))
    return np.stack(out, 2)


RIM = 2.                 # 惑星の輪郭で確かめる時に許す、にじみのずれ（控えめに戻した時の何倍まで）


def _rim(plain, gap, f, u, back, trust, read, dot) -> float:
    """惑星の輪郭で、読んだぼけが強すぎないかを確かめる。返すのは、戻す強さに掛ける指数（1＝読んだまま）

    まわりは黒い空と分かっているので、戻した絵をもう一度ぼかせば、輪郭のにじみが元と合うはず。ぼけを強く読みすぎていると、合わなくなる。
    弱すぎる方は、輪郭からは分からないので、強める向きには使わない。黒い空が無い絵では、何もしない"""
    if _dark(plain) is None:
        return 1.
    grey, noise = plain.mean(2, keepdims=True), gap.mean(2, keepdims=True)
    g = cv2.GaussianBlur(grey[..., 0], (0, 0), .75 * dot)
    low, high = np.percentile(g, 5), np.percentile(g, 90)
    on = np.uint8(g > low + .35 * (high - low))
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(r) + 1,) * 2)          # noqa: E731
    band = cv2.dilate(on, disc(5 * dot)) > cv2.erode(on, disc(2 * dot))
    if not band.any() or band.all():
        return 1.
    e = 32
    h, w = (n + 2 * e for n in g.shape)
    ring = _ring(h, w)
    keep = np.where(u < 1, trust, 0)
    pixel = np.float32((np.sinc(np.fft.fftfreq(h) * read)[:, None] * np.sinc(np.fft.rfftfreq(w) * read)[None]) ** 2) if read else 1.
    run = lambda a, k: FT.irfft2(FT.rfft2(np.pad(np.float32(a), e, mode="reflect")) * k, (h, w))[e:-e, e:-e]       # noqa: E731
    same = run(grey[..., 0], np.float32(np.interp(ring, f, keep)))

    def miss(k):
        x = _finish(grey, noise, f, u, back ** k, trust, read, 1., dot, False)[..., 0]
        r = run(x, np.float32(np.interp(ring, f, keep * np.interp(u, FINE, IDEAL) / np.maximum(back, 1e-6) ** k)) * pixel) - same
        return float(np.sqrt(np.mean((r[band] - np.median(r[~band])) ** 2)))
    least = miss(.6)
    return next((k for k in (1., .95, .9, .85, .8, .75, .7) if miss(k) <= RIM * least), .6)


def _again(shown, plain, gap, f, u, back, trust, read, lens, dot) -> np.ndarray:
    """検査：戻した絵を、読んだぼけでもう一度ぼかして、重ねた絵と比べる（場所ごと。いちばん合わない色で）"""
    e = 32
    h, w = (n + 2 * e for n in plain.shape[:2])
    ring = _ring(h, w)
    keep = np.where(u < 1, trust ** 2, 0)                                # 雑音に埋もれた細かさは、比べない
    blur = np.float32(np.interp(ring, f, keep * np.interp(u, FINE, IDEAL) ** lens / np.maximum(back, 1e-6)))
    keep = np.float32(np.interp(ring, f, keep))
    if read:
        blur = blur * np.float32((np.sinc(np.fft.fftfreq(h) * read)[:, None] * np.sinc(np.fft.rfftfreq(w) * read)[None]) ** 2)
    run = lambda a, k: FT.irfft2(FT.rfft2(np.pad(np.float32(a), e, mode="reflect")) * k, (h, w))[e:-e, e:-e]       # noqa: E731
    return np.max([proof.misfit(run(shown[..., c], blur), run(plain[..., c], keep), run(gap[..., c], keep), 2 * max(dot / 2, 1)) for c in range(plain.shape[2])], 0)


def _one_place(a: np.ndarray) -> tuple[np.ndarray, list]:
    """色ごとのずれ（低い空では、空気がプリズムになる）を、緑に合わせる"""
    out, off = a.copy(), []
    see = _Whole(a[..., 1])
    for c in (0, 2):
        x = y = 0.
        for _ in range(3):                                               # 窓が動かない分、1 回ではずれを少し小さく読む
            dx, dy, like = see(slide(a[..., c], -x, -y))
            x, y = x + dx, y + dy
        if like > .6 and np.hypot(x, y) < min(a.shape[:2]) / 16:
            out[..., c] = slide(a[..., c], -x, -y)
            off.append((round(x, 2), round(y, 2)))
        else:
            off.append(None)
    return out, off


def together(load, many: int, bayer: np.ndarray | None = None, scale: int = 1, best: float = 1., cut: float | None = None, patch: int = 40, strength: float = 1., lens: float = 1., threads: int = 4, say=None, entire: bool = False) -> Moon:
    """load(i) → (h, w, 色) float32。bayer：(2, 2) の色の番号（0 赤・1 緑・2 青）。best：はっきり写った順に、使うコマの割合。
    cut：望遠鏡の限界の細かさ（コマの 1 px あたりの波の数。ちょうど写しきる組み合わせで .5。分からなければ None）。strength：空気のぼけを戻す強さ（0 で何も戻さない）。lens：望遠鏡のぼけを戻す強さ（0 で、空気のぼけだけ）。entire：黒い空も切り落とさない"""
    say = say or (lambda t: None)
    if many < 8:
        raise MoonError("8 コマ以上いります（何百コマもあると、よく戻ります）")
    if scale not in (1, 2, 3):
        raise MoonError("細かさは 1〜3 です")
    first = load(0)
    h, w, planes = first.shape
    guess, cut = cut is None, .5 if cut is None else cut
    if not .05 <= cut <= 1.5:
        raise MoonError("望遠鏡の限界の細かさ（cut）は .05〜1.5 です")
    if min(h, w) < 48:
        raise MoonError("小さすぎます（48 px 以上）")
    raw = bayer is not None

    def each(work, order):
        """読むのは順に 1 つずつ、計算は同時に"""
        with ThreadPoolExecutor(threads) as pool:
            line = deque()
            for i in order:
                line.append((i, pool.submit(work, i, load(i))))
                if len(line) > threads * 2:
                    j, q = line.popleft()
                    yield j, q.result()
            while line:
                j, q = line.popleft()
                yield j, q.result()

    def crisp(a):
        """はっきり具合。雑音の分は、いちばん細かい揺れから見積もって引く"""
        g = cv2.GaussianBlur(a, (0, 0), 1.2)
        fine = a - cv2.GaussianBlur(a, (0, 0), .7)
        level = max(float(a.mean() - a.min()), 1e-6)
        sigma = 1.4826 * float(np.median(np.abs(fine - np.median(fine)))) / .74
        lap = cv2.Laplacian(g, cv2.CV_32F)[8:-8, 8:-8]
        return max(float((lap ** 2).mean()) - .0345 * sigma ** 2, 0) / level ** 2
    # 1. 大きなずれ
    say(f"{many} コマを合わせています")
    guide = _Whole(_grey(first, raw))

    def look(i, a):
        g = _grey(a, raw)
        return (*guide(g), crisp(g)) if np.isfinite(g).all() else (0., 0., 0., 0.)
    rows = np.zeros((many, 4))
    for i, r in each(look, range(many)):
        rows[i] = r
    good = np.flatnonzero(rows[:, 2] >= min(KEEP, .5 * np.median(rows[:, 2])))
    if len(good) < 8:
        raise MoonError("同じ物が写ったコマが、8 コマありません")
    order = good[np.argsort(-rows[good, 3], kind="stable")]
    top = int(order[0])
    move = rows[:, :2] - rows[top, :2]
    box = None if entire else _body(_grey(load(top), raw))
    if box is not None:                                                  # 黒い空の中の惑星：動く惑星を枠で追って、そのまわりだけを計算する
        y0, x0, high, wide = box
        go = np.int64(np.rint(move / 2) * 2) + (x0, y0)                  # 色の格子がずれないように、2 画素ずつ
        go = np.clip(go, 0, (w - wide, h - high)) // 2 * 2
        move = move - (go - (x0, y0))
        h, w, all_ = high, wide, load

        def load(i):
            x, y = go[i]
            return all_(i)[y:y + high, x:x + wide]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)

    def moved(a, x, y):
        return cv2.remap(a, xx + np.float32(x), yy + np.float32(y), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    few = np.sort(order[:int(np.clip(len(order) * .2, 8, 60))])
    sharp = {}
    for i, g in each(lambda i, a: moved(_grey(a, raw), *move[i]), few):
        sharp[int(i)] = g
    ref = np.mean(list(sharp.values()), 0)
    places = _Places(ref, patch)
    ref = np.mean([moved(g, *places(g)[:2]) for g in sharp.values()], 0)
    del sharp
    # 2. 場所ごとのゆがみを戻して、重ねる
    use = np.sort(order[:max(8, int(round(len(order) * min(max(best, 0), 1))))])
    say(f"{len(use)} コマのゆがみを戻して、重ねています")
    whole, places = _Whole(ref), _Places(ref, patch)
    H, W, colours = h * scale, w * scale, 3 if raw else planes
    gy, gx = (np.mgrid[:H, :W].astype(np.float32) + .5) / scale - .5
    grow = (lambda a: a) if scale == 1 else (lambda a: cv2.remap(a, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    how = cv2.INTER_LINEAR if raw or scale > 1 else cv2.INTER_LANCZOS4
    grid = np.stack([(np.indices((h, w)) % 2 * [[[2]], [[1]]]).sum(0) == k for k in range(4)]) if raw else None
    mask = np.float32(np.stack([sum(grid[k] for k in range(4) if bayer.ravel()[k] == c) for c in range(3)], 2)) if raw else None
    win, ring = _window(h, w), _ring(h, w)
    per = 100
    r = np.minimum((ring * per + .5).astype(int), 71)
    twice = np.full(r.shape, 2.)
    twice[:, 0] = 1
    if w % 2 == 0:
        twice[:, -1] = 1
    count = np.maximum(np.bincount(r.ravel(), twice.ravel(), 72), 1)
    around = lambda a: np.bincount(r.ravel(), (a * twice).ravel(), 72) / count          # noqa: E731
    tame = np.ones_like(ring)                                            # _grey でならした分の、雑音の弱まり方
    calm = ring > .6
    if raw:
        fy, fx = np.abs(np.fft.fftfreq(h))[:, None], np.fft.rfftfreq(w)[None]
        tame = (np.cos(np.pi * fy) * np.cos(np.pi * fx)) ** 4
        calm = (ring > .45) & (np.maximum(fy, fx) < .42)                 # 色の格子が作る縞（端と角）を避ける
    size = min(64, h, w)
    small = _Places(ref, size)
    sr = np.minimum((_ring(size, size) * per / 2 + .5).astype(int), 35)
    tiles = lambda a: np.stack([np.bincount(sr.ravel(), q.ravel(), 36) for q in a])     # noqa: E731
    power = np.abs(small.R) ** 2                                         # 輪郭のように向きのそろった模様は、同じ細かさの波が少ししか無く、平均が効かずにばらつきが大きく見える。その分（効く波の割合）
    both = np.full(power.shape[1:], 2.)
    both[:, 0] = 1
    if size % 2 == 0:
        both[:, -1] = 1
    one, two = tiles(power * both), tiles(power ** 2 * both)
    even = (one ** 4 / np.maximum(two, 1e-30)).sum(0) / np.maximum((one ** 2).sum(0), 1e-30) / np.maximum(np.bincount(sr.ravel(), both.ravel(), 36), 1)
    lit = lambda a: np.maximum([float((a[y:y + small.p, x:x + small.p] * small.w).sum()) for y in small.ys for x in small.xs], 1e-6)      # noqa: E731  場所ごとの明るさ
    bright = lit(ref)

    def straight(i, a):
        g = _grey(a, raw)
        x, y, like = whole(g)
        dx, dy, _ = whole(moved(g, x, y))                                # 窓が動かない分、1 回ではずれを少し小さく読むので、直してから読み直す
        u, v = np.full((h, w), np.float32(x + dx)), np.full((h, w), np.float32(y + dy))
        for _ in range(AGAIN):
            du, dv, _ = places(cv2.remap(g, xx + u, yy + v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
            u, v = u + du, v + dv
        flat = cv2.remap(g, xx + u, yy + v, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
        mx, my = (gx + grow(u), gy + grow(v)) if scale > 1 else (xx + u, yy + v)
        inside = np.float32((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1))
        if raw:
            num = cv2.remap(a * mask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(H, W, 3)
            den = cv2.remap(mask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(H, W, 3)
        else:
            num = cv2.remap(a, mx, my, how, borderMode=cv2.BORDER_REFLECT_101).reshape(H, W, planes)
            den = None
        Y = FT.rfft2((flat - flat.mean()) * win)
        Z = np.abs(FT.rfft2((g - g.mean()) * win)) ** 2
        P = FT.rfft2(small._cut(flat)) * small.R.conj() / np.clip(lit(flat) / bright, .2, 5.)[:, None, None]      # 雲で明るさが変わった分は、空気の揺れと数えない
        return num, den, inside, Y, around(Z), float(np.median(Z[calm] / tame[calm])) / LOG2, tiles(P.real), tiles(P.imag), float(np.sqrt(np.mean((u - u.mean()) ** 2 + (v - v.mean()) ** 2))), like
    half = 2                                                             # 半分ずつ別に重ねた 2 枚の一致から、本物の細かさを確かめる
    num, den = np.zeros((half, H, W, colours)), np.zeros((half, H, W, colours), np.float32)
    Y1, Y2, total, floor, real, real2, imag, imag2, warp = 0, 0, 0, 0, 0, 0, 0, 0, []
    done = 0
    for _, (a, b, k, Y, Z, n, p, q, d, like) in each(straight, use):
        num[done % half] += a * k[..., None]
        den[done % half] += (k[..., None] if b is None else b * k[..., None])
        Y1, Y2, total, floor = Y1 + Y, Y2 + np.abs(Y) ** 2, total + Z, floor + n
        real, real2, imag, imag2 = real + p, real2 + p ** 2, imag + q, imag2 + q ** 2
        warp.append(d)
        done += 1
    N = done
    a, b = (np.float32((num[q] / np.maximum(den[q], 1e-6)).mean(2)) for q in range(2))
    bad = den.min((0, 3)) < 1e-3
    a[bad], b[bad] = 0, 0
    fine = _alike(a, b, scale, per)
    if scale > 1 and guess:                                              # 限界を教わっていない時は、2 枚が一致した所まで
        more = np.flatnonzero(fine > .3)
        cut = float(np.clip(more[-1] / per * 1.15 if len(more) else .5, .5, .5 * scale))
    past = np.flatnonzero((fine < 2 * AGREE / (1 + AGREE)) & (np.arange(len(fine)) > 2))
    agreed = float(min(past[0] / per if len(past) else cut, cut)) / cut
    gap = np.float32((num[0] / np.maximum(den[0], 1e-6) - num[1] / np.maximum(den[1], 1e-6)) / 2)       # 重ねた絵の、本物の雑音の見本
    gap[bad] = 0
    num, den = num.sum(0, keepdims=True), den.sum(0, keepdims=True)
    num, den = num[0], den[0]
    lost = den < max(1e-3, .05 * float(den.max()))
    plain = np.float32(num / np.maximum(den, 1e-6))
    del num, den
    if lost.any():                                                       # ほとんど写らなかった端は、近くの色で埋める
        plain = np.stack([_filled(plain[..., c], lost[..., c]) for c in range(colours)], 2)
    # 3. 残ったぼけを読む
    f = np.arange(72) / per
    floor /= N
    floor = floor * around(tame)
    total = total / N - floor
    pair = around((np.abs(Y1) ** 2 - Y2) / (N * (N - 1)))
    noise = {"one": floor, "mean": np.maximum(around(Y2) / N - pair, 1e-12) / N}
    sf = np.arange(36) / (per / 2)
    mean2 = ((real / N) ** 2).sum(0)
    vary = np.sqrt(even * np.maximum((real2 / N - (real / N) ** 2 - imag2 / N + (imag / N) ** 2).sum(0) / np.maximum(mean2, 1e-12), 0))
    ok = (sf > .03) & (sf < .5 * cut) & (sf < .45)
    got = _read(f, pair, total, noise, count, (sf[ok], vary[ok]), cut)
    # 4. 戻す
    power = np.maximum(pair, 0)
    trust = power / (power + noise["mean"])
    if scale > 1:                                                        # 1 コマの画素では写しきれない細かさまで
        f = np.arange(len(fine)) / per
        trust = fine
    trust[0] = 1
    trust = np.where(f < cut, trust, 0)
    if got is None:
        rough, shake, back = 0., 0., np.ones_like(f)
    else:
        rough, shake = got
        back = np.interp(f / cut, FINE, IDEAL) / np.maximum(_table(rough, "M", f / cut) * np.exp(-2 * np.pi ** 2 * shake ** 2 * f ** 2), 1e-4)
    past = np.flatnonzero((trust < .5) & (f > .02))
    reach = float(min(f[past[0]] if len(past) else cut, cut))
    off = []
    if colours == 3:
        plain, off = _one_place(plain)
    if strength > 0:
        read = float(scale) if raw or scale > 1 else 0.
        if got is not None:
            back = back ** _rim(plain, gap, f / scale, f / cut, back, trust, read, scale / cut)
        shown = _finish(plain, gap, f / scale, f / cut, back ** strength, trust, read, lens, scale / cut)
    else:
        shown = plain.copy()
    off_map = _again(shown, plain, gap, f / scale, f / cut, back ** strength, trust, read, lens if strength > 0 else 0., scale / cut) if strength > 0 else None
    a = load(top)
    return Moon(shown, plain, a, N, many, rough, shake, reach / cut, float(np.median(warp)), agreed, [int(i) for i in np.setdiff1d(np.arange(many), good)], off_map, top, off), dict(plain=plain, gap=gap, u=f / cut, read=float(scale) if raw or scale > 1 else 0., f=f, sf=sf, vary=vary, pair=pair, total=total, noise=noise, count=count, back=back, trust=trust)


def _alike(a: np.ndarray, b: np.ndarray, scale: int, per: int) -> np.ndarray:
    """別々に重ねた 2 枚の一致から、細かさごとの、本物の割合（両方を足した絵での）"""
    w, ring = _window(*a.shape), _ring(*a.shape) * scale
    r = np.minimum((ring * per + .5).astype(int), int(.71 * scale * per))
    A, B = (FT.rfft2((q - q.mean()) * w) for q in (a, b))
    total = lambda v: np.bincount(r.ravel(), v.ravel())                  # noqa: E731
    c = np.maximum(total((A * B.conj()).real), 0) / np.maximum(np.sqrt(total(np.abs(A) ** 2) * total(np.abs(B) ** 2)), 1e-12)
    c = cv2.blur(np.float32(c)[:, None], (1, 5))[:, 0]
    return np.float64(2 * c / (1 + c))


def _filled(a: np.ndarray, lost: np.ndarray) -> np.ndarray:
    have = np.float32(~lost)
    out, a = a.copy(), np.where(lost, 0, a)
    for sd in (2., 6., 20., 80.):
        w = cv2.GaussianBlur(have, (0, 0), sd)
        fill = cv2.GaussianBlur(a, (0, 0), sd) / np.maximum(w, 1e-9)
        k = lost & (w > .02)
        out[k] = fill[k]
        lost = lost & ~k
    out[lost] = float(a.sum() / max(have.sum(), 1))
    return out
