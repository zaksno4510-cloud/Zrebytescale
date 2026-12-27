"""望遠鏡の写真の重ね：同じ空を写した何枚〜何百枚から、暗い星と、1 枚には写りきらない細かさを取り戻す。何も描き足さない。

  1. 読む       1 枚ずつ、空の明るさ・雑音・星の場所と明るさ・空のぼけ（Moffat の形）を読む
  2. 合わせる   星の並びから、どの写真が、基準の写真からどれだけずれ・回っているかを、画素より細かく測る。うす雲の濃さは、星の明るさから
  3. 解く       「ずらして、ぼかして、画素に区切ると、どの写真にもなる」空を、最小二乗で解く。波に分けると、k 倍の細かさでも、
                波ごとに k² 個の数の小さな連立方程式になるので、写真は 1 枚ずつ読んで足すだけでよい（何百枚でもメモリは増えない）
  4. 除く       解いた空と食い違う画素（宇宙線・人工衛星・熱い画素）は使わず、もう一度解く
  5. 仕上げる   決まった太さの、まん丸のぼけ（ガウス形）で見た空にして出す。写真で決まらない細かさは出さない

どの写真もそのままの数値に足し算と掛け算をするだけなので、明るさは元の写真と比べられ、写っていない星は作られない。
考え方の元：Tsai & Huang 1984（波ごとの連立）、Zackay & Ofek 2017（ぼけの違う写真の、いちばん良い足し方）。式から書いた物で、他のコードは使っていない。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import fft as FT
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import gamma, kv

CORE, EDGE = 192, 32     # px：一度に解く場所の大きさと、まわりの余白
FIND = 5.                # 雑音の何倍から、星とみなすか
MANY = 200               # 合わせるのに使う星の、いちばん多い数
FLOOR = 2e-5             # 解く時の下じき（写真が何も言わない波を 0 に寄せる強さ。いちばん良く写る波に対する割合）
KEEP = .55               # 仕上げの細さ：点の見つけやすさが、いちばん良い時のこの割合を下回らない、いちばん細いぼけにする
BEND = .03               # px：場所の中でのずれの違いがこれより大きければ、写真を回して揃えてから使う
THIN = .95               # px：星の太さがこれより細い写真は、写りきらない細かさを決めようとしない（星は形で引いて戻し、残りはなめらかに解く）
CALM = .3                # そのなめらかさの強さ
SLIM = 2.                # px：星の太さがこれより細い写真は、画素が粗くて、回して揃えると細かさが壊れる
TAIL = 2.                # ぼけの裾の形を、ほかの写真での値に近づける強さ
WRONG = .3               # 同じ所で、この割合より多くの写真を捨てたら、見当の方を疑う
FINE = 2                 # 星の形の、式からの食い違いを読む細かさ（1 px をいくつに分けるか）
REACH = 20               # px：星の形の食い違いを読む、いちばん遠い所
DIP = .6                 # 途中だけ消えている細かさは、写っている強さのこの倍までしか使わない
OVER = 6                 # 星の形の表の細かさ（1 px をいくつに分けるか）
LEAN = 3.                # 空の明るさの差を、写真ごとの傾きや、カメラのむらのせいにする、しにくさ
HOLD = .1                # むらを 0 に寄せる強さ
LEAST = .3                # 振り切れた星の明るさ：穴のすぐ外の画素が言う明るさの、低い方からこの割合の所
DENT = .03                # 明るい星のすぐ脇の、引きすぎのへこみとみなす、いちばん深い所（星のまん中に対する割合）
MIDDLE = 9               # はじめの見当に使う写真の数


class SkyError(ValueError):
    pass


# ---- 1 枚を読む

def moffat(fy, fx, shape) -> np.ndarray:
    """空のぼけが、細かさ (fy, fx)（1 px あたりの波の数）をどれだけ通すか。shape：(太さ, 裾, 細長さ, 向き)"""
    fwhm, beta, ratio, turn = shape
    a = fwhm / 2 / np.sqrt(2 ** (1 / beta) - 1)
    c, s = np.cos(turn), np.sin(turn)
    z = 2 * np.pi * a * np.sqrt((fx * c + fy * s) ** 2 * ratio + (fy * c - fx * s) ** 2 / ratio)
    t = max(float(z.max()), 1e-3) * np.linspace(0, 1, 1500) ** 2         # 0 の近くほど曲がっているので、細かく
    with np.errstate(invalid="ignore", over="ignore"):
        v = 2 * (t / 2) ** (beta - 1) * kv(beta - 1, t) / gamma(beta - 1)
    v[0] = 1.
    return np.interp(z, t, np.nan_to_num(v))


def _mesh(a: np.ndarray, n: int = 48) -> np.ndarray:
    """空の明るさ：区画ごとに、明るい物を除いた真ん中の値（粗い地図）"""
    h, w = a.shape
    gy, gx = max(1, round(h / n)), max(1, round(w / n))
    out = np.zeros((gy, gx), np.float32)
    for i, r in enumerate(np.array_split(np.arange(h), gy)):
        for j, c in enumerate(np.array_split(np.arange(w), gx)):
            v = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
            v = v[np.isfinite(v)]
            for _ in range(4):
                if v.size < 20:
                    break
                m = np.median(v)
                d = 1.4826 * np.median(np.abs(v - m)) + 1e-9
                v = v[(v < m + 2.5 * d) & (v > m - 4 * d)]
            out[i, j] = np.median(v) if v.size else np.nan
    if np.isnan(out).any():
        out = np.where(np.isnan(out), np.nanmedian(out) if np.isfinite(out).any() else 0, out)
    return cv2.medianBlur(out, 3) if min(out.shape) >= 3 else out


def _wide(mesh: np.ndarray, shape: tuple) -> np.ndarray:
    return cv2.resize(mesh, shape[::-1], interpolation=cv2.INTER_LINEAR)


def _seen(a: np.ndarray) -> np.ndarray:
    """写った画素だけ（振り切れた画素 +inf も、写っていない画素と同じ NaN にする）"""
    return np.where(np.isfinite(a), a, np.nan).astype(np.float32)


def noise_of(a: np.ndarray) -> float:
    """暗い空での、1 画素の雑音（標準偏差）"""
    k = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6
    a = np.nan_to_num(np.float32(a), nan=float(np.nanmedian(a)))
    d, soft = cv2.filter2D(a, cv2.CV_32F, k)[1:-1, 1:-1], cv2.GaussianBlur(a, (0, 0), 4.)[1:-1, 1:-1]
    dark = soft <= np.median(soft)                                       # 画素そのものの明るさで選ぶと、小さく出る：まわりの明るさで選ぶ
    v = d[dark] if dark.sum() > 100 else d.ravel()
    return float(max(1.4826 * np.median(np.abs(v - np.median(v))), 1e-6 * (abs(float(np.nanmedian(a))) + 1)))


@dataclass
class Seen:
    """1 枚から読んだこと"""
    mesh: np.ndarray                 # 空の明るさの粗い地図
    noise: float
    stars: np.ndarray                # (x, y, 明るさ, 明るさの誤差)
    shape: tuple                     # ぼけ：(太さ, 裾, 細長さ, 向き)
    move: np.ndarray | None = None   # (2, 3)：基準の場所 → この写真の場所
    clear: float = 1.                # 基準の写真に比べた、星の明るさ（うす雲・露出）
    tilt: tuple = (0., 0., 0.)       # 基準の空との、明るさの差（平らな面）
    flat: np.ndarray | None = None   # カメラのむら（どの写真でも、いつも同じ場所の明るさの差。粗い地図）
    off: float = np.nan              # px：星の場所の、合わせた後の残り
    why: str = ""                    # 使わなかった時の理由
    bend: np.ndarray | None = None   # (10, 2)：レンズのゆがみ。基準の場所での 3 次の式で、move に足すずれ
    base: np.ndarray | None = None   # bend の式の原点（基準の座標での、この写真のまん中 − 基準の写真のまん中。省くと 0）
    real: np.ndarray | None = None   # (6, n, n)：ほんとうの星の形の、shape からの食い違い（1/FINE px ごと）。画面の場所での変わり方は _field の 6 項
    sums: tuple | None = None        # real を、ほかの写真とまとめて解くための数（_real）
    over: np.ndarray | None = None   # まん中が振り切れた星（場所と明るさは、振り切れていない裾から読んだ物。合わせには使わない）
    miss: np.ndarray | None = None   # 星ごとの、1 つの星の形との食い違い（星の強さに対する割合。重なった 2 つの星では大きい）
    whole: float = 1.                # 食い違いまで入れた光の量（stars にはもう掛けてある）
    box: float = 1.                  # 光を受ける四角の大きさ（画素の間隔が 1。1 色だけを抜き出した写真では .5）


def lonely(a: np.ndarray, bg: np.ndarray, noise: float) -> np.ndarray:
    """となりに光がこぼれていない画素（宇宙線・熱い画素）。星は、ぼけているので、となりも明るい"""
    e = np.nan_to_num(a - bg)
    side = np.float32([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / 4
    near = cv2.filter2D(e, cv2.CV_32F, side)
    return (e > 6 * noise) & (e > 6 * np.maximum(near, 0) + 5 * noise)


def scars(grey, many: int, some: int = 16) -> np.ndarray | None:
    """カメラの傷：星はぼけているので、1 画素だけが光ることはない。同じ画素だけが、多くの写真で光っていれば、傷とみなす"""
    which = np.unique(np.rint(np.linspace(0, many - 1, min(many, some))).astype(int))
    if len(which) < 3:
        return None
    count = 0
    for i in which:
        a = _seen(grey(i))
        count = count + np.float32(lonely(a, cv2.medianBlur(np.nan_to_num(a), 5), noise_of(a)))
    hot = count >= max(3, .6 * len(which))
    return hot if hot.any() and hot.mean() < .05 else None


def _spots(a: np.ndarray, noise: float, width: float = 1.2, level: float = FIND) -> np.ndarray:
    """明るい点の候補 (x, y, 明るさの目安)。明るい順"""
    s = cv2.GaussianBlur(a, (0, 0), width)
    top = (s == maximum_filter(s, 5)) & (s > level * noise / (2 * np.sqrt(np.pi) * width))
    y, x = np.nonzero(top)
    ok = (x > 3) & (y > 3) & (x < a.shape[1] - 4) & (y < a.shape[0] - 4)
    y, x = y[ok], x[ok]
    q = np.argsort(-s[y, x], kind="stable")
    return np.column_stack([x[q], y[q], s[y[q], x[q]] * 4 * np.pi * width ** 2]).astype(np.float64)


SIX = np.linalg.inv(np.vander(np.arange(-2., 4.), 6, increasing=True))


def _between(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """並び -2…3 の 6 点から、t（0〜1）の所の値と傾きを作る重み（6 点を通る 5 次の式）"""
    up = np.vander(t, 6, increasing=True)
    return up @ SIX, np.column_stack([np.zeros(len(t)), up[:, :5] * np.arange(1, 6)]) @ SIX


class _Stamp:
    """星のまわりの小さな切り抜きに、ぼけた点を当てはめる"""

    def __init__(self, a: np.ndarray, at: np.ndarray, half: int, bad: np.ndarray, noise: float, box: float = 1.):
        self.box, self.half, n = box, half, 2 * half + 1
        self.zero = np.rint(at[:, :2]).astype(int)
        iy, ix = np.arange(-half, half + 1)[:, None], np.arange(-half, half + 1)[None]
        y, x = self.zero[:, 1, None, None] + iy, self.zero[:, 0, None, None] + ix
        inside = (y >= 0) & (x >= 0) & (y < a.shape[0]) & (x < a.shape[1])
        y, x = np.clip(y, 0, a.shape[0] - 1), np.clip(x, 0, a.shape[1] - 1)
        self.v, self.w = np.nan_to_num(a[y, x]).astype(np.float64), (inside & ~bad[y, x] & np.isfinite(a[y, x])).astype(np.float64)
        self.p = at[:, :2] - self.zero
        self.N, self.noise, self.near, self.known = FT.next_fast_len(2 * n), noise, np.hypot(iy, ix), None
        self.real = None                                                 # 式からの食い違い（まん中の値。1/FINE px ごと）

    def table(self, shape) -> np.ndarray:
        """明るさ 1 の星を、画素の 1/OVER の細かさで、まん中からのずれごとに並べた表（端はつながる）。粗い画素でも正しいよう、画素より細かい波まで入れる"""
        if self.known is None or self.known[0] != shape:
            N, many = self.N, 3 * self.N // 2                            # 1 px あたり 1.5 回までの波
            fy, fx = np.arange(-many, many + 1) / N, np.arange(many + 1) / N
            h = np.zeros((N * OVER, N * OVER // 2 + 1))
            h[np.arange(-many, many + 1), :many + 1] = moffat(fy[:, None], fx[None], shape) * np.sinc(fy * self.box)[:, None] * np.sinc(fx * self.box)
            T = FT.irfft2(h, (N * OVER, N * OVER)) * OVER ** 2
            if self.real is not None:
                T += self.sheet(self.real)
            self.known = shape, T
        return self.known[1]

    def sheet(self, real: np.ndarray) -> np.ndarray:
        """星の形の食い違い（1/FINE px ごと）を、表と同じ並びに"""
        T, a, c = np.zeros((self.N * OVER,) * 2), self.N // 2 - 1, (len(real) - 1) / 2
        n = np.float64([[FINE / OVER, 0, c - a * FINE], [0, FINE / OVER, c - a * FINE]])
        q = np.arange(-a * OVER, a * OVER + 1)
        T[q[:, None], q[None]] = cv2.warpAffine(np.float32(real), n, (2 * a * OVER + 1,) * 2, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        return T

    def model(self, shape, p):
        """明るさ 1 の星の切り抜きと、横・縦に動かした時の変わり方"""
        T, q = self.table(shape), np.arange(-self.half, self.half + 1) * OVER
        low = np.floor(-p * OVER)
        (wx, vx), (wy, vy) = (_between(-p[:, i] * OVER - low[:, i]) for i in (0, 1))
        around = np.arange(-2, 4)[None, :, None] + q
        x, y = (np.mod(low[:, i, None, None].astype(int) + around, len(T)) for i in (0, 1))
        v = T[y[:, :, :, None, None], x[:, None, None]]                  # (星, 6, 縦, 6, 横)
        a, b = np.einsum("samcn,sc->samn", v, wx, optimize=True), np.einsum("samcn,sc->samn", v, vx, optimize=True)
        return np.einsum("samn,sa->smn", a, wy), np.einsum("samn,sa->smn", b, -OVER * wy), np.einsum("samn,sa->smn", a, -OVER * vy)

    def fit(self, shape, turns: int = 4, bright: float = .0):
        """(明るさ, 誤差, 残り)。場所 self.p も詰める。bright：明るい所ほど、ぼけの形の違いの分だけ重みを下げる"""
        for turn in range(turns):
            m, dx, dy = self.model(shape, self.p)
            if turn == 0:
                self.f = np.maximum((self.w * m * self.v).sum((1, 2)) / np.maximum((self.w * m * m).sum((1, 2)), 1e-12), 1e-9)
                self.b = np.zeros(len(self.f))
            var = self.noise ** 2 + (bright * np.maximum(self.f, 0)[:, None, None] * m) ** 2
            w = self.w / var
            r = self.v - self.f[:, None, None] * m - self.b[:, None, None]
            J = np.stack([m, self.f[:, None, None] * dx, self.f[:, None, None] * dy, np.ones_like(m)], 1).reshape(len(m), 4, -1)
            Jw = J * w.reshape(len(m), 1, -1)
            H = Jw @ J.swapaxes(1, 2)
            H = H + np.eye(4)[None] * (1e-9 * np.trace(H, axis1=1, axis2=2)[:, None, None] + 1e-30)
            step = np.linalg.solve(H, Jw @ r.reshape(len(m), -1, 1))[..., 0]
            self.f, self.b = self.f + step[:, 0], self.b + step[:, 3]
            self.p = np.clip(self.p + np.clip(step[:, 1:3], -.7, .7), -2., 2.)
        m = self.model(shape, self.p)[0]
        r = (self.v - self.f[:, None, None] * m - self.b[:, None, None]) * self.w
        return self.f, np.sqrt(np.linalg.inv(H)[:, 0, 0]), r


def _width(st: _Stamp) -> np.ndarray:
    """星ごとの太さの目安：まん中の値に対する、まん中 5×5 の光の量"""
    c = st.half
    v = st.v - np.median(st.v.reshape(len(st.v), -1), axis=1)[:, None, None]
    core = v[:, c - 2:c + 3, c - 2:c + 3].sum((1, 2))
    peak = v[:, c - 1:c + 2, c - 1:c + 2].sum((1, 2))
    return core / np.maximum(peak, 1e-9)


def read(a: np.ndarray, guess: tuple | None = None, tail: float | None = None, box: float = 1., sure: np.ndarray | None = None) -> Seen:
    """1 枚（h, w）を読む。振り切れた画素は +inf で渡す。tail：ぼけの裾の形の、ほかの写真での値（大きくは外れないように読む）。
    sure：確かに星のある場所（明るい順）。ぼけは、ここだけから読む"""
    hot, a = np.isposinf(a), _seen(a)
    mesh = _mesh(a)
    bg, noise = _wide(mesh, a.shape), noise_of(a)
    bad = np.isnan(a)
    burnt = cv2.dilate(np.uint8(bad), np.ones((3, 3), np.uint8)) > 0
    odd = lonely(a, bg, noise)
    sharp = odd.copy()
    e = np.float32(np.where(bad | odd, 0, np.nan_to_num(a) - bg))
    most = int(np.clip(MANY * a.size / 1e6, MANY, 5 * MANY))             # 広い写真では、星を多く読む
    at = _spots(e, noise, 1.2, 6.)[:most * 3]
    if len(at) < 3:                                                      # 星がとても細い写真では、星を宇宙線と間違えることがある
        e, sharp = np.float32(np.where(bad, 0, np.nan_to_num(a) - bg)), np.zeros_like(odd)
        at = _spots(e, noise, .8, 8.)[:most * 3]
    if len(at) < 3:
        return Seen(mesh, noise, np.zeros((0, 4)), guess or (3., 3., 1., 0.), box=box, why="星が足りない")
    e = np.float32(np.nan_to_num(a) - bg)
    every = at
    if sure is not None:
        sure = sure[(sure > 1).all(1) & (sure[:, 0] < a.shape[1] - 2) & (sure[:, 1] < a.shape[0] - 2)]
        if len(sure) >= 3:
            at = sure
            mark = np.zeros(a.shape, np.uint8)                           # とても細い星は、宇宙線に見えることがある。確かな星の所は、傷とみなさない
            xy = np.rint(sure).astype(int)
            mark[xy[:, 1], xy[:, 0]] = 1
            sharp &= cv2.dilate(mark, np.ones((3, 3), np.uint8)) == 0
            lost = cKDTree(every[:, :2]).query(sure)[0] > 1.5            # 傷とみなして見落とした、確かな星も表に入れる
            if lost.any():
                every = np.vstack([every, np.column_stack([sure[lost], e[xy[lost, 1], xy[lost, 0]]])])
                every = every[np.argsort(-every[:, 2], kind="stable")]
    xy = np.rint(at[:, :2]).astype(int)
    fine = ~burnt[xy[:, 1], xy[:, 0]]
    d, _ = cKDTree(at[:, :2]).query(at[:, :2], 2)
    alone = fine & (d[:, 1] > 9)
    pick = np.flatnonzero(alone if alone.sum() >= 4 else fine)[:60]
    if len(pick) < 1:
        return Seen(mesh, noise, np.zeros((0, 4)), guess or (3., 3., 1., 0.), box=box, why="星がみな振り切れている")
    st = _Stamp(e, at[pick], 5, sharp | bad, noise, box)
    wide = _width(st)
    good = wide <= np.quantile(wide, .4) * 1.15                          # 銀河・重なった星は太い
    pick = pick[good][:24]
    shape = guess or (2.5, 3., 1., 0.)
    half = 7 if guess is None else int(np.clip(np.ceil(2.5 * guess[0]), 5, 24))
    for turn in range(3):
        st = _Stamp(e, at[pick], half, sharp | bad, noise, box)

        def rest(q):
            s = (np.exp(q[0]), 1.2 + np.exp(q[1]), np.exp(np.hypot(q[2], q[3])), np.arctan2(q[3], q[2]) / 2)
            st.p = base.copy()                                           # noqa: B023  （いつも同じ所から詰める。でないと、同じ形でも値が揺れて、答えへ進めない）
            f, _, r = st.fit(s, 2, .02)                                  # noqa: B023
            v = np.sqrt(st.noise ** 2 + (.02 * np.maximum(st.v, 0)) ** 2)            # noqa: B023
            r = np.tanh(r / v / 6).ravel() * 6
            return r if tail is None else np.append(r, np.sqrt(len(r)) * TAIL * (q[1] - np.log(max(tail - 1.2, .1))))
        base = st.p.copy()
        if turn == 0:                                                    # 太さが大きく外れた所から始めると、動けなくなる。いちばん合う太さから始める
            near = [(f, 3., 1., 0.) for f in np.geomspace(.6, 12, 11)] if guess is None else [(f * guess[0], *guess[1:]) for f in (.6, 1., 1.6)]
            shape = min(near, key=lambda v: float((rest([np.log(v[0]), np.log(max(v[1] - 1.2, .1)), np.log(v[2]) * np.cos(2 * v[3]), np.log(v[2]) * np.sin(2 * v[3])]) ** 2).sum()))
        st.fit(shape, 5, .02)
        base = st.p.copy()
        q0 = [np.log(shape[0]), np.log(max(shape[1] - 1.2, .1)), np.log(shape[2]) * np.cos(2 * shape[3]), np.log(shape[2]) * np.sin(2 * shape[3])]
        low, high = np.float64([np.log(.4), np.log(.2), -1, -1]), np.float64([np.log(20), np.log(12), 1, 1])
        q = least_squares(rest, np.clip(q0, low + 1e-3, high - 1e-3), diff_step=5e-3, max_nfev=12, ftol=1e-5, xtol=1e-4, bounds=(low, high)).x
        shape = (float(np.exp(q[0])), float(1.2 + np.exp(q[1])), float(np.exp(np.hypot(q[2], q[3]))), float(np.arctan2(q[3], q[2]) / 2))
        want = int(np.clip(np.ceil(2.5 * shape[0]), 5, 24))
        if want == half:
            break
        half = want
    xy = np.rint(every[:, :2]).astype(int)
    at = every[~burnt[xy[:, 1], xy[:, 0]]][:most]
    real, sums = _real(e, at, every, shape, sharp | bad, noise, box)
    st = _Stamp(e, at, max(3, min(half, int(np.ceil(1.3 * shape[0])) + 1)), sharp | bad, noise, box)
    st.real = real
    f, err, r = st.fit(shape, 6, .01)
    over = _over(e, hot, bad, shape, real, noise, box)
    xy = st.zero + st.p
    ok = (f > FIND * err) & (np.abs(st.p).max(1) < 1.9)
    if hot.any():                                                        # 振り切れた穴のふちは、星のように見えることがある
        away = cv2.distanceTransform(np.uint8(~hot), cv2.DIST_L2, 5)[tuple(np.clip(np.rint(xy).astype(int), 0, [a.shape[1] - 1, a.shape[0] - 1]).T[::-1])]
        ok &= away > max(1.5, shape[0])
    m = st.model(shape, st.p)[0] * f[:, None, None]
    var = noise ** 2 * (1 + .1 * np.maximum(m, 0) / noise)
    miss = np.sqrt(np.maximum((r * r - var * st.w).sum((1, 2)), 0) / np.maximum(((m * st.w) ** 2).sum((1, 2)), 1e-9))[ok]
    stars = np.column_stack([xy, f, err])[ok]
    way = np.argsort(-stars[:, 2], kind="stable")
    return Seen(mesh, noise, stars[way], shape, miss=miss[way], real=real, sums=sums, over=over, box=box)


def _over(e: np.ndarray, hot: np.ndarray, bad: np.ndarray, shape: tuple, real, noise: float, box: float) -> np.ndarray:
    """まん中が振り切れた星の、場所と明るさ。振り切れた画素は使わず、まわりの裾に形を当てはめる"""
    none = np.zeros((0, 4))
    if not hot.any():
        return none
    _, _, box_, at = cv2.connectedComponentsWithStats(np.uint8(hot), connectivity=8)
    wide = max(3., 2.5 * shape[0])
    at = at[1:][(box_[1:, 2] <= wide) & (box_[1:, 3] <= wide)][:300]     # それより広いのは、星ではなく、明るい星雲や月
    if not len(at):
        return none
    p, f, err = _brim(e, at, hot, bad, shape, real, noise, box)
    away = cv2.distanceTransform(np.uint8(~hot), cv2.DIST_L2, 5)
    fall = np.ones(len(at))                                              # 本当に星か：穴のふちから離れると、急に暗くなる（明るい星雲は、そうならない）
    h, w = e.shape
    for n, (x, y) in enumerate(np.rint(at).astype(int)):
        k = int(np.ceil(wide + 2 * shape[0] + 3))
        box = np.s_[max(y - k, 0):min(y + k + 1, h), max(x - k, 0):min(x + k + 1, w)]
        d, v = away[box], np.where(bad[box], np.nan, e[box])
        edge, out = v[(d > 0) & (d < 1.5)], v[(d > 2 * shape[0] + 1) & (d < 2 * shape[0] + 3)]
        if np.isfinite(edge).sum() >= 4 and np.isfinite(out).sum() >= 8:
            fall[n] = np.nanmedian(out) / max(float(np.nanmedian(edge)), 1e-9)
    ok = (f > 20 * err) & (np.abs(p - np.rint(at)).max(1) < 1.9) & (fall < .4)
    return np.column_stack([p, f, err])[ok]


def _brim(e: np.ndarray, at: np.ndarray, hot: np.ndarray, bad: np.ndarray, shape: tuple, real, noise: float, box: float) -> tuple:
    """振り切れた星の (場所, 明るさ, 誤差)。とても明るい星は、暗い星からは読めない淡いにじみまで写っているので、遠い裾に合わせると明るく見積もりすぎる。
    明るさは、穴のすぐ外の画素だけから、写っている光を超えないように決める"""
    st = _Stamp(e, at, int(np.clip(np.ceil(3 * shape[0]), 4, 24)), bad, noise, box)
    st.real = real
    f, err, _ = st.fit(shape, 10, .05)
    m = st.model(shape, st.p)[0]
    away = _Stamp(cv2.distanceTransform(np.uint8(~hot), cv2.DIST_L2, 5), at, st.half, bad, noise, box).v
    for n in range(len(at)):
        ring = (st.w[n] > 0) & (away[n] > 0) & (away[n] < 1.8) & (st.near < 4 * shape[0] + 3)
        if ring.sum() >= 4:
            f[n] = min(f[n], max(float(np.quantile((st.v[n] - st.b[n])[ring] / np.maximum(m[n][ring], 1e-9), LEAST)), 0.))
    return st.zero + st.p, f, err


def _plain(m: np.ndarray, shape: tuple, half: int) -> np.ndarray:
    """星の形の食い違いから、形ではない物を抜く：空の下駄（いちばん外の輪の値）と、星の場所のずれ（式の傾きと同じ形の分）"""
    k = len(m) // 2
    g = np.arange(-k, k + 1) / FINE
    far, z = np.hypot(g[:, None], g[None]), np.zeros((1, 2))
    st = _Stamp(np.zeros((9, 9)), np.array([[4., 4.]]), k // FINE, np.zeros((9, 9), bool), 1.)
    P = np.zeros((len(g),) * 2)
    for a in range(FINE):                                                # 式を 1/FINE px ごとに
        for b in range(FINE):
            v = st.model(shape, z - np.float64([[b, a]]) / FINE)[0][0]
            P[a::FINE, b::FINE] = v[:len(P[a::FINE]), :len(P[0, b::FINE])]
    m = m - np.median(m[(far > .8 * half) & (far <= half)])
    m = m * np.clip((half + .5 - far) / max(.15 * half, 1), 0, 1)
    gy, gx = np.gradient(P)
    for d in (gx, gy):
        m = m - d * (m * d).sum() / (d * d).sum()
    return m


def _real(e: np.ndarray, at: np.ndarray, every: np.ndarray, shape: tuple, bad: np.ndarray, noise: float, box: float) -> tuple:
    """ほんとうの星の形は、式どおりではない（ピントのずれ・レンズのくせ・鏡の支え）。明るい星に残った食い違いを、星のまん中からの場所ごとに
    平均して読む。星ごとに画素の区切りの場所が違うので、画素より細かく読める。返り値：この写真だけで読んだ形と、まとめて解くための数"""
    half, wide = int(np.clip(np.ceil(3 * shape[0]), 5, REACH)), REACH * FINE
    st = _Stamp(e, at, 3, bad, noise, box)
    f, err, _ = st.fit(shape, 4, .01)
    ok = (f > 25 * err) & (np.abs(st.p).max(1) < 1.5)
    if ok.sum() < 8:
        return None, None
    at = np.column_stack([(st.zero + st.p)[ok], f[ok]])
    st = _Stamp(e, at, half, bad, noise, box)
    n, g = np.arange(len(at))[:, None, None], np.arange(-half * FINE, half * FINE + 1) / FINE        # g：読む場所（星のまん中からの px）
    edge = np.clip((half + .5 - np.hypot(g[:, None], g[None])) / max(.15 * half, 1), 0, 1)
    pad = [((REACH - half) * FINE,) * 2] * 2                             # どの写真でも同じ大きさの絵にする
    away = every[:, None, :2] - at[None, :, :2]
    near = [(a, b) for a, b in np.argwhere((np.abs(away).max(2) < 1.5 * half) & (np.hypot(*np.moveaxis(away, 2, 0)) > 1.5)) if every[a, 2] > .003 * at[b, 2]]
    true = True
    for turn in range(3):                                                # 食い違いを入れると、星の場所と明るさも正しくなる。それで読み直す
        f, _, r = st.fit(shape, 4, .01)
        f = np.maximum(f, 1e-9)
        q = [np.rint(g[None] + st.p[:, i, None]) for i in (0, 1)]
        dx, dy = (np.exp(-.5 * ((q[i] - st.p[:, i, None] - g[None]) * 2 * FINE) ** 2) for i in (0, 1))
        ix, iy = (np.clip(v.astype(int) + half, 0, 2 * half) for v in q)
        v = r[n, iy[:, :, None], ix[:, None, :]] / f[:, None, None]
        u = st.w[n, iy[:, :, None], ix[:, None, :]] * dy[:, :, None] * dx[:, None, :] / ((noise / f) ** 2 + .01 ** 2 / (1 + shape[0]) ** 4)[:, None, None]
        for a, b in near:                                                # となりの星の近くの画素は使わない
            u[b] *= np.hypot(g[None] - away[a, b, 0], g[:, None] - away[a, b, 1]) > 1.2 * shape[0]
        first, m = u, np.zeros(v.shape[1:])
        for _ in range(4):
            m = (u * v).sum(0) / np.maximum(u.sum(0), 1e-12)
            off = np.abs(v - m)
            u = first * np.clip(1 - (off / (6 * 1.4826 * np.median(off, axis=0) + 1e-5)) ** 2, 0, 1) ** 2
        if turn == 0:                                                    # 半分の星で読んだ形が、残りの半分にも当てはまるか
            half_ = [(u[j::2] * v[j::2]).sum(0) / np.maximum(u[j::2].sum(0), 1e-12) for j in (0, 1)]
            before = (u * v * v).sum((1, 2))
            after = np.array([(u[j] * (v[j] - half_[1 - j % 2]) ** 2).sum() for j in range(len(v))])
            true = np.mean(after < before) >= .75 and np.median(after / np.maximum(before, 1e-12)) < .97
        if turn < 2:
            m = np.pad(m, pad)
            st.real = _plain(m if st.real is None else m + st.real, shape, half)
            st.known = None
    v = v + st.real[pad[0][0]:2 * wide + 1 - pad[0][0], pad[0][0]:2 * wide + 1 - pad[0][0]]
    X = _field(st.zero + st.p, e.shape)
    H, G = np.einsum("syx,sa,sb->yxab", u, X, X, optimize=True), np.einsum("syx,sa,syx->yxa", u, X, v, optimize=True)
    sums = [np.float32(np.pad(b * (edge.reshape(*edge.shape, *[1] * (b.ndim - 2)) > 0), pad + [(0, 0)] * (b.ndim - 2))) for b in (H, G, (u * v * v).sum(0), (u > .05 * first.max(0)).sum(0))]
    return st.real if true else None, tuple(sums)


def _field(p: np.ndarray, size) -> np.ndarray:
    """星の形の、画面の場所での変わり方：2 次の式（1, 横, 縦, 横², 横×縦, 縦²）。size：(縦, 横)"""
    q = 2 * (np.atleast_2d(p) - (np.float64(size[::-1]) - 1) / 2) / max(size)
    return np.column_stack([np.ones(len(q)), q, q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2])


def _share(seen: list[Seen]) -> None:
    """星の形の食い違いを、全部の写真の星から 1 度に解く。場所での変わり方はレンズのくせなので、どの写真でも同じとみなす。
    まん中の値は、写真ごと。確かでない所は、式のままに近づける"""
    have = [s for s in seen if s.sums is not None]
    if not have:
        return
    if np.mean([s.real is not None for s in have]) < .5:                 # 半分以上の写真で確かでなければ、どれにも使わない
        for s in have:
            s.real, s.sums = None, None
        return
    big = np.float64
    left, right, freedom, rest = 0., 0., 0., 0.
    for s in have:                                                       # 写真ごとの「まん中の値」を消した残りを足す
        H, G, yy, n = (big(v) for v in s.sums)
        top = np.maximum(H[..., 0, 0], 1e-9)
        left = left + H[..., 1:, 1:] - H[..., 1:, :1] * H[..., :1, 1:] / top[..., None, None]
        right = right + G[..., 1:] - H[..., 1:, 0] * (G[..., 0] / top)[..., None]
        rest, freedom = rest + yy - G[..., 0] ** 2 / top, freedom + np.maximum(n - 1, 0)
    size = np.trace(left, axis1=2, axis2=3)[..., None, None] / 5
    inv = np.linalg.inv(left + np.eye(5) * (1e-3 * size + 1e-9))
    B = np.einsum("yxab,yxb->yxa", inv, right)
    var = np.maximum(rest - (B * right).sum(-1), 0) / np.maximum(freedom - 5, 1)
    wide = float(np.median([s.shape[0] for s in have]))
    mean = lambda a: cv2.GaussianBlur(np.float32(a), (0, 0), .4 * wide * FINE)                       # noqa: E731

    def calm(v, err2):
        """雑音に埋もれた所を弱める"""
        sure = mean(v * v) / np.maximum(mean(err2), 1e-14)
        return v * np.clip((sure - 3) / 3, 0, 1) * np.clip(1 - 1 / np.maximum(sure, 1), 0, 1)
    slope = [calm(B[..., i], var * inv[..., i, i]) for i in range(5)]
    if min(float(np.median(s.sums[3][s.sums[3] > 0])) if (s.sums[3] > 0).any() else 0 for s in have) * len(have) < 60:
        slope = [np.zeros_like(slope[0])] * 5
    own = []
    for s in have:
        H, G, _, _ = s.sums
        top = np.maximum(big(H[..., 0, 0]), 1e-9)
        own.append(((G[..., 0] - sum(H[..., 0, i + 1] * slope[i] for i in range(5))) / top, var / top))
    w = sum(1 / (e + 1e-12) for _, e in own)
    middle = sum(v / (e + 1e-12) for v, e in own) / w
    base = calm(middle, 1 / w)
    for s, (v, e) in zip(have, own):
        half = int(np.clip(np.ceil(3 * s.shape[0]), 5, REACH))
        s.real, s.sums = np.stack([_plain(m, s.shape, half) if m.any() else m for m in (base + calm(v - middle, e), *slope)]), None
        s.whole = 1 + float(s.real[0].sum()) / FINE ** 2
        s.stars[:, 2:] *= s.whole
        s.over = None if s.over is None else s.over * [1, 1, s.whole, s.whole]


def _cubic(p: np.ndarray, size) -> np.ndarray:
    """場所の 3 次までの式の、10 個の項。size：(縦, 横)"""
    x, y = (2 * (p - (np.float64(size[::-1]) - 1) / 2) / max(size)).T
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3])


def _bend(p: np.ndarray, r: np.ndarray, w: np.ndarray, size) -> np.ndarray | None:
    """合わせた後に残ったずれ r の、なだらかな曲がり。読むのに使わなかった星でも残りが減る時だけ"""
    if len(p) < 40:
        return None
    A = _cubic(p, size)

    def fit(on):
        u = w[on]
        for _ in range(5):
            H = A[on].T @ (A[on] * u[:, None])
            c = np.linalg.solve(H + np.eye(10) * 1e-4 * np.trace(H), A[on].T @ (r[on] * u[:, None]))
            e = np.linalg.norm(r[on] - A[on] @ c, axis=1) * np.sqrt(w[on])
            u = w[on] / (1 + (e / (3 * np.median(e) + 1e-9)) ** 2) ** 2
        return c
    part = np.arange(len(p)) % 5
    left = np.concatenate([np.linalg.norm(r[part == i] - A[part == i] @ fit(part != i), axis=1) * np.sqrt(w[part == i]) for i in range(5)])
    before = np.concatenate([np.linalg.norm(r[part == i], axis=1) * np.sqrt(w[part == i]) for i in range(5)])
    return fit(np.ones(len(p), bool)) if np.median(left) < .85 * np.median(before) else None


def _curve(s: Seen, p: np.ndarray, size):
    """基準の座標の場所 p での、レンズのゆがみ（この写真の座標でのずれ）"""
    return 0. if s.bend is None else _cubic(p if s.base is None else p - s.base, size) @ s.bend


# ---- 合わせる

def _triangles(p: np.ndarray, most: int = 45) -> tuple[np.ndarray, np.ndarray]:
    """近くの星どうしの三角形：(形の 2 つの数, 頂点の番号。向かいの辺の短い順)"""
    p = p[:most]
    k = min(7, len(p))
    near = cKDTree(p).query(p, k)[1]
    three = {tuple(sorted((int(i), int(near[i, a]), int(near[i, b])))) for i in range(len(p)) for a in range(1, k) for b in range(a + 1, k)}
    t = np.array(sorted(q for q in three if len(set(q)) == 3), int).reshape(-1, 3)
    if not len(t):
        return np.zeros((0, 2)), t
    side = np.stack([np.linalg.norm(p[t[:, (i + 1) % 3]] - p[t[:, (i + 2) % 3]], axis=1) for i in range(3)], 1)
    q = np.argsort(side, 1)
    side, t = np.take_along_axis(side, q, 1), np.take_along_axis(t, q, 1)
    good = side[:, 0] > 4
    return side[good, :2] / side[good, 2:], t[good]


def _affine(p: np.ndarray, q: np.ndarray, w: np.ndarray, free: bool) -> np.ndarray:
    """p → q の動き。free：伸び縮みと歪みも（そうでなければ、ずれ・回り・大きさだけ）"""
    s = np.sqrt(w)
    if free:
        A = np.column_stack([p, np.ones(len(p))]) * s[:, None]
        return np.linalg.lstsq(A, q * s[:, None], rcond=None)[0].T
    x, y, o, i = p[:, 0], p[:, 1], np.zeros(len(p)), np.ones(len(p))
    A = np.vstack([np.column_stack([x, -y, i, o]), np.column_stack([y, x, o, i])]) * np.tile(s, 2)[:, None]
    a, b, c, d = np.linalg.lstsq(A, q.T.ravel() * np.tile(s, 2), rcond=None)[0]
    return np.float64([[a, -b, c], [b, a, d]])


def _pairs(p, q, M, far):
    d, j = cKDTree(q).query(p @ M[:, :2].T + M[:, 2])
    i = np.flatnonzero(d < far)
    if not len(i):
        return i, i
    _, once = np.unique(j[i][np.argsort(d[i], kind="stable")], return_index=True)             # 1 つの星は 1 度だけ
    i = i[np.argsort(d[i], kind="stable")][once]
    return i, j[i]


def _vote(p, q, reach=None):
    """星の並びの、いちばん多くが重なるずれ（回っていない時）"""
    d = (q[None, :60] - p[:60, None]).reshape(-1, 2)
    t = cKDTree(d)
    n = t.query_ball_point(d, 1.5, return_length=True)
    i = int(np.argmax(n))
    s = d[t.query_ball_point(d[i], 1.5)].mean(0)
    return np.column_stack([np.eye(2), s]), int(n[i])


def match(ref: np.ndarray, got: np.ndarray, wide: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """星の表どうしを合わせる：(基準 → 写真 の動き, 基準の星の番号, 写真の星の番号)。wide：星の太さ"""
    p, q = ref[:, :2], got[:, :2]
    if min(len(p), len(q)) < 1:
        return None
    tries = [_vote(p, q)[0]]
    if min(len(p), len(q)) >= 3:
        (a, ta), (b, tb) = _triangles(p), _triangles(q)
        if len(a) and len(b):
            d, j = cKDTree(b).query(a)
            good = np.flatnonzero(d < .012)[:4000]
            if len(good):
                u, v = p[ta[good]], q[tb[j[good]]]
                eu, ev = u[:, 1] - u[:, 0], v[:, 1] - v[:, 0]
                z = (ev[:, 0] + 1j * ev[:, 1]) / (eu[:, 0] + 1j * eu[:, 1])                    # 回りと大きさ
                keep = (np.abs(z) > .8) & (np.abs(z) < 1.25)
                z, cu, cv = z[keep], u[keep].mean(1), v[keep].mean(1)
                if len(z):
                    t = cKDTree(np.column_stack([z.real, z.imag]) * 100)
                    n = t.query_ball_point(t.data, 1., return_length=True)
                    for i in np.argsort(-n, kind="stable")[:40:8]:
                        a_, b_ = z[i].real, z[i].imag
                        L = np.float64([[a_, -b_], [b_, a_]])
                        shift = cv - cu @ L.T
                        s = cKDTree(shift)
                        k = int(np.argmax(s.query_ball_point(shift, 4., return_length=True)))
                        tries.append(np.column_stack([L, np.median(shift[s.query_ball_point(shift[k], 4.)], axis=0)]))
    best = None
    for M in tries:
        far = max(4., wide)
        for _ in range(6):
            i, j = _pairs(p, q, M, far)
            if len(i) < 3:
                break
            M = _affine(p[i], q[j], np.ones(len(i)), False)
            r = np.linalg.norm(p[i] @ M[:, :2].T + M[:, 2] - q[j], axis=1)
            far = float(np.clip(4 * np.median(r), .5, far))
        i, j = _pairs(p, q, M, far)
        if len(i) and (best is None or len(i) > len(best[1])):
            best = M, i, j
    if best is None:
        return None
    M, i, j = best
    c = got[j, 2] / ref[i, 2]                                            # 同じ星なら、明るさの比もそろう
    c = c / np.median(c)
    i, j = i[(c > .6) & (c < 1.67)], j[(c > .6) & (c < 1.67)]
    if len(i) < max(3 if len(p) * len(q) <= 60 else 4, .2 * min(len(p), len(q), 30)):
        return None
    return M, i, j


def _chain(seen: list[Seen], at: int) -> None:
    """基準と重ならない写真を、もう合っている写真を順にたどって合わせる（広い空）"""
    on, left = [n for n, s in enumerate(seen) if s.move is not None], [n for n, s in enumerate(seen) if s.move is None and len(s.stars) >= 3]
    fresh = on
    while left and fresh:
        added = []
        for n in left:
            s, best = seen[n], None
            for m in fresh:
                got = match(seen[m].stars, s.stars, max(seen[m].shape[0], s.shape[0]))
                if got is not None and (best is None or len(got[1]) > len(best[1])):
                    best = (*got, m)
                    if len(got[1]) >= .6 * min(len(s.stars), len(seen[m].stars)):
                        break
            if best is not None and len(best[1]) >= 5:
                s.move = (np.vstack([best[0], [0, 0, 1]]) @ np.vstack([seen[best[3]].move, [0, 0, 1]]))[:2]
                s.why = ""
                added.append(n)
        left, fresh = [n for n in left if n not in added], added


def _union(seen: list[Seen], at: int) -> tuple[np.ndarray, dict]:
    """全部の写真の星を、基準の座標の 1 つの表にまとめる：(表, 写真 → (表の番号, 写真の星の番号))"""
    base = seen[at].stars.copy()
    middle = [np.linalg.inv(s.move[:, :2]) @ (seen[at].stars[:, :2].mean(0) - s.move[:, 2]) if s.move is not None and len(s.stars) else None for s in seen]
    order = sorted((n for n, q in enumerate(middle) if q is not None), key=lambda n: float(np.linalg.norm(middle[n] - middle[at])))         # 基準に近い写真から
    for n in order:
        s = seen[n]
        got = s.stars.copy()
        got[:, :2] = (s.stars[:, :2] - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T
        i, j = _pairs(base[:, :2], got[:, :2], np.eye(2, 3), 1.5)
        c = float(np.median(got[j, 2] / base[i, 2])) if len(i) else 1.
        new = np.setdiff1d(np.arange(len(got)), j)
        if len(new):
            new = new[cKDTree(base[:, :2]).query(got[new, :2])[0] > 3.]
        got[:, 2:] /= c
        base = np.vstack([base, got[new]])
    return base, {n: _pairs(base[:, :2], seen[n].stars[:, :2], seen[n].move, 1.5) for n in order}


def together(seen: list[Seen], at: int, size: tuple, wide: bool = False) -> np.ndarray:
    """全部の写真を合わせる。返り値：基準の座標での、星の場所（何枚もの平均）と明るさ (x, y, 明るさ)。wide：基準と重ならない写真も、ほかの写真をたどって合わせる"""
    ref = seen[at]
    base = ref.stars.copy()
    links = {}
    for n, s in enumerate(seen):
        s.move, s.bend, s.base = None, None, None
        got = (np.eye(2, 3), np.arange(len(base)), np.arange(len(base))) if n == at else match(base, s.stars, max(ref.shape[0], s.shape[0])) if len(s.stars) else None
        if got is None:
            s.why = s.why or "星の並びが、基準の写真と合わない"
            continue
        links[n] = got[1:]
        s.move, s.why = got[0], ""
    if not wide:
        return _settle(seen, at, size, base, links, False)
    _chain(seen, at)
    for _ in range(2):                                                   # 合わせ直すと、同じ星がより確かに分かるので、表も作り直す
        out = _settle(seen, at, size, *_union(seen, at), True)
    return out


def _settle(seen: list[Seen], at: int, size: tuple, base: np.ndarray, links: dict, wide: bool) -> np.ndarray:
    mid = (np.float64(size[::-1]) - 1) / 2
    if wide:
        for n in links:
            s = seen[n]
            s.bend, s.base = None, np.linalg.inv(s.move[:, :2]) @ (mid - s.move[:, 2]) - mid
    where = base[:, :2].copy()
    light = base[:, 2].copy()
    for turn in range(3):                                                # 星の場所を何枚もで平均して、それに合わせ直す
        add, much, lit = np.zeros_like(where), np.zeros(len(where)), [[] for _ in where]
        for n, (i, j) in links.items():
            s = seen[n]
            q = s.stars[j]
            err = np.hypot(.45 * s.shape[0] * q[:, 3] / q[:, 2], .01)    # px：星の場所の見込みの誤差
            w = 1 / err ** 2
            free = len(i) >= 8
            M = s.move
            for _ in range(4):
                r = np.linalg.norm(where[i] @ M[:, :2].T + M[:, 2] - q[:, :2], axis=1)
                loose = 1.5 * np.median(r / err) + 1e-6
                M = _affine(where[i], q[:, :2], w / (1 + (r / err / (2 * loose)) ** 2) ** 2, free) if len(i) >= 3 else np.column_stack([np.eye(2), (q[:, :2] - where[i]).mean(0)])
            if n == at and turn < 2:
                M = np.eye(2, 3)
            s.move = M
            r = q[:, :2] - (where[i] @ M[:, :2].T + M[:, 2])
            s.bend = _bend(where[i] if s.base is None else where[i] - s.base, r, w, size) if turn else None
            curve = _curve(s, where[i], size)
            r = r - curve
            strong = q[:, 2] > 20 * q[:, 3]
            s.off = float(np.sqrt(np.median((r[strong if strong.any() else slice(None)] ** 2).sum(1)) / 1.386)) if len(r) else np.nan
            ratio = q[:, 2] / light[i]
            top = np.argsort(q[:, 3] / q[:, 2])[:40]
            s.clear = float(np.median(ratio[top]))
            back = (q[:, :2] - curve - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
            ok = np.linalg.norm(r, axis=1) < max(5 * s.off, .3)
            np.add.at(add, i[ok], back[ok] * w[ok, None])
            np.add.at(much, i[ok], w[ok])
            for a, b in zip(i[ok], (q[:, 2] / s.clear)[ok]):
                lit[a].append(b)
        got = much > 0
        where[got] = add[got] / much[got, None]
        light = np.array([np.median(v) if v else o for v, o in zip(lit, light)])
        c = seen[at].move                                                # 基準の写真の座標に戻す
        where = where @ c[:, :2].T + c[:, 2]
        if seen[at].bend is not None and not wide:                       # 基準の写真は、曲げない（ほかの写真の曲がりを、その分変える）
            A = _cubic(where, size)
            for s in seen:
                if s.move is not None and s is not seen[at]:
                    s.bend = (0. if s.bend is None else s.bend) - seen[at].bend @ s.move[:, :2].T
            where = where + A @ seen[at].bend
            seen[at].bend = None
        inv = np.linalg.inv(np.vstack([c, [0, 0, 1]]))
        for s in seen:
            if s.move is not None:
                s.move = (np.vstack([s.move, [0, 0, 1]]) @ inv)[:2]
        scale = seen[at].clear
        for s in seen:
            s.clear /= scale
        light *= scale
    return np.column_stack([where, light])


def level(seen: list[Seen], at: int, size: tuple) -> None:
    """空の明るさの差を、写真ごとに平らな面として読む（星雲などの広がった光は、どの写真にもあるので残る）。

    基準の 1 枚とだけ比べると、少ししか重ならない写真や、カメラ自身のむら（すみの暗さなど）のせいで、写真の端に明るさの段が残る。
    全部の写真の粗い地図が「同じ空 × うす雲 ＋ 写真ごとの面 ＋ カメラのむら（写真のいつも同じ場所）」になるように、まとめて解く。
    むらと空は、写真がよくずれていないと見分けられない。引いた方が、写真どうしの食い違いがはっきり減る時だけ、むらを引く"""
    use = [i for i, s in enumerate(seen) if s.move is not None]
    for s in seen:
        s.tilt, s.flat = (0., 0., 0.), None
    if len(use) < 2:
        return
    mine = [seen[i] for i in use]
    mid = np.float64([(size[1] - 1) / 2, (size[0] - 1) / 2])
    d = np.array([s.move[:, :2] @ mid + s.move[:, 2] for s in mine])
    d = d - mid
    (tilt, flat), uneven = _even(mine, size, False), False
    if len(use) >= 8 and d.std(0).max() > max(size) / max(mine[0].mesh.shape):         # 升 1 つより大きくずれている時だけ、試す
        J = np.column_stack([np.ones(len(d)), d / max(size)])
        rest = tilt[:, 1:] - J @ np.linalg.lstsq(J, tilt[:, 1:], rcond=None)[0]
        free, own = max(len(d) - 3, 1), ((tilt[:, 1:] - tilt[:, 1:].mean(0)) ** 2).sum()
        sign = (own - (rest ** 2).sum()) / 4 / max((rest ** 2).sum() / (2 * free), 1e-12)     # 写真の傾きが、向いている場所に比例して変わる＝すみほど暗いカメラ
        plain = _left(mine, tilt, flat, size)
        lean = float(np.clip(plain / max(np.sqrt((rest ** 2).sum() / (2 * free)), 1e-9), .02, LEAN))       # 写真ごとに勝手に変わる傾きの大きさに合わせる
        other = _even(mine, size, True, lean)
        now = _left(mine, *other, size)
        uneven = now < .94 * plain or sign > 8 and now < 1.05 * plain
        tilt, flat = other if uneven else (tilt, flat)
    p, _ = _grid(flat, size)
    J = np.column_stack([np.ones(len(p)), (p - mid) / max(size)])        # むらの中の平らな面は、空の傾きと見分けがつかない：むらから外して、写真ごとの面へ
    even = np.linalg.lstsq(J, flat.ravel(), rcond=None)[0]
    flat, tilt = flat - (J @ even).reshape(flat.shape), tilt + even
    clear = np.array([s.clear for s in mine])
    way = np.stack([c[1:] @ s.move[:, :2] for s, c in zip(mine, tilt)])  # 基準の座標での傾き
    keep = (way / clear[:, None]).mean(0)                                # どの写真にも同じだけある傾きは、空の側に残す（広い星雲を消さない）
    zero = tilt[:, 0] + ((tilt[:, 1:] / max(size)) * d).sum(1)           # 基準の写真のまん中が写っている所での、明るさの差
    zero = zero - clear * zero[use.index(at)] / clear[use.index(at)]     # 基準の写真の空の明るさは、そのまま残す
    for s, c, g in zip(mine, zero, way - clear[:, None] * keep):
        s.tilt = (float(c - g @ mid / max(size)), float(g[0]), float(g[1]))
        s.flat = np.float32(flat) if uneven else None


def _grid(mesh: np.ndarray, size: tuple) -> tuple[np.ndarray, np.ndarray]:
    """粗い地図の升のまん中の場所と、升の大きさ (x, y)"""
    gh, gw = mesh.shape
    y, x = np.meshgrid((np.arange(gh) + .5) * size[0] / gh - .5, (np.arange(gw) + .5) * size[1] / gw - .5, indexing="ij")
    return np.column_stack([x.ravel(), y.ravel()]), np.float64([size[1] / gw, size[0] / gh])


def _even(mine: list[Seen], size: tuple, uneven: bool, lean: float = LEAN) -> tuple[np.ndarray, np.ndarray]:
    """写真ごとの面（まん中での差, 横の傾き, 縦の傾き）と、カメラのむらを、まとめて解く"""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import splu
    p, cell = _grid(mine[0].mesh, size)
    c, n = len(mine), len(p)
    u = np.stack([(p - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T for s in mine]) / cell
    u -= u.min((0, 1))
    wide, high = np.floor(u.max((0, 1))).astype(int) + 2
    o = np.floor(u).astype(int)
    fx, fy = (u - o).reshape(-1, 2).T
    spot, sky = (o[..., 1] * wide + o[..., 0]).ravel(), wide * high
    clear, each = np.repeat([s.clear for s in mine], n), np.repeat(np.arange(c), n)
    far = np.tile((p - (np.float64(size[::-1]) - 1) / 2) / max(size), (c, 1))
    v = np.concatenate([s.mesh.ravel() - s.clear * np.median(mine[0].mesh) for s in mine])
    A = csr_matrix((np.concatenate([clear * (1 - fx) * (1 - fy), clear * fx * (1 - fy), clear * (1 - fx) * fy, clear * fx * fy, np.ones(c * n), *far.T, np.full(c * n, float(uneven))]),
                    (np.tile(np.arange(c * n), 8), np.concatenate([spot, spot + 1, spot + wide, spot + wide + 1, *(sky + 3 * each + z for z in range(3)), sky + 3 * c + np.tile(np.arange(n), c)]))),
                   (c * n, sky + 3 * c + n))
    held = np.concatenate([np.full(sky, 1e-3), np.tile([1e-3, lean, lean] if uneven else [1e-3] * 3, c), np.full(n, HOLD)])           # むらを解く時は、傾きと見分けのつかない形を、むらの方に
    A, w = A.tocsc(), np.ones(c * n)
    S, T = A[:, :sky], A[:, sky:] if uneven else A[:, sky:sky + 3 * c]
    more = held[sky:sky + T.shape[1]]
    for _ in range(5):                                                   # 空は格子なので、先に消せる。残るのは、写真の面とむらの、小さな連立だけ
        q = diags(w * w)
        St = (S.T @ q).tocsc()
        first = splu((St @ S + diags(held[:sky] ** 2)).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options={"SymmetricMode": True})
        cross, b, d = (St @ T).toarray(), St @ v, T.T @ q
        back = first.solve(cross)
        rest = np.linalg.solve((d @ T).toarray() + np.diag(more ** 2) - cross.T @ back, d @ v - back.T @ b)
        got = np.concatenate([first.solve(b - cross @ rest), rest, np.zeros(A.shape[1] - sky - len(rest))])
        r = np.abs(v - A @ got)
        w = 1 / np.sqrt(np.maximum(r / (1.5 * np.median(r) + 1e-9), 1))   # 星や人工衛星の残りに引っ張られないように
    return got[sky:sky + 3 * c].reshape(c, 3), got[sky + 3 * c:].reshape(mine[0].mesh.shape)


def _mean_sky(mine: list[Seen], tilt: np.ndarray, flat: np.ndarray, size: tuple) -> tuple[np.ndarray, np.ndarray]:
    """面とむらを引いて、ふつうに平均した粗い空（全部の写真の範囲）と、その左上の升のまん中の場所"""
    p, cell = _grid(mine[0].mesh, size)
    ends = np.concatenate([(np.float64([[0, 0], [size[1], 0], [0, size[0]], [size[1], size[0]]]) - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T for s in mine])
    low = p[0] + np.floor((ends.min(0) - p[0]) / cell) * cell
    wide, high = (np.ceil((ends.max(0) - low) / cell).astype(int) + 1)
    y, x = np.mgrid[:high, :wide]
    g, zero = np.column_stack([x.ravel(), y.ravel()]) * cell + low, np.median(mine[0].mesh)
    far, out, count = (p - (np.float64(size[::-1]) - 1) / 2) / max(size), np.zeros(len(g)), np.zeros(len(g))
    for s, c in zip(mine, tilt):
        q = g @ s.move[:, :2].T + s.move[:, 2]
        ok = ((q > 0) & (q < np.float64(size[::-1]) - 1)).all(1)
        z = s.mesh / s.clear - zero - (c[0] + far @ c[1:]).reshape(flat.shape) / s.clear - flat / s.clear
        out += ok * map_coordinates(z, [(q[:, 1] + .5) / cell[1] - .5, (q[:, 0] + .5) / cell[0] - .5], order=1, mode="nearest")
        count += ok
    return np.where(count >= 2, out / np.maximum(count, 1), np.nan).reshape(high, wide), low


def _left(mine: list[Seen], tilt: np.ndarray, flat: np.ndarray, size: tuple) -> float:
    """平均した空では説明できない、写真ごとの食い違いの大きさ"""
    p, cell = _grid(mine[0].mesh, size)
    far, out = (p - (np.float64(size[::-1]) - 1) / 2) / max(size), []
    sky, low = _mean_sky(mine, tilt, flat, size)
    for s, c in zip(mine, tilt):
        q = ((p - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T - low) / cell
        g = map_coordinates(sky, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=np.nan) * s.clear
        off = s.mesh.ravel() - c[0] - far @ c[1:] - flat.ravel() - g
        off = off[np.isfinite(off)]
        out.append(off - np.median(off) if len(off) else off)
    out = np.concatenate(out)
    return float(np.median(np.abs(out))) if len(out) else np.inf


def _hot(load, seen: list[Seen], use: list, guess: np.ndarray, common: float, size: tuple, corner: tuple = (0, 0)) -> np.ndarray | None:
    """空は動いても、いつも同じ画素だけが、空の見当（何枚もの真ん中の値）より光っている・暗いなら、カメラの傷"""
    c = np.float64([(size[1] - 1) / 2, (size[0] - 1) / 2, 1])
    if len(use) < 4 or np.ptp([seen[i].move @ c for i in use], axis=0).max() < 2 * max(1., common):
        return None
    count, seen_ = np.zeros(size, np.float32), np.zeros(size, np.float32)
    some = [use[int(q)] for q in np.unique(np.rint(np.linspace(0, len(use) - 1, min(len(use), 24))))]
    for i in some:
        s = seen[i]
        a = _evened(s, _seen(load(i)))
        M = _from(s.move, corner)
        g = cv2.warpAffine(guess, M, size[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan) * s.clear + _plane(s, *size, size, s.move)
        off = a - g
        ok = np.isfinite(off)
        odd = (common / max(s.shape[0], 1.)) ** 2
        g = np.nan_to_num(g)
        count += ok & (np.abs(np.nan_to_num(off)) > 5 * s.noise + (.3 + .5 * max(odd, 1.)) * _span(g) + abs(odd - 1) * np.maximum(g - np.median(g), 0))
        seen_ += ok
    hot = (count >= 3) & (count >= .6 * seen_)
    return hot if hot.any() and hot.mean() < .05 else None


# ---- 解く

class _Waves:
    """1 か所（n×m 画素）の、波ごとの連立方程式"""

    def __init__(self, n: int, m: int, k: int):
        self.n, self.m, self.k, self.A = n, m, k, k * k
        a = np.fft.fftfreq(k, 1 / k).astype(int)
        jy, jx = np.fft.fftfreq(n), np.fft.fftfreq(m)
        # 粗い波 j に折り返して重なる、細かい波（k² 個）
        self.iy = (np.arange(n)[None] + n * np.arange(k)[:, None])       # 細かい並びでの番号
        self.ix = (np.arange(m)[None] + m * np.arange(k)[:, None])
        fy, fx = np.fft.fftfreq(n * k) * k, np.fft.fftfreq(m * k) * k
        self.uy, self.ux = np.float32(fy[self.iy]), np.float32(fx[self.ix])
        self.pair = [(i, j) for i in range(k) for j in range(k)]
        self.edge_y, self.edge_x = np.abs(np.abs(self.uy) - k / 2) < 1e-6, np.abs(np.abs(self.ux) - k / 2) < 1e-6
        del a, jy, jx

    def split(self, fine: np.ndarray) -> np.ndarray:
        """細かい並び (nk, mk) → (k², n, m)"""
        return fine.reshape(self.k, self.n, self.k, self.m).transpose(0, 2, 1, 3).reshape(self.A, self.n, self.m)

    def join(self, parts: np.ndarray) -> np.ndarray:
        return parts.reshape(self.k, self.k, self.n, self.m).transpose(0, 2, 1, 3).reshape(self.n * self.k, self.m * self.k)

    def blur(self, shape, box: float = 1.) -> np.ndarray:
        fy, fx = np.fft.fftfreq(self.n * self.k) * self.k, np.fft.fftfreq(self.m * self.k) * self.k
        P = moffat(fy[:, None], fx[None], shape) * np.sinc(fy * box)[:, None] * np.sinc(fx * box)[None]
        P[np.abs(np.abs(fy) - self.k / 2) < 1e-6] = 0
        P[:, np.abs(np.abs(fx) - self.k / 2) < 1e-6] = 0
        return self.split(np.float32(P / self.A))

    def stamp(self, v: np.ndarray, J: np.ndarray) -> np.ndarray:
        """星の形の小さな絵 v（1/FINE px ごと）を、波で。J：この写真の向き → v の向き"""
        c = (len(v) - 1) / 2
        if np.abs(J - np.eye(2)).max() > 1e-4:
            v = cv2.warpAffine(np.float32(v), np.column_stack([J, [c, c] - J @ [c, c]]), v.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP) * abs(np.linalg.det(J))
        q = (np.arange(len(v)) - c) / FINE
        fy, fx = np.fft.fftfreq(self.n * self.k) * self.k, np.fft.fftfreq(self.m * self.k) * self.k
        ey, ex = (np.complex64(np.exp(-2j * np.pi * f[:, None] * q[None])) * np.float32(np.abs(f) < min(FINE, self.k) / 2 - 1e-6)[:, None] for f in (fy, fx))
        return self.split((ey @ np.float32(v) @ ex.T) / (FINE ** 2 * self.A))

    def move(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = .5 / self.k - .5
        return np.complex64(np.exp(-2j * np.pi * self.uy * (d[1] + r))), np.complex64(np.exp(-2j * np.pi * self.ux * (d[0] + r)))

    def road(self, P: np.ndarray, d: np.ndarray, clear: float) -> np.ndarray:
        ey, ex = self.move(d)
        return P * clear * np.stack([ey[i][:, None] * ex[j][None] for i, j in self.pair])


class _Sum:
    """写真を足しこむ入れ物。B：k²×k² の連立の左、C：右"""

    def __init__(self, w: _Waves):
        self.w = w
        self.low = [(a, b) for a in range(w.A) for b in range(a, w.A)]
        self.B = np.zeros((len(self.low), w.n, w.m), np.complex64)
        self.C = np.zeros((w.A, w.n, w.m), np.complex64)
        self.used = np.zeros((w.n, w.m), np.float32)
        self.lost = np.zeros((w.n, w.m), np.float32)
        self.many = 0

    def add(self, V: np.ndarray, y: np.ndarray, weight: float) -> None:
        Y = FT.fft2(y) * weight
        U = V.conj()
        self.C += U * Y[None]
        U *= weight
        for i, (a, b) in enumerate(self.low):
            self.B[i] += U[a] * V[b]
        self.many += 1

    def with_stars(self, known: np.ndarray, cx: int, cy: int, sky: np.ndarray) -> np.ndarray:
        """C に、写真から引いておいた星の分を戻し、広い空の明るさ sky (n, m) の分を引いた物（星を探すのに使う）。
        区画ごとに、重なる写真のぼけの太さが違っても、空の明るさの段が残らないように、写真と同じぼけに通してから引く"""
        w, k = self.w, self.w.k
        q = known[(np.abs(known[:, 0] - cx - w.m / 2) < w.m / 2) & (np.abs(known[:, 1] - cy - w.n / 2) < w.n / 2)] - [cx - .5 + .5 / k, cy - .5 + .5 / k, 0]
        X = -w.split(np.complex64(FT.fft2(cv2.resize(sky, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR))))
        if len(q):
            fy, fx = np.fft.fftfreq(w.n * k) * k, np.fft.fftfreq(w.m * k) * k
            X += w.split(np.complex64((np.exp(-2j * np.pi * fy[:, None] * q[None, :, 1]) * q[None, :, 2] * k * k) @ np.exp(-2j * np.pi * fx[:, None] * q[None, :, 0]).T))
        out = self.C.copy()
        for i, (a, b) in enumerate(self.low):
            out[a] += self.B[i] * X[b]
            if a != b:
                out[b] += self.B[i].conj() * X[a]
        return out

    def solve(self, calm: float = 0.) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(空の波, 波ごとの雑音の強さ, 波ごとに写真が言っている強さ)。calm：細かい波ほど、証拠がなければ 0 に寄せる強さ"""
        A, w = self.w.A, self.w
        full = np.zeros((w.n, w.m, A, A), np.complex64)
        for i, (a, b) in enumerate(self.low):
            full[..., a, b] = self.B[i]
            full[..., b, a] = self.B[i].conj()
        top = float(max(full[..., a, a].real.max() for a in range(A)))
        said = np.stack([full[..., a, a].real for a in range(A)])
        still = np.full((w.n, w.m, A), FLOOR * top + 1e-30)
        if calm:
            far = np.stack([np.hypot(w.uy[i][:, None], w.ux[j][None]) for i, j in w.pair], -1)
            still = still + calm * top * (far / .5) ** 4
        L = np.linalg.inv(np.complex128(full) + np.eye(A) * still[..., None])
        X = np.einsum("yxab,byx->ayx", L, self.C)
        noise = np.einsum("yxab,yxbc,yxca->ayx", L, full, L, optimize=True).real
        return np.complex64(X), np.float32(noise), said


def _round(w: _Waves, fwhm: float) -> np.ndarray:
    s = fwhm / 2.3548
    fy, fx = np.fft.fftfreq(w.n * w.k) * w.k, np.fft.fftfreq(w.m * w.k) * w.k
    return w.split(np.float32(np.exp(-2 * np.pi ** 2 * s * s * (fy[:, None] ** 2 + fx[None] ** 2))))


def _grain(w: _Waves, G: np.ndarray, noise: np.ndarray) -> float:
    """仕上げた絵の、1 点の雑音（標準偏差）"""
    return float(np.sqrt((np.float64(G) ** 2 * noise).sum() / (w.A ** 2 * w.n * w.m)))


def finest(w: _Waves, noise: np.ndarray, said: np.ndarray, keep: float = KEEP) -> float:
    """仕上げのぼけの太さ：点の見つけやすさを keep より落とさず、途中だけ消えた細かさを持ち上げなくて済む、いちばん細い物。
    ピントのずれた写真では、途中の細かさだけがほとんど写っていない。そこを無理に戻すと、ぼけのわずかな読み違いが、星のまわりの波や、無い星になる"""
    best = np.sqrt(float(said.sum()) * w.A ** 2 / (w.n * w.m))           # 点の明るさ 1 あたりの、いちばん良い「雑音の何倍」
    fy, fx = np.fft.fftfreq(w.n * w.k) * w.k, np.fft.fftfreq(w.m * w.k) * w.k
    far = np.int32(np.hypot(fy[:, None], fx[None]) * 50)                 # 細かさを .02 ごとに分けて、写っている強さの平均を見る
    seen = np.sqrt(np.bincount(far.ravel(), w.join(said).ravel()) / np.maximum(np.bincount(far.ravel()), 1))
    mid = (np.arange(len(seen)) + .5) / 50
    seen = np.maximum(seen / max(float(seen.max()), 1e-30), 1e-9)
    dip = seen < .8 * np.maximum.accumulate(seen[::-1])[::-1]            # もっと細かい所より弱い＝途中だけが消えている
    out, sizes = None, np.geomspace(12, 2.1 / w.k, 90)
    worth = [1 / (2 * np.pi * (f / 2.3548) ** 2) / max(_grain(w, _round(w, f), noise), 1e-30) for f in sizes]
    keep = min(keep, .97 * max(worth) / best)                            # どの太さでも keep に届かない写真では、いちばん良い所の近くまで
    for f, got in zip(sizes, worth):
        s = f / 2.3548
        G = np.exp(-2 * (np.pi * s * mid) ** 2)
        if got >= keep * best and ((G < .02) | (G <= DIP * seen) | ~dip).all():
            out = f
        elif out is not None:
            break
    return float(out or 3.)


def _held(w: _Waves, said: np.ndarray) -> np.ndarray:
    """波ごとの、解いた値をどれだけ使うか（1：そのまま）。もっと細かい所は写っているのに、途中だけが消えている波（ピントのずれ）では、
    ぼけのわずかな読み違いが何十倍にもなって、明るい星のまわりの波紋になる。そこだけを弱める"""
    fy, fx = np.fft.fftfreq(w.n * w.k) * w.k, np.fft.fftfreq(w.m * w.k) * w.k
    far = np.int32(np.hypot(fy[:, None], fx[None]) * 50)
    P = np.sqrt(np.maximum(w.join(said), 0))
    ring = np.sqrt(np.bincount(far.ravel(), (P * P).ravel()) / np.maximum(np.bincount(far.ravel()), 1))
    top = np.maximum.accumulate(ring[::-1])[::-1]
    if not (ring < .8 * top).any():
        return np.ones_like(said)
    return w.split(np.float32(np.clip((P / np.maximum(top[far], 1e-30) - .3) / .5, 0, 1)))


def _covers(seen: list[Seen], use: list, p: np.ndarray, size: tuple) -> np.ndarray:
    """基準の座標の場所 p が、何枚の写真の範囲に入っているか"""
    out = np.zeros(len(p))
    for i in use:
        q = p @ seen[i].move[:, :2].T + seen[i].move[:, 2]
        out += ((q > 0) & (q < np.float64(size[::-1]) - 1)).all(1)
    return out


def _known(seen: list[Seen], use: list, at: int, size: tuple | None = None) -> np.ndarray:
    """何枚もで測った、明るい星の場所と明るさ（基準の座標の x, y, 明るさ）"""
    def table(s):
        q = s.stars if s.over is None else np.vstack([s.stars, s.over])
        miss = np.zeros(len(q))
        if s.miss is not None and len(s.miss) == len(s.stars):
            miss[:len(s.miss)] = s.miss
        return np.column_stack([(q[:, :2] - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T, q[:, 2] / s.clear, miss, np.arange(len(q)) >= len(s.stars)])
    base, all_ = np.zeros((0, 5)), []
    for n in [at, *[n for n in use if n != at]]:                         # 1 枚で読めなかった星も、ほかの写真から
        got = table(seen[n])
        i, j = _pairs(base[:, :2], got[:, :2], np.eye(2, 3), 1.) if len(base) and len(got) else (np.zeros(0, int),) * 2
        for a, b in zip(i, j):
            all_[a].append(got[b])
        new = np.setdiff1d(np.arange(len(got)), j)
        if len(base) and len(new):
            new = new[cKDTree(base[:, :2]).query(got[new, :2])[0] > 1.]
        base = np.vstack([base, got[new]])
        all_ += [[v] for v in got[new]]
    many = np.full(len(base), len(use)) if size is None or not len(base) else _covers(seen, use, base[:, :2], size)
    out = np.array([_agreed(np.array(v)) for v, n in zip(all_, many) if len(v) >= max(1, .3 * n)]).reshape(-1, 4)
    if np.median([seen[i].shape[0] for i in use]) >= THIN and len(out):  # 形が 1 つの星に合わない物（重なった 2 つの星・銀河の芯）は、引かずに解く
        top = np.sort(out[:, 3])[:max(3, len(out) // 3)]
        out = out[out[:, 3] < max(.04, 3 * float(np.median(top)))]
    return out[:, :3]


def _agreed(v: np.ndarray) -> np.ndarray:
    """1 つの星の、何枚もの読み (x, y, 明るさ, 食い違い, 振り切れたか) をまとめる。振り切れていない写真があれば、明るさはそちらから"""
    out = np.median(v[:, :4], 0)
    clean = v[:, 4] == 0
    if not clean.all():
        out[2] = np.median(v[clean, 2]) if clean.sum() >= max(3, .2 * len(v)) else np.quantile(v[:, 2], LEAST)
        out[3] = np.median(v[clean, 3]) if clean.any() else 0.
    return out


def _lift(pic: np.ndarray, err: np.ndarray, known: np.ndarray, fwhm: float, k: int) -> None:
    """明るい星を引いた残りの、引きすぎのへこみを、まわりの空まで戻す（pic と err を書き換える）。

    星のすぐ脇が、まわりの空より暗いことは、本物ではまず無い。星の形の読み違いで説明のつく深さ（星のまん中の DENT 倍）までだけを戻すので、
    ほんとうに暗い所は残る。埋めるだけなので、星は増えない。戻した分は、誤差にも足す"""
    near, out = 2.5 * fwhm * k, 4 * fwhm * k
    q = int(np.ceil(out))
    for x, y, f in known:
        u, v = (x + .5) * k - .5, (y + .5) * k - .5
        x0, y0, x1, y1 = max(int(u) - q, 0), max(int(v) - q, 0), min(int(u) + q + 2, pic.shape[1]), min(int(v) + q + 2, pic.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        cut, doubt = pic[y0:y1, x0:x1], err[y0:y1, x0:x1]
        most = DENT * f / (1.133 * fwhm ** 2)
        if most < float(np.median(doubt)):
            continue
        dy, dx = np.arange(y0, y1)[:, None] - v, np.arange(x0, x1)[None] - u
        far = np.hypot(dy, dx)
        ring = (far > near) & (far < out)
        if ring.sum() < 20:
            continue
        J = np.stack(np.broadcast_arrays(np.ones_like(far), dx / out, dy / out), -1)
        R, v = J[ring], np.float64(cut[ring])                            # まわりの空：傾きのある面（星雲の中の星のため）。となりの星や暗い穴には引っ張られない
        c = np.float64([np.median(v), 0, 0])
        for _ in range(4):
            off = v - R @ c
            mid = np.median(off)
            wide = 1.5 * 1.4826 * np.median(np.abs(off - mid)) + 1e-9
            c = c + np.linalg.lstsq(R, np.clip(off, mid - wide, mid + wide), rcond=None)[0]
        up = np.clip(J @ c - doubt - cut, 0, most) * (far <= near)
        cut += np.float32(up)
        doubt[:] = np.hypot(doubt, up)


def _beams(pic: np.ndarray, known: np.ndarray, s: float, k: int) -> None:
    """引いておいた星を、仕上げの丸いぼけ（標準偏差 s px）で戻す"""
    r = int(np.ceil(5.5 * s * k))
    for x, y, f in known:
        u, v = (x + .5) * k - .5, (y + .5) * k - .5
        x0, y0, x1, y1 = max(int(u) - r, 0), max(int(v) - r, 0), min(int(u) + r + 2, pic.shape[1]), min(int(v) + r + 2, pic.shape[0])
        if x1 > x0 and y1 > y0:
            gx, gy = (np.exp(-.5 * ((np.arange(a, b) - c) / (s * k)) ** 2) for a, b, c in ((x0, x1, u), (y0, y1, v)))
            pic[y0:y1, x0:x1] += np.float32(f / (2 * np.pi * s * s) * gy[:, None] * gx[None])


# ---- 全体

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


def _span(a: np.ndarray) -> np.ndarray:
    one = np.ones((3, 3), np.uint8)
    return cv2.dilate(a, one) - cv2.erode(a, one)


def _plane(s: Seen, h: int, w: int, size: tuple, move: np.ndarray) -> np.ndarray:
    """この写真の座標での、空の明るさの差"""
    inv = np.linalg.inv(np.vstack([move, [0, 0, 1]]))
    y, x = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)[None]
    u, v = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2], inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
    return np.float32(s.tilt[0] + (s.tilt[1] * u + s.tilt[2] * v) / max(size))


def _from(M: np.ndarray, corner: tuple) -> np.ndarray:
    """基準の座標 → 写真 の動きを、左上が corner (y, x) の絵の座標 → 写真 の動きに直す"""
    return np.column_stack([M[:, :2], M[:, 2] + M[:, :2] @ np.float64(corner[::-1])])


def _evened(s: Seen, a: np.ndarray) -> np.ndarray:
    return a if s.flat is None else a - _wide(s.flat, a.shape)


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


# ---- 星の表

def catalogue(pic: np.ndarray, err: np.ndarray, score: np.ndarray, used: np.ndarray, faint: np.ndarray, fwhm: float, k: int, level_: float = FIND, cover: np.ndarray | None = None) -> np.ndarray:
    """(x, y, 明るさ, 明るさの誤差, 雑音の何倍, 形の合い具合)。x・y は基準の写真の座標（左上の画素の真ん中が 0, 0）"""
    n = _near(fwhm, k)
    flat = score
    edge = int(np.ceil(fwhm * k))                                        # 端と、写真の足りない所では、星を数えない
    if cover is not None:                                                # 広い空：写真の端で切れた星は、その写真には写っていないとみなす
        cover = cv2.erode(np.float32(cover), np.ones((2 * edge + 1,) * 2, np.uint8))
    safe = np.zeros(pic.shape, np.uint8)
    safe[edge:-edge, edge:-edge] = used[edge:-edge, edge:-edge] >= (.4 * np.median(used) if cover is None else np.maximum(.4 * cover, 2)[edge:-edge, edge:-edge])          # 1 枚しか写っていない所では、宇宙線と見分けられない
    flat = np.where(cv2.erode(cv2.medianBlur(safe, 5), np.ones((3, 3), np.uint8)) > 0, flat, 0)
    s = fwhm / 2.3548 * k
    found = np.zeros((0, 2))
    fit = np.zeros((0, 6))
    left = np.float32(pic)
    for turn in range(3):
        if turn == 0:
            size = max(3, int(np.ceil(.9 * fwhm * k)) | 1)
            y, x = np.nonzero((flat == maximum_filter(flat, size)) & (flat > level_))
        else:                                                            # 見つけた星を引いた残りから、すぐ隣の星と、暗い星を探す
            r = left - _soft(left, n)
            r = cv2.GaussianBlur(r, (0, 0), .5 * s)
            model = pic - left
            bar = 1.2 * level_ * err + .06 * cv2.dilate(np.float32(model), np.ones((int(2 * fwhm * k) | 1,) * 2, np.uint8))
            y, x = np.nonzero((r == maximum_filter(r, 3)) & (r > bar) & (flat > level_))
        if not len(x):
            break
        new = np.column_stack([x, y]).astype(float)
        if len(found):
            new = new[cKDTree(found).query(new)[0] > .45 * fwhm * k]
        if not len(new) and turn:
            break
        found = np.vstack([found, new])
        for _ in range(6):                                               # 弱すぎる物・遠くへ動いた物を捨てたら、残りを当てはめ直す（打ち消し合う組を残さない）
            fit = _joint(pic, found, s)
            y, x = np.clip(np.rint(fit[:, 1]).astype(int), 0, pic.shape[0] - 1), np.clip(np.rint(fit[:, 0]).astype(int), 0, pic.shape[1] - 1)
            good = (fit[:, 2] / k ** 2 > .8 * level_ * faint[y, x]) & (fit[:, 3] < 1.4 * s)
            if good.all():
                break
            found = found[good]
        fit = fit[good]
        found = fit[:, :2]
        if not len(found):
            break
        left = np.float32(pic - _paint(pic.shape, fit, s))
    if not len(fit):
        return np.zeros((0, 6))
    y, x = np.clip(np.rint(fit[:, 1]).astype(int), 0, pic.shape[0] - 1), np.clip(np.rint(fit[:, 0]).astype(int), 0, pic.shape[1] - 1)
    light, wrong = fit[:, 2] / k ** 2, faint[y, x] / np.sqrt(.9)
    out = np.column_stack([(fit[:, 0] + .5) / k - .5, (fit[:, 1] + .5) / k - .5, light, wrong, light / wrong, fit[:, 4]])
    out = out[(flat[y, x] > level_) & (light > level_ * wrong) & (fit[:, 3] < s) & (fit[:, 4] < .5)]           # どちらの測り方でも、確かな物だけ
    return out[np.argsort(-out[:, 2], kind="stable")]


def _near(fwhm: float, k: int) -> int:
    """空の明るさを読む、まわりの広さ（仕上げの画素）"""
    return max(15, int(8 * fwhm * k) | 1)


def _soft(a: np.ndarray, n: int) -> np.ndarray:
    """まわりの、星を除いた明るさ"""
    q = max(1, n // 12)
    small = cv2.resize(a, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA) if q > 1 else np.float32(a)
    from scipy.ndimage import percentile_filter
    return cv2.resize(cv2.GaussianBlur(np.float32(percentile_filter(small, 45, max(5, n // q) | 1)), (0, 0), 1.5), a.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _dot(p, s, y0, y1, x0, x1):
    y, x = np.mgrid[y0:y1, x0:x1]
    return np.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / (2 * s * s)) / (2 * np.pi * s * s)


def _box(p, s, shape, wide):
    x, y = int(round(p[0])), int(round(p[1]))
    return max(0, y - wide), min(shape[0], y + wide + 1), max(0, x - wide), min(shape[1], x + wide + 1)


def _paint(shape, fit, s) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    wide = int(np.ceil(4.5 * s))
    for q in fit:
        a, b, c, d = _box(q, s, shape, wide)
        if b > a and d > c:
            out[a:b, c:d] += np.float32(q[2] * _dot(q, s, a, b, c, d))
    return out


def _joint(pic, at, s) -> np.ndarray:
    """近い星どうしは、いっしょに当てはめる：(x, y, 量, はじめの場所からの動き, 合い具合, 0)"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    near = cKDTree(at).query_pairs(3.2 * s, output_type="ndarray")
    g = connected_components(csr_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])), (len(at), len(at))), directed=False)[1] if len(near) else np.arange(len(at))
    out = np.zeros((len(at), 6))
    out[:, :2] = at
    wide = int(np.ceil(2.6 * s))
    for name in np.unique(g):
        me = np.flatnonzero(g == name)
        p = at[me].copy()
        lo, hi = np.floor(p.min(0)).astype(int) - wide, np.ceil(p.max(0)).astype(int) + wide + 1
        y0, y1, x0, x1 = max(lo[1], 0), min(hi[1], pic.shape[0]), max(lo[0], 0), min(hi[0], pic.shape[1])
        if len(me) > 60 or y1 - y0 < 3 or x1 - x0 < 3:                   # 込み入りすぎた所は、1 つずつ
            continue
        v = np.float64(pic[y0:y1, x0:x1])
        y, x = np.mgrid[y0:y1, x0:x1]
        near_ = np.min([(x - q[0]) ** 2 + (y - q[1]) ** 2 for q in p], axis=0) < wide ** 2
        first, f = p.copy(), np.zeros(len(me))
        for turn in range(7):
            D = np.stack([_dot(q, s, y0, y1, x0, x1) for q in p])
            J = [*D, np.ones_like(v)]
            if turn:
                J += [f[i] * D[i] * (x - p[i, 0]) / s ** 2 for i in range(len(me))] + [f[i] * D[i] * (y - p[i, 1]) / s ** 2 for i in range(len(me))]
            J = np.stack([q[near_] for q in J], 1)
            c = np.linalg.lstsq(J.T @ J + np.eye(J.shape[1]) * 1e-12 * np.trace(J.T @ J), J.T @ v[near_], rcond=None)[0]
            f = c[:len(me)]
            if turn:
                n = len(me)
                p = first + np.clip(p + np.clip(np.column_stack([c[n + 1:2 * n + 1], c[2 * n + 1:]]), -.4 * s, .4 * s) - first, -1.5 * s, 1.5 * s)
        r = v - sum(f[i] * _dot(p[i], s, y0, y1, x0, x1) for i in range(len(me))) - c[len(me)]
        out[me, :2], out[me, 2] = p, f
        out[me, 3] = np.linalg.norm(p - first, axis=1)
        out[me, 4] = float(np.sqrt((r[near_] ** 2).mean()) / max(np.abs(f).max() / (2 * np.pi * s * s), 1e-30))
    return out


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
