"""星の写った写真を 1 枚読む：空の明るさ・雑音・星の場所と明るさ・空のぼけ（Moffat の形と、式からの食い違い）。`sky` の 1 つ目の段。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import fft as FT
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import gamma, kv

FIND = 5.                # 雑音の何倍から、星とみなすか
MANY = 200               # 合わせるのに使う星の、いちばん多い数
TAIL = 2.                # ぼけの裾の形を、ほかの写真での値に近づける強さ
FINE = 2                 # 星の形の、式からの食い違いを読む細かさ（1 px をいくつに分けるか）
REACH = 20               # px：星の形の食い違いを読む、いちばん遠い所
OVER = 6                 # 星の形の表の細かさ（1 px をいくつに分けるか）
LEAST = .3                # 振り切れた星の明るさ：穴のすぐ外の画素が言う明るさの、低い方からこの割合の所


class SkyError(ValueError):
    pass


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
