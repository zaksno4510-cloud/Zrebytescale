# 元：Z-Resocorevec v0.2.4 zreso/align.py（Apache-2.0、同じ作者）。要る所だけを写した（ゆるやかなずれ・傾きの直しは写していない）。
"""位置合わせ：基準の絵を、調べる絵の場所へ重ねる（ずれ・回り・大きさ）。

一つ目  おおまか：周波数の強さだけを見て（位置に関係しない）回りと大きさを、位相だけを見てずれを出す。
二つ目  こまかく：小さい絵から順に、明るさの違いも同時に当てはめながら、画素より細かく詰める。外れた所（変わった所）の重みは下げる。
三つ目  自信：答えの誤差を、当てはめの残りから出す。手がかりの無い絵では、動かさずに「確かめられない」と言う。

どちらも昔からある考え方（フーリエ・メリン、ルーカス・カナデ）。式から書いた物で、他のコードは使っていない。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from .work import gather, median, pulls

FINE = .02               # 値の幅の 2 %：節の間をまっすぐつなぐ粗い表し方なので、雑音がこれより小さくても、これより細かくは信じない
SURE = 4.0               # 誤差の何倍動いて、はじめて「ずれている」と言うか
LOST = 1.0               # px：四隅の誤差がこれを超えたら、位置は確かめられない
LOST_LOOSE = 5.          # px：別の物どうしの時の、その上限。形が同じでない分だけ誤差は大きく出るが、この後で、なだらかに直す
STRIP = .08              # 別の物どうしで、模様の変わり方が弱い向きの強さが、強い向きのこれより小さければ「帯」。実測：溶接の帯 .01〜.03、胸 .2〜.25、鋳物 .7 以上
LEAST = .004             # 値の幅の 0.4 %：雑音の無い絵でも、描き直し・縮小・圧縮で、これくらいは合わない
SEEN = .9                # 重なりがこれより減る答えを選ぶ前に、動かさなくても一か所を除いて合うかを確かめる
HIDDEN = .02             # 動かすと画面の外に出る形が、全体のこれより少なければ、動かしても何も隠れない
PARTS = 8                # 誤差を出す時に、絵を 8×8 の区画に分ける
SLACK = .1               # px
LIVELY = 10.             # W の変化（2 乗）が、雑音（2 乗）のこの倍より小さい所では、場所ごとの倍を信じない
SHADE = 16               # 絵の長い辺のこの分の 1 より広い濃淡の違いは、照明のむらかもしれないので、ずれの手がかりにしない
COARSE = 128             # px：いちばん小さい段
PEAKS = 4                # 回りと大きさの候補の数
NEAR = 20.               # 度：ふつうに探す回りの幅
MARKS = 1500             # 目印の数
AGREED = 12              # 同じ動きだと言う目印が、これより少なければ使わない
TORN = .05               # 動かさない方がよく合う分が、絵の値の動き全体のこれより多ければ、はっきりしている
LIKE = .35               # 重ねても形の似かたがこれより低ければ、合ったとは言わない


@dataclass
class Laid:
    M: np.ndarray            # 調べる絵の場所 → 基準の絵の場所（2×3）
    how: str                 # そのまま・重ねた・大きさだけ合わせた・確かめられない・動かさない（位置が一つに決まらない）
    error: float             # px：四隅の、位置の誤差（1 標準偏差）
    agree: float             # -1〜1：重ねた後の、形の似かた
    vague: tuple | None = None          # (基準, 調べる絵) の、振り切れた所とその縁。露出で動いて見えるので、位置の手がかりにしなかった所。除くと手がかりが足りない絵では None
    strip: tuple | None = None          # 帯のような絵（溶接など）の、帯の向き（右, 下）。帯にそった向きのずれは決まらないので、動かしていない

    @property
    def told(self) -> dict:
        a, b = self.M[0, 0], self.M[1, 0]
        return {"how": self.how, "shift": [round(float(v), 3) for v in self.M[:, 2]], "size": round(float(np.hypot(a, b)), 5), "turn": round(float(np.degrees(np.arctan2(b, a))), 4),
                "error_px": None if not np.isfinite(self.error) else round(float(self.error), 3), "agree": round(self.agree, 3)}


def one_tone(v: np.ndarray, miss: np.ndarray, like: tuple | None = None, cut: bool = True) -> np.ndarray:
    """位置合わせのための、1 色の絵。見えている値の幅を 0〜1 に。cut：極端な点は切る（大まかに探す時だけ。最後の詰めで切ると、深いくぼみや傷
    という一番の手がかりを捨て、切り口の高さの違いが、縁のずれに化ける）。like：(絵, 見えない所)。明るさを合わせてあるもう一枚と、同じ物差しで"""
    g = v if v.ndim == 2 else v.mean(-1)
    g = np.where(miss, np.nan, g).astype(np.float64)
    if miss.all():
        return np.zeros(g.shape, np.float32)
    lo, hi = np.nanpercentile(g, (.5, 99.5))
    if like is not None and not like[1].all():
        q = like[0] if like[0].ndim == 2 else like[0].mean(-1)
        lo2, hi2 = np.percentile(q[~like[1]], (.5, 99.5))
        lo, hi = min(lo, lo2), max(hi, hi2)
    g = (g - lo) / max(hi - lo, 1e-12)
    g = np.clip(g, 0, 1) if cut else g
    return np.where(miss, np.nanmedian(g), g).astype(np.float32)


def _shrink(g, size):
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA)


def _shift(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """(a が b よりどれだけ右・下にあるか, 山の高さ)"""
    A, B = np.fft.rfft2(a), np.fft.rfft2(b)
    c = A * np.conj(B)
    r = np.fft.irfft2(c / np.maximum(np.abs(c), 1e-9 * np.abs(c).max() + 1e-30), a.shape)
    r = cv2.GaussianBlur(np.fft.fftshift(r).astype(np.float32), (0, 0), 1.)
    y, x = np.unravel_index(int(r.argmax()), r.shape)
    return np.float64([x - a.shape[1] // 2, y - a.shape[0] // 2]), float(r[y, x] / (r.std() + 1e-12))


def _hills(a: np.ndarray, b: np.ndarray, most: int) -> list:
    """似かたの山を、高い順に。くり返しの多い絵では、一番の山が正しいとは限らない。"""
    A, B = np.fft.rfft2(a), np.fft.rfft2(b)
    c = A * np.conj(B)
    c /= np.sqrt(np.abs(c)) + 1e-12                          # 位相だけだと雑音に弱く、そのままだと太い筋に負ける。間を取る
    r = cv2.GaussianBlur(np.fft.fftshift(np.fft.irfft2(c, a.shape)).astype(np.float32), (0, 0), 1.5)
    out = []
    for _ in range(most):
        y, x = (int(v) for v in np.unravel_index(int(r.argmax()), r.shape))
        out.append((x - a.shape[1] // 2, y - a.shape[0] // 2))
        r[max(0, y - 6):y + 7, max(0, x - 6):x + 7] = -np.inf
    return out


def _window(g):
    w = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)
    return (g - (g * w).sum() / w.sum()) * w


def _turn_size(a: np.ndarray, b: np.ndarray) -> list[tuple[float, float]]:
    """回り（度）と大きさの候補。同じ大きさの正方形の絵どうし。"""
    n = a.shape[0]
    y, x = np.mgrid[:n, :n] / n - .5
    high = (1 - np.cos(np.pi * x) * np.cos(np.pi * y)) * (2 - np.cos(np.pi * x) * np.cos(np.pi * y))
    rows, cols, least = 360, 256, 3.
    log = (n / 2 / least) ** (np.arange(cols) / cols) * least
    th = np.pi * np.arange(rows) / rows
    mx, my = (np.float32(n / 2 + np.outer(f(th), log)) for f in (np.cos, np.sin))
    P = []
    for g in (a, b):
        s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(_window(g)))) * high).astype(np.float32)
        p = cv2.remap(s, mx, my, cv2.INTER_LINEAR)
        P.append((p - p.mean()) * np.hanning(cols).astype(np.float32))
    out = []
    for dx, dy in _hills(P[0], P[1], PEAKS):
        turn, size = 180. * dy / rows, (n / 2 / least) ** (dx / cols)
        out += [(turn, size), (turn + 180, size)]
    return out


def _marks(a: np.ndarray, b: np.ndarray):
    """目印（角や線の端のまわりの模様）どうしを結んで出した、調べる絵 → 基準 の 2×3。決め手が足りなければ None。

    全体の似かたを見る方法は、まわりが白くて細長い絵（人物の全身など）で、大きさと回りが同時に変わると外す。目印は、物のある所だけを見る。
    目印を探すのと、外れを除くのは OpenCV（Apache-2.0）の ORB と RANSAC を呼ぶ"""
    if min(*a.shape, *b.shape) < 16:                          # 目印のまわりを見る広さが無い
        return None
    orb = cv2.ORB_create(MARKS, fastThreshold=8)
    sharp = [np.uint8(np.clip(g, 0, 1) * 255) for g in (a, b)]
    (ka, da), (kb, db) = (orb.detectAndCompute(g, None) for g in sharp)
    if da is None or db is None or min(len(ka), len(kb)) < AGREED:
        return None
    pair = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, da)
    if len(pair) < AGREED:
        return None
    P, Q = np.float32([kb[m.queryIdx].pt for m in pair]), np.float32([ka[m.trainIdx].pt for m in pair])
    M, ok = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=3., maxIters=5000, confidence=.999)
    if M is None or int(ok.sum()) < AGREED or not np.isfinite(M).all():
        return None
    return M


def _light(W: np.ndarray, T: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """T ≒ 倍 × W + 足し、の重みつきの当てはめ"""
    s = w.sum() + 1e-12
    mw, mt = (w * W).sum() / s, (w * T).sum() / s
    k = (w * (W - mw) * (T - mt)).sum() / ((w * (W - mw) ** 2).sum() + 1e-12)
    return float(k), float(mt - k * mw)


def _across(g: np.ndarray, miss: np.ndarray) -> np.ndarray | None:
    """帯のように、模様が一方向にしか変わらない絵なら、その向き（右, 下）。帯にそった向きには手がかりが無く、無理に合わせると、波模様や明るさのむらに引かれて何百 px も動く"""
    k = max(1., max(g.shape) / 640)
    size = max(16, round(g.shape[1] / k)), max(16, round(g.shape[0] / k))
    q = cv2.GaussianBlur(_shrink(g, size), (0, 0), 8.)
    see = _shrink((~miss).astype(np.float32), size) > .99
    see = cv2.erode(np.pad(see.astype(np.uint8), 1), np.ones((33, 33), np.uint8), borderValue=0)[1:-1, 1:-1] > 0
    if see.sum() < 400:
        return None
    x, y = (cv2.Sobel(q, cv2.CV_32F, *o, scale=1 / 8)[see].astype(np.float64) for o in ((1, 0), (0, 1)))
    w, U = np.linalg.eigh(np.float64([[x @ x, x @ y], [x @ y, y @ y]]))
    return U[:, 1] if w[0] < STRIP * w[1] else None


class _Even:
    """照明のゆるいむら：絵の長い辺の 1/SHADE より広い所で見た、倍と足しの違い。近くの画素（重みつき）で q ≒ 倍 × W ＋ 足し を当てはめて引く。

    二枚の照明のむらが違うと、縁の所の差が「ずれ」に化ける（むら 4 % で .1〜.5 px）。二枚を別々になますのではなく、差（と、差への効き方）から
    引くので、変わった所（重みがほぼ 0）のまわりには、何も起きない。W の変化が雑音ほどしか無い所では、倍は動かさない"""

    def __init__(self, see, W):
        self.see, self.W, far = see, W, max(see.shape) / SHADE
        self.cell = max(1., far / 4)
        self.size = tuple(max(2, int(round(n / self.cell))) for n in see.shape[::-1])
        self.soft = far / self.cell

    def weigh(self, wt, s):
        """wt：信じる重み　s：雑音"""
        self.wt, W = wt, self.W
        self.n = self._wide(wt) + 1e-6
        self.mid = self._wide(wt * W) / self.n
        self.much = np.maximum(self._wide(wt * W * W) / self.n - self.mid ** 2, 0) + LIVELY * s * s

    def _wide(self, q):
        full = np.zeros(self.see.shape, np.float32)
        full[self.see] = q
        return cv2.GaussianBlur(cv2.resize(full, self.size, interpolation=cv2.INTER_AREA), (0, 0), self.soft, borderType=cv2.BORDER_CONSTANT)

    def __call__(self, q):
        """q（見えている所の値）のうち、まわりの倍と足しで言える分"""
        mean = self._wide(q * self.wt) / self.n
        times = (self._wide(q * self.wt * self.W) / self.n - mean * self.mid) / self.much
        full = lambda v: cv2.resize(v, self.see.shape[::-1], interpolation=cv2.INTER_LINEAR)[self.see]                       # noqa: E731
        return full(mean - times * self.mid) + full(times) * self.W


class Fine:
    """画素の間の値（3 次の B スプライン）。OpenCV の 3 次と Lanczos は、まっすぐな傾きの上でも、読む場所が最大 .05 px・.03 px ずれる。小数の位置を決める所では、そのずれが答えに残る"""

    def __init__(self, v):
        self.v = ndimage.spline_filter(v, order=3, mode="mirror", output=np.float32)

    def __call__(self, x, y):
        return ndimage.map_coordinates(self.v, (y, x), order=3, prefilter=False, mode="mirror", output=np.float32)


SHIFT = np.eye(4)[:, 2:]      # ずれだけを動かす


def _duller(g):
    """少しぼかした時の、値の動き（ぼかす量 1 px² あたり）。二枚の細かさが違うと、曲がった縁や、両側の色の違う線は、ずれて見える。"""
    return 2 * (cv2.GaussianBlur(g, (0, 0), .5 ** .5) - g)


def _light_along(W, T, w, t) -> tuple[np.ndarray, np.ndarray]:
    """倍と足しが、帯にそって（t：−1〜1）なだらかに変わる時の当てはめ"""
    L = np.stack([W, W * t, W * t * t, np.ones_like(t), t, t * t], 1)
    q = np.linalg.solve((L * w[:, None]).T @ L + 1e-9 * np.eye(6) * w.sum(), (L * w[:, None]).T @ T)
    return q[0] + q[1] * t + q[2] * t * t, q[3] + q[4] * t + q[5] * t * t


def _refine(ref, test, ok_ref, ok_test, p, turns=30, only=None, along=None, fair=False):
    """p = (a, b, tx, ty)：真ん中を原点に、x' = a x − b y + tx、y' = b x + a y + ty。only（4, 数）：動かしてよい向き。along（右, 下）：この向きに、明るさのむらがあってよい。fair：照明のゆるいむらを引いて詰める（最後の詰めだけ。始めから引くと、大きく外れた所から着けなくなる）。
    戻り値 (p, 共分散, 似かた, 残りを測る関数)"""
    h, w = test.shape
    c, d = np.float64([(w - 1) / 2, (h - 1) / 2]), np.float64([(ref.shape[1] - 1) / 2, (ref.shape[0] - 1) / 2])
    y, x = (v.astype(np.float32) for v in np.mgrid[:h, :w])
    x, y = x - np.float32(c[0]), y - np.float32(c[1])
    gx, gy = cv2.Sobel(ref, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(ref, cv2.CV_32F, 0, 1, scale=1 / 8)
    dull = [_duller(g) for g in (ref, test)] if fair else None
    if along is not None:
        t = x * along[0] + y * along[1]
        t = t / np.abs(t).max()
    far, fine = float(np.hypot(w, h) / 2), None
    for turn in range(turns):
        slack = max(SLACK, .6 ** turn)                                                  # px：縁のずれを、どこまで「まだ合っていないだけ」とみなすか
        u, v = p[0] * x - p[1] * y + p[2] + d[0], p[1] * x + p[0] * y + p[3] + d[1]
        u, v = u.astype(np.float32), v.astype(np.float32)
        see = (cv2.remap(ok_ref, u, v, cv2.INTER_LINEAR, borderValue=0) > .99) & ok_test
        if see.sum() < max(200, .15 * see.size):
            return p, None, -1., np.zeros(0)
        at = np.flatnonzero(see)
        seen = lambda q: q.ravel().take(at).astype(np.float64)                             # noqa: E731, B023
        put = lambda q, way=cv2.INTER_LINEAR: seen(cv2.remap(q, u, v, way, borderMode=cv2.BORDER_REPLICATE))          # noqa: E731, B023
        if slack == SLACK and fine is None:                                             # 仕上げだけ、ずれの無い読み方で
            fine = Fine(ref)
        W, X, Y = seen(fine(u, v)) if fine else put(ref, cv2.INTER_CUBIC), put(gx), put(gy)
        T, xs, ys = seen(test), seen(x), seen(y)
        ts = None if along is None else seen(t)
        light = (lambda w: _light(W, T, w)) if along is None else (lambda w: _light_along(W, T, w, ts))
        k, b = light(np.ones_like(T))
        e = T - k * W - b
        few = e[::max(1, len(e) // 20000)]
        mid = median(few)                                                            # 大半の画素が合う明るさを基準に。引かないと、一色のまわりが丸ごと「変わった所」に数えられ、間違った明るさで固まる
        s = max(1.4826 * median(np.abs(few - mid)), LEAST)
        e = e - mid
        hill = X * X + Y * Y
        wt = 1 / (1 + e * e / (9 * s * s + (3 * slack * k) ** 2 * hill)) ** 2       # 変わった所には、引っぱられない
        k, b = light(wt)
        e = T - k * W - b
        W0 = W
        if fair and along is None:
            even = _Even(see, W)
            for _ in range(2):
                even.weigh(wt, s)
                e = e - even(e)
                few = e[::max(1, len(e) // 20000)]
                s = max(1.4826 * median(np.abs(few - median(few))), LEAST)
                wt = 1 / (1 + e * e / (9 * s * s + (3 * slack * k) ** 2 * hill)) ** 2
            even.weigh(wt, s)
            X, Y, W = X - even(X), Y - even(Y), W - even(W)
            e = e - even(e)
        # 細かさの違いも、いっしょに解く（ぼけの分を、ずれと読まない）。二枚の平均で。片方だけだと、その絵の雑音の分だけ、かたよる
        blur = k * put(dull[0]) + seen(dull[1]) if fair else None
        times = np.broadcast_to(k, W.shape)

        def terms(s):
            q, i, one = times[s], W[s], np.ones(len(W[s]))
            gx, gy = q * X[s], q * Y[s]
            lit = (i, one) if along is None else (i, i * ts[s], i * ts[s] ** 2, one, ts[s], ts[s] ** 2)
            return gx * xs[s] + gy * ys[s], gy * xs[s] - gx * ys[s], gx, gy, *lit, *((blur[s],) if fair else ())
        A, right = gather(terms, wt, e)
        try:
            if only is None:
                inv = np.linalg.inv(A + 1e-9 * np.trace(A) / 6 * np.diag(np.float64([1, 1, 1, 1, 0, 0, 1][:len(A)])))
            else:
                n, m = only.shape[1], len(A) - 4
                free = np.zeros((4 + m, n + m))
                free[:4, :n], free[4:, n:] = only, np.eye(m)
                inv = free @ np.linalg.inv(free.T @ A @ free + 1e-12 * np.trace(A) * np.eye(n + m)) @ free.T
        except np.linalg.LinAlgError:
            return p, None, -1., np.zeros(0)
        step = inv @ right
        p = p + step[:4]
        if slack == SLACK and np.abs(step[:2]).max() * far < .002 and np.abs(step[2:4]).max() < .002:
            break
    cov = inv[:4, :4] * float((wt * e * e).sum() / wt.sum()) * 16                       # 16：隣どうしの画素の雑音はつながっているので、独立な数だけの時より誤差は大きい（なました広さの分）
    if slack == SLACK:                                                                  # 区画ごとの言い分の食い違い。線の太さや明るさのむらのように、雑音でない合わなさがある時は、こちらが大きい
        pull = pulls(terms, wt * e, ((ys + c[1]) * PARTS / h).astype(int) * PARTS + ((xs + c[0]) * PARTS / w).astype(int), PARTS ** 2)
        cov = cov, (inv @ (pull.T @ pull) @ inv)[:4, :4]
    else:
        cov = cov, 0 * cov
    like = W0 if along is None else k * W + b
    cw, ct = like - like.mean(), T - T.mean()
    agree = float((cw * ct).sum() / (np.sqrt((cw ** 2).sum() * (ct ** 2).sum()) + 1e-12))
    return p, cov, agree, e


def _unlike(e: np.ndarray, s: float) -> float:
    """重ねても合わない分。大きく違う所は、どれだけ違っても同じ数え方（変わった物に、全体が引っぱられない）。"""
    q = (e / s) ** 2
    return float((q / (1 + q / 9)).mean()) if len(e) else np.inf


def _seen(p, tb, oa, ob) -> float:
    """その位置で、二枚が重なって見える割合"""
    return float(((cv2.warpAffine(oa, _matrix(p, tb.shape, oa.shape), tb.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0.) > .99) & ob).mean())


def _one_place(ra, tb, oa, ob, slid, full, s) -> bool:
    """回りと大きさを足して良くなった分が、一か所（たて・よこ 3/8 の中）だけから来ているか。full が無ければ、slid で合わない所が一か所だけか。

    物が一つ太った・動いただけの時、絵全体の拡大や回りで合わせると、その物は少し合うが、ほかの物はずれる。全体が本当に回ったのなら、離れた所でも良くなる。
    ほかに手がかりの無い絵（物が一つだけ）では、見分けられないので False"""
    maps, clue = [], None
    for p in (slid[0], *([full[0]] if full else [])):
        M = _matrix(p, tb.shape, ra.shape)
        W = cv2.warpAffine(ra, M, tb.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        see = (cv2.warpAffine(oa, M, tb.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0.) > .99) & ob
        k, b = _light(W[see], tb[see], np.ones(int(see.sum())))
        for _ in range(3):
            e = tb - k * W - b
            e = e - median(e[see])
            k, b = _light(W[see], tb[see], (1 / (1 + (e / (3 * s)) ** 2) ** 2)[see])
        q = ((tb - k * W - b) / s) ** 2
        maps.append(np.where(see, q / (1 + q / 9), np.nan))
    gx, gy = cv2.Sobel(tb, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(tb, cv2.CV_32F, 0, 1, scale=1 / 8)
    clue = np.maximum(gx * gx + gy * gy - s * s, 0)
    sums = lambda v: cv2.filter2D(cv2.resize(np.nan_to_num(v).astype(np.float32), (PARTS, PARTS), interpolation=cv2.INTER_AREA), -1, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT)      # noqa: E731
    small = lambda v: float(cv2.resize(np.nan_to_num(v).astype(np.float32), (PARTS, PARTS), interpolation=cv2.INTER_AREA).sum())                                                   # noqa: E731
    better = maps[0] - maps[1] if full else np.maximum(maps[0] - 3, 0)      # 一つだけの時は、はっきり合わない画素だけを数える（雑音は、どこにでも少しずつある）
    gain, best = small(better), sums(better)
    at = np.unravel_index(int(best.argmax()), best.shape)
    if small(clue) - sums(clue)[at] < .2 * small(clue):
        return False
    return gain - best[at] < .2 * gain


def _corner(h, w) -> np.ndarray:
    """四つの数 → 四隅の動き"""
    return np.float64([[x, -y, 1, 0] for x in (-w / 2, w / 2) for y in (-h / 2, h / 2)] + [[y, x, 0, 1] for x in (-w / 2, w / 2) for y in (-h / 2, h / 2)])


def _told(ra, tb, oa, ob, M, wide) -> np.ndarray:
    """M（今 → 前）で重ねた時、今の絵の形を、窓（広がり wide px）ごとにどれだけ説明できたか（説明できた値の動きの 2 乗。明るさの倍は窓ごとに自由。白黒が逆の一致は数えない）。
    窓の 1/4 の升目ごとの合計で返す（窓が広いので、画素ごとに出しても、となりとほとんど同じ値になるだけ）"""
    size, turn = tb.shape[::-1], cv2.warpAffine if len(M) == 2 else cv2.warpPerspective
    W = turn(ra, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    see = np.float32((turn(np.float32(oa), M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0.) > .99) & (np.asarray(ob) > .99))
    grid = tuple(max(2, round(4 * n / max(4., wide))) for n in size)
    small = lambda v: cv2.resize(v, grid, interpolation=cv2.INTER_AREA)                                    # noqa: E731
    mean = lambda v: cv2.GaussianBlur(small(v * see), (0, 0), wide * grid[0] / size[0])                    # noqa: E731
    n = np.maximum(mean(np.ones_like(see)), 1e-3)
    w, t = mean(W) / n, mean(tb) / n
    ww, wt = mean(W * W) / n - w * w, mean(W * tb) / n - w * t
    return np.where(n > .3, np.maximum(wt, 0) ** 2 / np.maximum(ww, 1e-9), 0) * small(see) * (tb.size / n.size)


def torn(ra, tb, oa, ob, M, still) -> bool:
    """動かさない（still）方が、動かす（M）より、はっきりよく合う所があるか。

    広い一色の地に小さい物が少しだけの絵では、雑音どうしや、別の物どうしを合わせた答えが「似ている」と出る。絵が本当に動いたのなら、動かさない方が合う所は、ほとんど残らない"""
    wide = max(tb.shape) / (4 * PARTS)
    better = _told(ra, tb, oa, ob, M, wide) - _told(ra, tb, oa, ob, still, wide)
    lose, gain = -float(better[better < 0].sum()), float(better[better > 0].sum())
    return lose > TORN * float(np.var(tb[np.asarray(ob) > .99])) * tb.size and lose > .5 * gain


def _worst(cov, h, w) -> float:
    """四隅の誤差（px）"""
    c = _corner(h, w)
    return max(float(np.sqrt(np.einsum("ij,jk,ik->i", c, q, c).max())) for q in cov)


def _matrix(p, test_shape, ref_shape):
    A = np.float64([[p[0], -p[1]], [p[1], p[0]]])
    c, d = (np.float64([(s[1] - 1) / 2, (s[0] - 1) / 2]) for s in (test_shape, ref_shape))
    return np.column_stack([A, d + p[2:4] - A @ c])


def _steps(size) -> list:
    """絵を小さくしていく段：長い辺の px（小さい順。最後は、そのままの大きさ）"""
    out = []
    while size > COARSE * 1.5:
        out.append(size)
        size = size / 2
    return [size, *out[::-1]]


class _Search:
    """重ね方を探す道すじ：始め方を集める（starts）→ 小さい絵から順に詰める（climb）→ 一つを選ぶ（choose）→ 最後の詰め（finish）。

    一つの重ね方は、四つの数（回りと大きさ 2・ずれ 2）。ways は、始め方の並びで、free 番目だけは、ずれだけを動かす答え（無い時もある）。
    done は、詰めた答え（四つの数, 共分散, 似かた, 残り）の並び"""

    def __init__(self, ref, test, miss_ref, miss_test, far, loose):
        self.raw, self.far, self.loose = (ref, test, miss_ref, miss_test), far, loose
        self.a, self.b = a, b = one_tone(ref, miss_ref), one_tone(test, miss_test)
        self.same = a.shape == b.shape
        self.still = np.float64([1. if self.same else min(a.shape[1] / b.shape[1], a.shape[0] / b.shape[0]), 0, 0, 0])
        self.levels = _steps(max(b.shape))
        across = _across(b, miss_test) if loose and self.same else None
        self.strip = None if across is None else (float(across[1]), float(-across[0]))
        self.rigid = self.along = None
        if self.strip:                                        # 帯：横切る向きのずれと回りだけ。幅の違いは、この後のなだらかな直しで
            self.rigid, self.along = np.zeros((4, 2)), np.float64(self.strip)
            self.rigid[1, 0], self.rigid[2:, 1] = 1, across
        self.ways, self.free, self.done = [], 1, []

    def _at(self, level) -> None:
        """見る絵を、長い辺が level の大きさにする：now（基準, 調べる絵, 基準の見える割合, 調べる絵の見える所）"""
        (_, _, lost, hid), s = self.raw, level / max(self.b.shape)
        small = lambda g: _shrink(g, (max(16, round(g.shape[1] * s)), max(16, round(g.shape[0] * s)))) if s < 1 else g                 # noqa: E731
        soft = lambda g: cv2.GaussianBlur(small(g), (0, 0), 1.)                                                                        # noqa: E731
        clear = lambda m: small((~m).astype(np.float32))                                                                               # noqa: E731
        self.now, self.scale = (soft(self.a), soft(self.b), clear(lost), clear(hid) > .99), s

    def _slid(self, p):
        """回りと大きさ p を当てた後の、ずれを足す（位相だけを見る）"""
        ra, tb = self.now[:2]
        moved = cv2.warpAffine(ra, _matrix(p, tb.shape, ra.shape), tb.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=float(ra.mean()))
        (dx, dy), _ = _shift(_window(self._square(moved)), _window(self._square(tb)))
        return np.float64([p[0], p[1], *np.float64([[p[0], -p[1]], [p[1], p[0]]]) @ np.float64([dx, dy])])

    def _square(self, g):
        """まわりを真ん中の値で埋めて、一辺が 2 の何乗かの正方形にする"""
        n = 2 ** int(np.ceil(np.log2(max(*self.now[0].shape, *self.now[1].shape))))
        out = np.full((n, n), g.mean(), np.float32)
        y, x = (n - g.shape[0]) // 2, (n - g.shape[1]) // 2
        out[y:y + g.shape[0], x:x + g.shape[1]] = g
        return out

    def _within(self, turn, size) -> bool:
        """探してよい範囲の、回り（度）と大きさか"""
        return (abs(turn) < NEAR and .8 < size < 1.25) or (self.far and .4 < size < 2.5)

    def _marked(self):
        """目印の動きから出した始め方（四つの数。もとの大きさの絵で）。無ければ None。多くの目印が同じ動きだと言っているので、探す範囲（_within）では落とさない"""
        M = _marks(self.a, self.b)
        if M is None:
            return None
        q = np.float64([M[0, 0], M[1, 0]])
        c, d = (np.float64([(v.shape[1] - 1) / 2, (v.shape[0] - 1) / 2]) for v in (self.b, self.a))
        return np.concatenate([q, M[:, :2] @ c + M[:, 2] - d])

    def _best(self, tries, *how):
        """始め方を一つずつ詰めて、一番よく似た答え"""
        return max((_refine(*self.now, p, 25, *how) for p in tries), key=lambda r: r[2])[0]

    def starts(self) -> None:
        """いちばん小さい絵で、始め方を集める"""
        self._at(self.levels[0])
        tries = [self.still, self._slid(self.still)]
        if self.strip:
            across = self.rigid[2:, 1]
            tries[1][:2], tries[1][2:] = self.still[:2], across * (across @ tries[1][2:])
            self.ways = [self._best(tries, self.rigid, self.along)]
            return
        for turn, size in _turn_size(*map(self._square, self.now[:2])):
            for sign in (1, -1):
                t, z = (sign * turn + 180) % 360 - 180, size ** sign
                if self._within(t, z):
                    q = np.radians(t)
                    tries.append(self._slid(np.float64([z * np.cos(q), z * np.sin(q), 0, 0])))
        self.ways, mark = [self._best(tries)], self._marked()                              # 回りと大きさも動かす答え
        if mark is not None:
            self.ways.append(_refine(*self.now, mark * np.float64([1, 1, self.scale, self.scale]), 25)[0])
        self.free = len(self.ways)
        if self.same and not self.far:
            self.ways.append(self._best(tries[:2], SHIFT))                                 # ずれだけの答え

    def _apart(self, p, q) -> float:
        """二つの重ね方が、四隅で、どれだけ違うか（px）"""
        return float(np.hypot(*(p - q)[:2]) * np.hypot(*self.now[1].shape) / 2 + np.hypot(*(p - q)[2:]))

    def climb(self) -> None:
        """小さい絵から順に、画素より細かく詰める"""
        for level in self.levels[1:] or self.levels:
            was = self.scale
            self._at(level)
            more = self.scale / was
            ways = [p * np.float64([1, 1, more, more]) for p in self.ways]
            if self.free == 2 and self._apart(ways[0], ways[1]) < 1:                       # 二つの始め方が同じ答えに着いたら、一つでよい
                ways, self.free = ways[1:], 1
            self.done = done = [_refine(*self.now, p, 12, self.rigid if self.strip else SHIFT if k == self.free else None, self.along) for k, p in enumerate(ways)]
            self.ways = ways = [d[0] for d in done]
            if level != self.levels[-1] and len(ways) > 1 and all(d[1] is not None for d in done):         # 次の段は 4 倍の手間。はっきり負けている始め方は、ここで落とす
                lose = [_unlike(d[3], FINE) for d in done]
                top = int(np.argmin(lose))
                keep = [k for k in range(len(ways)) if k == top or lose[k] < 2 * lose[top] + .2 or self._apart(ways[k], ways[top]) < 2]
                self.free = sum(k < self.free for k in keep)
                self.ways = [ways[k] for k in keep]

    def choose(self) -> int | None:
        """詰めた答えのうち、どれを採るか。一つも詰められなければ None"""
        done, free = self.done, self.free
        if all(d[1] is not None for d in done) and len(done) > free:
            done.append(_refine(*self.now, done[free][0], 12))                             # ずれだけの答えから、回りと大きさも動かす
        good = [d for d in done if d[1] is not None]
        if not good:
            return None
        self.sd = sd = min(1.4826 * float(median(np.abs(d[3]))) for d in good) + 1e-9
        costs = lambda sd: [_unlike(d[3], sd) if d[1] is not None else np.inf for d in done]                                            # noqa: E731
        # 離れた答えどうしを選ぶ時は、値の幅の 2 % までの差を数えない。まわりが一色の絵では、物が丸ごと外れていても残りの雑音が 0 に見え、
        # 正しい答えに残るわずかな明るさの差の方が、大きな外れに数えられてしまう
        rough, fine = costs(max(sd, FINE)), costs(max(sd, LEAST))
        pick = int(np.argmin(rough))
        near = [k for k, d in enumerate(done) if d[1] is not None and self._apart(d[0], done[pick][0]) < 1]                             # 同じ答えに着いた物どうし
        pick = min((k for k in near if k != free or len(done) == free), key=fine.__getitem__, default=pick)
        # 回りと大きさを足すのは、雑音で説明できないほど良くなる時だけ（16：なました画素のつながりの分）
        if len(done) > free and done[free][1] is not None and (free in near or self._apart(done[-1][0], done[pick][0]) < 1):
            if (fine[free] - fine[pick]) * len(done[free][3]) / 16 <= 12 or _one_place(*self.now, done[free], done[pick], max(sd, LEAST)):
                pick = free
        return pick

    def stays(self, pick) -> float | None:
        """動かさずに比べる方がよければ、その時の似かた。同じ形がくり返す絵・線が一方向だけの絵では、大きくずらすと、変わった所が画面の外に出て、残りがぴったり合う。
        動かさなくても合わない所が一か所だけなら、動かさない。変わった所を、黙って画面の外へ追い出さないため"""
        if not self.same or self.strip or _seen(self.done[pick][0], *self.now[1:]) >= SEEN:
            return None
        if self._hides(self.done[pick][0]) < HIDDEN:
            return None
        stay = _refine(*self.now, self.still, 1, SHIFT)
        return stay[2] if stay[1] is not None and _one_place(*self.now, (self.still,), None, max(self.sd, FINE)) else None

    def _hides(self, p) -> float:
        """その重ね方で、相手の画面の外に出て比べられなくなる形の割合（二枚のうち多い方）。まわりが一色の絵では、大きく縮めても、何も隠れない"""
        ra, tb, oa, ob = self.now
        M, out = _matrix(p, tb.shape, ra.shape), []
        for v, own, other, flag in ((tb, ob, oa, cv2.WARP_INVERSE_MAP), (ra, oa > .99, np.float32(ob), 0)):
            gx, gy = cv2.Sobel(v, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(v, cv2.CV_32F, 0, 1, scale=1 / 8)
            clue = np.maximum(gx * gx + gy * gy - max(self.sd, LEAST) ** 2, 0) * own
            seen = cv2.warpAffine(other, M, v.shape[::-1], flags=cv2.INTER_LINEAR | flag, borderValue=0.) > .5
            out.append(float(clue[~seen].sum() / max(clue.sum(), 1e-12)))
        return max(out)

    def finish(self, pick, vague) -> tuple:
        """最後の詰め：照明のむらを引き、振り切れた所とその縁を見ない。→ (四つの数, 共分散, 似かた, 見ない事にした所)"""
        (ref, test, miss_ref, miss_test), (ra, tb, oa, ob) = self.raw, self.now
        p, cov, agree, _ = self.done[pick]
        if not self.loose:                                    # ここからは、極端な点も切らずに見る（切り口が、縁のずれに化ける）。変わった点には、重みで引っぱられない
            ra, tb = (cv2.GaussianBlur(_shrink(q, g.shape[::-1]) if g.shape != q.shape else q, (0, 0), 1.) for g, q in ((ra, one_tone(ref, miss_ref, cut=False)), (tb, one_tone(test, miss_test, cut=False))))
            self.now = ra, tb, oa, ob
        only = self.rigid if self.strip else SHIFT if pick == self.free < len(self.ways) else None
        for blind in ([vague] if vague is not None else []) + ([] if self.strip else [None]):
            clear = [_shrink((~m).astype(np.float32), g.shape[::-1]) if m.shape != g.shape else (~m).astype(np.float32) for m, g in zip(blind, (ra, tb))] if blind is not None else (oa, ob * 1.)
            again = _refine(ra, tb, np.minimum(oa, clear[0]), ob & (clear[1] > .99), p, 15, only, self.along, not self.strip)
            if again[1] is not None and _worst(again[1], *self.b.shape) < _worst(cov, *self.b.shape) + SLACK / 2:
                return *again[:3], blind
        return p, cov, agree, None


def align(ref: np.ndarray, test: np.ndarray, miss_ref: np.ndarray, miss_test: np.ndarray, far: bool = False, loose: bool = False, vague: tuple | None = None) -> Laid:
    """vague は、二枚それぞれの、振り切れた所とその縁。最後の詰めでは、そこを見ない（露出が違うと、縁が動いて見える）。loose は、別の物どうし（人と人・右と左）の時。ふつうは、20 度・2 割の違いまでを探す。丸い物ばかりの絵は逆さでも似てしまうので、大きく回すのは far=True の時だけ。"""
    find = _Search(ref, test, miss_ref, miss_test, far, loose)
    a, b, still, flat = find.a.shape, find.b.shape, find.still, np.eye(2, 3)
    find.starts()
    find.climb()
    pick = find.choose()
    if pick is None:
        return Laid(_matrix(still, b, a), "確かめられない", np.inf, find.done[0][2])
    stay = find.stays(pick)
    if stay is not None:
        return Laid(flat, "動かさない", 0., stay)
    rough = find.done[pick][2]                                # 極端な点を切った絵での似かた。切らずに詰めた後は、光った所の違いの分だけ、同じ答えでも低く出る
    p, cov, agree, vague = find.finish(pick, vague)
    error, moved = _worst(cov, *b), float(np.abs(_corner(*b) @ (p - still)).max())
    if find.same and not find.strip and not loose and moved > .5 and torn(*find.now, _matrix(p, find.now[1].shape, find.now[0].shape), flat):
        return Laid(flat, "そのまま", error, agree, vague=vague)
    far_turn = abs(np.degrees(np.arctan2(p[1], p[0]))) > NEAR
    if error > (LOST_LOOSE if loose else LOST) or (max(agree, rough) < 2 * LIKE if far_turn else agree < LIKE):
        return Laid(_matrix(still, b, a), "確かめられない", error, agree)
    if find.same and moved < max(SURE * error, .03):
        return Laid(flat, "そのまま", error, agree, vague=vague, strip=find.strip)
    return Laid(_matrix(p, b, a), "重ねた", error, agree, vague=vague, strip=find.strip)


def lay(v: np.ndarray, miss: np.ndarray, laid: Laid, size: tuple, how: int = cv2.INTER_LANCZOS4) -> tuple[np.ndarray, np.ndarray]:
    """(調べる絵の場所に置いた基準の値, 見えない所)。「そのまま」なら 1 画素も変えない。
    how：画素の間の値の作り方。8 画素から作ると、4 画素（3 次）の半分以下の誤差で済み、置き直すだけで絵がくっきりする事も無い。はい・いいえの地図には、さざ波の出ない 3 次を使う"""
    h, w = size
    if np.array_equal(laid.M, np.eye(2, 3)) and v.shape[:2] == (h, w):
        return v, miss
    k = float(np.hypot(laid.M[0, 0], laid.M[1, 0]))
    hole = miss.astype(np.float32)
    fill = np.where(miss[..., None] if v.ndim == 3 else miss, np.nanmedian(v) if not miss.all() else 0, v)
    if k > 1.3:                                              # 小さくなる時は、飛ばす画素が無いように先になます
        fill = cv2.GaussianBlur(fill, (0, 0), .5 * np.sqrt(k * k - 1))
    out = cv2.warpAffine(fill, laid.M, (w, h), flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    gone = cv2.warpAffine(cv2.dilate(hole, np.ones((3, 3), np.uint8)), laid.M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=1.) > .01
    return out, gone


def fits(ref: np.ndarray, test: np.ndarray, miss_ref: np.ndarray, miss_test: np.ndarray, laid: Laid) -> float | None:
    """重ねた後、形のある場所のうち何割で、同じ形が見えるか（0〜1）。形のある場所が足りなければ None。

    全体の似かた（agree）では、別の人物どうしの .94 と、同じ金属表面の .78 が逆になる。場所ごとに見て、どこにでもある雑音の分は引いてから数える"""
    a, b = (cv2.GaussianBlur(one_tone(v, m), (0, 0), 1.) for v, m in ((ref, miss_ref), (test, miss_test)))
    a, gone = lay(a, miss_ref, laid, b.shape, cv2.INTER_CUBIC)
    see = np.float32(~(gone | miss_test))
    mean = lambda v: cv2.GaussianBlur(np.nan_to_num(v) * see, (0, 0), max(3., max(b.shape) / 60))                                  # noqa: E731
    n = np.maximum(mean(np.ones_like(see)), 1e-3)
    u, v = mean(a) / n, mean(b) / n
    uu, vv, uv = np.maximum(mean(a * a) / n - u * u, 0), np.maximum(mean(b * b) / n - v * v, 0), mean(a * b) / n - u * v
    most = np.maximum(uu, vv)                                 # 形の強い方の値の動きと、そのうち、もう片方で説明できない分
    left = most - np.maximum(uv, 0) ** 2 / np.maximum(np.minimum(uu, vv), 1e-12)
    floor = max(float(np.percentile(left[n > .5], 25)), .01 ** 2) if (n > .5).any() else np.inf
    form = (n > .5) & (most > 6 * floor)
    return float((np.maximum(left - floor, 0) < .5 * (most - floor))[form].mean()) if form.sum() >= 50 else None
