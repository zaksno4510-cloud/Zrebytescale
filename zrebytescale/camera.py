"""監視カメラのような、画素の粗い動画から、動く物を 1 つ選んで、細かく直す。

  1. 追う     見本のコマの枠の中の物を、前後のコマで追いかける（ずれ・大きさ・傾き。画素より細かく）
  2. 解く     「レンズでぼけて、画素で平均されて、どのコマにもなる絵」を、全部のコマを同時に使って探す
  3. 決める   半分のコマで作った絵で、残り半分のコマを言い当ててみる。いちばん当たる、ぼけの幅と、戻す強さを使う
  4. 確かめる 半分ずつ別々に作った 2 枚が一致する細かさから、何倍までの拡大に意味があるかを出す。もう一度ぼかして、元のコマと合わない所も調べる
何も描き足さない。動画に写っていない細かさは、戻らない。"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import fft as FT
from scipy import sparse as SP

LUMA = np.float32((.299, .587, .114))
ROOM = 6                   # px：枠のまわりに、余分に計算する幅
BLURS = .3, .5, .7, .9, 1.2                       # px：試す、レンズのぼけ
HOLDS = np.float64((.003, .01, .03, .1, .3, 1.))      # 試す、なめらかさの重み（1 コマの雑音の分散に対して）
STEP = 1.06                # 大きさがこの比だけ違うコマは、別のぼけとして扱う


class CameraError(ValueError):
    pass


@dataclass
class Shot:
    picture: np.ndarray                  # (h*k, w*k, 3) 0〜255：枠の中の、直した絵
    single: np.ndarray                   # 見本のコマを、そのまま拡大した絵
    scale: int
    box: tuple                           # 見本のコマでの枠（左・上・幅・高さ）
    used: list                           # 使ったコマの番号
    blur: float                          # 読んだレンズのぼけ（px）
    hold: float                          # 決めた、なめらかさの重み
    noise: float                         # 1 コマの雑音（0〜255）
    worth: float                         # 意味のある拡大の倍率
    told: tuple = ()                     # 見せていないコマを言い当てた時の外れ（1 コマの拡大・直した絵）
    places: list = field(default_factory=list)


def grey(a: np.ndarray) -> np.ndarray:
    return np.float32(a) @ LUMA if a.ndim == 3 else np.float32(a)


# ── 追う ─────────────────────────────────────────────
def _slope(m):
    return cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3, scale=.125), cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3, scale=.125)


def fit(model: np.ndarray, k: float, corner, sure: np.ndarray, frame: np.ndarray, N: np.ndarray, turns: int = 12, far: bool = True):
    """frame の画素 → 見本の画素 の動き N（2×3）を直す。model：見本の細かい絵（k 倍、corner から。もう写りと同じだけぼかしてある）。sure：重み（model と同じ形）。
    返す物：N・残りの外れ・使えた重みの割合"""
    h, w = frame.shape
    H, W = model.shape
    gx, gy = _slope(model)
    whole = float(sure.sum()) / k ** 2
    N = N.copy()
    was, out = np.inf, (N, np.inf, 0.)
    for _ in range(turns):
        M = cv2.invertAffineTransform(N)                                 # 物が写っているあたりだけを見る
        ends = np.float64([[0, 0, 1], [W / k, 0, 1], [0, H / k, 1], [W / k, H / k, 1]])
        ends[:, :2] += corner
        q = ends @ M.T
        x0, y0 = np.clip(np.floor(q.min(0)).astype(int), 0, (w, h))
        x1, y1 = np.clip(np.ceil(q.max(0)).astype(int) + 1, 0, (w, h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return out
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        X, Y = (np.float32(((N[i, 0] * xx + N[i, 1] * yy + N[i, 2]) - corner[i] + .5) * k - .5) for i in (0, 1))
        get = lambda a: cv2.remap(a, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)          # noqa: E731, B023
        m, ax, ay, s = (get(a) for a in (model, gx, gy, sure))
        y = frame[y0:y1, x0:x1]
        if s.sum() < .3 * whole * max(abs(np.linalg.det(M[:, :2])), .05):
            return out
        t = s / s.sum()
        my, mm = float((t * y).sum()), float((t * m).sum())
        gain = float(np.clip((t * (y - my) * (m - mm)).sum() / max((t * (m - mm) ** 2).sum(), 1e-6), .5, 2.))
        r = y - my - gain * (m - mm)
        size = 1.4826 * float(np.median(np.abs(r[s > .3]))) + .5 if (s > .3).any() else 1.
        t = s / (1 + (r / (3 * size)) ** 2) ** 2                         # 別の動きをする所（背景・隠れた所）は、軽くする
        cost = float(np.sqrt((t * r ** 2).sum() / t.sum()))
        if cost < out[1]:
            out = (N.copy(), cost, float(t.sum() / max(s.sum(), 1e-9)))
        cx, cy = xx - (x0 + x1) / 2, yy - (y0 + y1) / 2
        unit = max(x1 - x0, y1 - y0) / 2
        J = [ax, ay] if far and _ < 3 else [ax, ay, ax * cx / unit, ax * cy / unit, ay * cx / unit, ay * cy / unit]
        J = np.stack([j.ravel() for j in J], 1) * gain * k
        J = np.concatenate([J, np.ones((J.shape[0], 1), np.float32)], 1)
        A = J.T @ (J * t.ravel()[:, None])
        A[np.diag_indices(len(A))] += 1e-4 * np.trace(A) / len(A)
        d = np.linalg.solve(A, J.T @ (t * r).ravel())
        step = np.zeros((2, 3))
        step[:, 2] = np.clip(d[:2], -2, 2)
        if len(d) > 3:
            step[0, :2], step[1, :2] = d[2:4] / unit, d[4:6] / unit
            step[:, 2] -= step[:, :2] @ ((x0 + x1) / 2, (y0 + y1) / 2)
        N = N + step
        if np.abs(d[:-1]).max() < 2e-3 and (len(d) > 3 or not far):
            break
        was = cost
    del was
    return out


def follow(frames, at: int, box, reach: int):
    """見本のコマの枠の物を、前と後ろへ 1 コマずつ追う。返す物：{コマ: (N, 外れ, 割合)}"""
    x, y, w, h = box
    g = grey(frames(at))
    m = cv2.resize(cv2.GaussianBlur(g, (0, 0), .7)[y:y + h, x:x + w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    v, u = np.mgrid[:h * 2, :w * 2]
    sure = np.float32(np.exp(-2 * (((u + .5) / w - 1) ** 4 + ((v + .5) / h - 1) ** 4)))                   # まん中ほど重く
    out = {at: (np.float64([[1, 0, 0], [0, 1, 0]]), 0., 1.)}
    for way in (1, -1):
        N, before = out[at][0], None
        for i in range(1, reach + 1):
            f = frames(at + way * i)
            if f is None:
                break
            f = cv2.GaussianBlur(grey(f), (0, 0), .7)
            guess = N if before is None else N + (N - before)            # 同じ速さで動いているとして、当たりを付ける
            best = min((fit(m, 2, (x, y), sure, f, q) for q in ((guess, N) if before is not None else (N,))), key=lambda r: r[1])
            if not np.isfinite(best[1]) or best[2] < .35:
                break
            before, N = N, best[0]
            out[at + way * i] = best
    return out


# ── 解く ─────────────────────────────────────────────
class Lens:
    """見本の細かい絵 → 全部のコマの画素。と、その正確な逆向き（転置）"""
    def __init__(self, places: list, spans: list, k: int, corner, size, blur: float):
        """places：コマの画素 → 見本の画素（2×3）。spans：コマごとの、計算する画素の場所（(n, 2)：横・縦）"""
        self.size, self.k = size, k
        H, W = size
        self.pad = p = 2 * k
        self.full = FT.next_fast_len(H + 2 * p), FT.next_fast_len(W + 2 * p)
        fy, fx = np.fft.fftfreq(self.full[0])[:, None], np.fft.rfftfreq(self.full[1])[None]
        big = np.array([np.sqrt(abs(np.linalg.det(N[:, :2]))) for N in places])
        kind = np.rint(np.log(big) / np.log(STEP)).astype(int)
        self.parts = []
        self.where = np.zeros(len(places), int)
        for c in np.unique(kind):
            here = np.flatnonzero(kind == c)
            s = float(np.exp(np.log(big[here]).mean())) * k
            see = np.float32(np.sinc(fy * s) * np.sinc(fx * s) * np.exp(-2 * (np.pi * blur * s) ** 2 * (fy ** 2 + fx ** 2)))
            rows, cols, vals, n = [], [], [], 0
            for j in here:
                q = spans[j]
                X, Y = (((places[j][i, 0] * q[:, 0] + places[j][i, 1] * q[:, 1] + places[j][i, 2]) - corner[i] + .5) * k - .5 + p for i in (0, 1))
                x0, y0 = np.floor(X).astype(int), np.floor(Y).astype(int)
                a, b = X - x0, Y - y0
                for dx, dy, v in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
                    rows.append(np.arange(len(q)) + n)
                    cols.append(np.clip(y0 + dy, 0, self.full[0] - 1) * self.full[1] + np.clip(x0 + dx, 0, self.full[1] - 1))
                    vals.append(v)
                n += len(q)
            G = SP.csr_matrix((np.float32(np.concatenate(vals)), (np.concatenate(rows), np.concatenate(cols))), (n, self.full[0] * self.full[1]))
            self.parts.append((here, see, G, G.T.tocsr()))
        order = np.concatenate([p[0] for p in self.parts])
        self.order, self.long = order, [len(spans[j]) for j in order]

    def wide(self, x):                                                   # 端は、同じ色が続くとする
        p = self.pad
        return np.pad(x, ((p, self.full[0] - self.size[0] - p), (p, self.full[1] - self.size[1] - p), (0, 0)), mode="edge")

    def narrow(self, a):
        p, (H, W) = self.pad, self.size
        a = a.copy()
        a[p] += a[:p].sum(0)
        a[p + H - 1] += a[p + H:].sum(0)
        a = a[p:p + H]
        a[:, p] += a[:, :p].sum(1)
        a[:, p + W - 1] += a[:, p + W:].sum(1)
        return a[:, p:p + W]

    def go(self, x):
        X = FT.rfft2(self.wide(x), axes=(0, 1))
        return np.concatenate([G @ FT.irfft2(X * see[..., None], self.full, axes=(0, 1)).reshape(-1, x.shape[2]) for _, see, G, _ in self.parts])

    def back(self, r):
        out, n = 0, 0
        for _, see, G, T in self.parts:
            a = (T @ r[n:n + G.shape[0]]).reshape(*self.full, -1)
            out = out + FT.rfft2(a, axes=(0, 1)) * see[..., None]
            n += G.shape[0]
        return self.narrow(FT.irfft2(out, self.full, axes=(0, 1)))

    def lined(self, parts: list):
        """コマごとの物を、go と同じ並びに"""
        return np.concatenate([parts[j] for j in self.order])


def _rough(x):
    """なめらかさ：となりとの差を小さくする向き"""
    out = np.zeros_like(x)
    dy, dx = np.diff(x, axis=0), np.diff(x, axis=1)
    out[:-1] -= dy
    out[1:] += dy
    out[:, :-1] -= dx
    out[:, 1:] += dx
    return out


def solve(lens: Lens, y: np.ndarray, w: np.ndarray, hold: float, x: np.ndarray, turns: int = 30) -> np.ndarray:
    """w：画素ごとの重み（1 が、ふつうの雑音）。hold：なめらかさの重み"""
    w = w[:, None]
    # 同じ場所を何度も写した分、効き方が変わらないように、画素 1 つあたりにそろえる
    A = lambda v: lens.back(w * lens.go(v)) + hold * _rough(v)           # noqa: E731
    r = lens.back(w * (y - lens.go(x))) - hold * _rough(x)
    p, rr = r.copy(), float((r * r).sum())
    end = 1e-7 * rr
    x = x.copy()
    for _ in range(turns):
        q = A(p)
        a = rr / max(float((p * q).sum()), 1e-20)
        x += np.float32(a) * p
        r -= np.float32(a) * q
        new = float((r * r).sum())
        if new < end:
            break
        p = r + np.float32(new / rr) * p
        rr = new
    return x


# ── まとめる ─────────────────────────────────────────────
YUV = np.float32([[.299, .587, .114], [-.1687, -.3313, .5], [.5, -.4187, -.0813]])
RGB = np.float32(np.linalg.inv(YUV))
TINT = 6.                  # 色味は、明るさよりこの倍なめらかだとする（動画は、色味を半分の細かさでしか持っていない）


def _spans(places, ids, box, size, frames_shape):
    """コマごとの、枠の中を写した画素の場所"""
    x, y, w, h = box
    out = []
    for N in places:
        M = cv2.invertAffineTransform(N)
        q = np.float64([[a, b, 1] for a in (x - 2, x + w + 2) for b in (y - 2, y + h + 2)]) @ M.T
        lo = np.maximum(np.ceil(q.min(0)).astype(int), 0)
        hi = np.minimum(np.floor(q.max(0)).astype(int), (frames_shape[1] - 1, frames_shape[0] - 1))
        g = np.mgrid[lo[1]:max(hi[1] + 1, lo[1]), lo[0]:max(hi[0] + 1, lo[0])].reshape(2, -1)[::-1].T
        u = g @ N[:, :2].T + N[:, 2]
        out.append(g[(u[:, 0] >= x - 3) & (u[:, 0] <= x + w + 2) & (u[:, 1] >= y - 3) & (u[:, 1] <= y + h + 2)])
    return out


class Job:
    """1 つの物を、決まった動きで解く"""
    def __init__(self, frames, ids, places, box, k):
        self.frames, self.ids, self.places, self.box, self.k = frames, list(ids), list(places), box, k
        x, y, w, h = box
        self.corner, self.size = (x - ROOM, y - ROOM), ((h + 2 * ROOM) * k, (w + 2 * ROOM) * k)
        first = frames(self.ids[0])
        self.spans = _spans(self.places, self.ids, box, self.size, first.shape)
        self.seen = [np.float32(frames(i)[q[:, 1], q[:, 0]]) @ YUV.T for i, q in zip(self.ids, self.spans)]
        self.weigh = [np.ones(len(q), np.float32) for q in self.spans]

    def lens(self, which, blur):
        L = Lens([self.places[j] for j in which], [self.spans[j] for j in which], self.k, self.corner, self.size, blur)
        return L, L.lined([self.seen[j] for j in which]), L.lined([self.weigh[j] for j in which])

    def solve(self, which, blur, hold, x, turns=30, lens=None):
        L, y, w = lens or self.lens(which, blur)
        n = len(which)
        out = [solve(L, y[:, c:c + 1], w, hold * n * (1 if c == 0 else TINT), x[..., c:c + 1], turns) for c in range(3)]
        return np.concatenate(out, 2)

    def parts(self, lens, flat, which):
        """go の並びを、コマごとに分ける"""
        cut = np.cumsum([0] + lens.long)
        return {which[j]: flat[cut[i]:cut[i + 1]] for i, j in enumerate(lens.order)}

    def left(self, L, y, x):
        """コマごとの外れ（明るさ）を、コマの上でならした物と、見本の細かい絵の上に集めた物"""
        r = y[:, 0] - L.go(x[..., :1])[:, 0]
        return r

    def onto(self, L, v):
        """画素ごとの値を、見本の絵の上に集めて平均する"""
        one = L.back(np.ones((len(v), 1), np.float32))
        return (L.back(np.float32(v)[:, None]) / np.maximum(one, 1e-3 * float(one.max())))[..., 0]


def alike(a: np.ndarray, b: np.ndarray, k: int, sure: np.ndarray, both: bool) -> float:
    """2 枚が一致する、いちばん細かい波（コマの 1 px あたりの波の数）。both：別々に作った半分ずつ（合わせた絵の確かさに直す）"""
    h, w = a.shape
    soft = np.outer(np.hanning(h + 2)[1:-1], np.hanning(w + 2)[1:-1]) ** .5 * sure
    level = lambda v: (v - (v * soft).sum() / soft.sum()) * soft         # noqa: E731
    A, B = FT.rfft2(level(a)), FT.rfft2(level(b))
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]) * k
    step = max(.05, 1.5 * k / min(h, w))
    r = np.rint(f / step).astype(int)
    total = lambda v: np.bincount(r.ravel(), v.ravel())                  # noqa: E731
    c = total((A * B.conj()).real) / np.maximum(np.sqrt(total(np.abs(A) ** 2) * total(np.abs(B) ** 2)), 1e-9)
    if both:
        c = 2 * np.maximum(c, 0) / (1 + np.maximum(c, 0))
    n = int(.5 * k / step)
    bad = np.flatnonzero(c[1:n + 1] < HALF)
    return float((bad[0] + .5) * step if len(bad) else .5 * k)


HALF = .7                  # 一致がこれより低い細かさは、「ある」と言わない


def enlarge(frames, at: int, box, scale: int = 4, reach: int = 30, say=None) -> Shot:
    """frames(i) → (縦, 横, 3) 0〜255 か、無ければ None。at：見本のコマ。box：その中の物の枠（左・上・幅・高さ）"""
    say = say or (lambda t: None)
    first = frames(at)
    if first is None:
        raise CameraError("見本のコマがありません")
    H, W = first.shape[:2]
    x, y, w, h = (int(v) for v in box)
    if not (0 <= x and 0 <= y and x + w <= W and y + h <= H and w >= 12 and h >= 12):
        raise CameraError(f"枠が画面（{W}×{H}）からはみ出ているか、小さすぎます（12 px 以上）")
    if not 2 <= scale <= 8:
        raise CameraError("倍率は 2〜8 です")
    say("前後のコマで、物を追っています")
    road = follow(frames, at, (x, y, w, h), reach)
    ids = sorted(road)
    if len(ids) < 4:
        raise CameraError("物を追えたコマが 4 コマありません（枠を物に合わせるか、見本のコマを変えてください）")
    k = min(scale, 4)
    places = [road[i][0] for i in ids]
    corner = x - ROOM, y - ROOM
    size = (h + 2 * ROOM) * k, (w + 2 * ROOM) * k

    def plain(k):
        X, Y = np.meshgrid((np.arange((w + 2 * ROOM) * k) + .5) / k - .5 + corner[0], (np.arange((h + 2 * ROOM) * k) + .5) / k - .5 + corner[1])
        return cv2.remap(np.float32(first), np.float32(X), np.float32(Y), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    start = np.float32(plain(k) @ YUV.T)
    inside = np.zeros(size, np.float32)
    inside[ROOM * k:-ROOM * k, ROOM * k:-ROOM * k] = 1
    blur, hold, sure = .6, .03, None
    say(f"{len(ids)} コマを追えました。ぼけの幅と、戻す強さを決めています")
    for turn in range(2):
        J = Job(frames, ids, places, (x, y, w, h), k)
        every = list(range(len(ids)))
        L = J.lens(every, blur)
        X = J.solve(every, blur, hold, start, 15, L)
        r = J.left(L[0], L[1], X)
        noise = 1.4826 * float(np.median(np.abs(r))) + .3
        wrong = np.sqrt(np.maximum(cv2.GaussianBlur(J.onto(L[0], r ** 2), (0, 0), 1. * k), 0))
        sure = np.float32(1 / (1 + (wrong / (3 * noise)) ** 4)) * inside                        # 背景のように、別の動きをする所は小さい
        see = X[..., 0]                                                  # 直した絵を、写りと同じだけぼかして、動きを読み直す
        fy, fx = np.fft.fftfreq(size[0])[:, None] * k, np.fft.rfftfreq(size[1])[None] * k
        model = np.float32(FT.irfft2(FT.rfft2(see) * np.sinc(fy) * np.sinc(fx) * np.exp(-2 * (np.pi * blur) ** 2 * (fy ** 2 + fx ** 2)), size))
        new = [fit(model, k, corner, sure, grey(frames(i)), N, 8, far=False) for i, N in zip(ids, places)]
        old = float(np.median([q[1] for q in new]))
        keep = [j for j, q in enumerate(new) if np.isfinite(q[1]) and q[1] < 2.5 * old and q[2] > .4 or ids[j] == at]
        ids, places = [ids[j] for j in keep], [new[j][0] if np.isfinite(new[j][1]) else places[j] for j in keep]
        # 決める：半分で作って、残りの半分を言い当てる
        J = Job(frames, ids, places, (x, y, w, h), k)
        a, b = list(range(0, len(ids), 2)), list(range(1, len(ids), 2))
        table = {}
        for q in BLURS:
            La, Lb = J.lens(a, q), J.lens(b, q)
            weigh = Lb[0].go(sure[..., None])[:, 0].clip(0)
            Z = start[..., :1]
            for g in HOLDS[::-1]:
                Z = solve(La[0], La[1][:, :1], La[2], g * len(a), Z, 12)
                e = np.abs(Lb[0].go(Z)[:, 0] - Lb[1][:, 0])
                e = np.minimum(e, 4 * noise + 4)
                table[q, float(g)] = float(np.sqrt((weigh * e ** 2).sum() / weigh.sum()))
        blur, hold = min(table, key=table.get)
    say(f"ぼけ {blur} px・重み {hold:g} に決めました。仕上げています")
    J = Job(frames, ids, places, (x, y, w, h), k)
    every = list(range(len(ids)))
    halves = [solve(q[0], q[1][:, :1], q[2], hold * len(p), start[..., :1], 25)[..., 0] for p in (a, b) for q in (J.lens(p, blur),)]
    fine = alike(*halves, k, sure, True)
    # 物差し：答えの分かる絵を、同じ動き・同じぼけ・同じ雑音で写して、戻るかを見る
    rng = np.random.default_rng(0)
    L = J.lens(every, blur)
    test = cv2.GaussianBlur(np.float32(rng.normal(0, 1, size)), (0, 0), .5)
    test = test / test.std() * max(float(X[..., 0][sure > .5].std()) if (sure > .5).any() else 20., 5.)
    shot = L[0].go(test[..., None]) + np.float32(rng.normal(0, noise, (len(L[1]), 1)))
    ruler = alike(solve(L[0], shot, L[2], hold * len(every), np.zeros((*size, 1), np.float32), 40)[..., 0], test, k, sure, False)
    if scale != k:
        k2, J2 = scale, Job(frames, ids, places, (x, y, w, h), scale)
        start, sure2 = np.float32(plain(k2) @ YUV.T), cv2.resize(sure, None, fx=k2 / k, fy=k2 / k, interpolation=cv2.INTER_LINEAR)
        out, sure, k = J2.solve(every, blur, hold * (k2 / k) ** 0, start, 40), sure2, k2
    else:
        out = J.solve(every, blur, hold, start, 40, L)
    single = plain(k)
    s = cv2.GaussianBlur(np.clip(sure * 1.6 - .3, 0, 1), (0, 0), .5 * k)[..., None]
    out = out @ RGB.T * s + single * (1 - s)
    cut = np.s_[ROOM * k:-ROOM * k, ROOM * k:-ROOM * k]
    return Shot(np.clip(out, 0, 255)[cut], np.clip(single, 0, 255)[cut], k, (x, y, w, h), ids, blur, hold, noise, 2 * min(fine, ruler), (fine, ruler), places)
