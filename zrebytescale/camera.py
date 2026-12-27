"""監視カメラのような、画素の粗い動画から、動く物を 1 つ選んで、細かく直す。

  1. 追う     見本のコマの枠の中の物を、前後のコマで追いかける（ずれ・大きさ・傾き。広角の端では、曲がりも。画素より細かく）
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

from . import proof

LUMA = np.float32((.299, .587, .114))
ROOM = 6                   # px：枠のまわりに、余分に計算する幅
BLURS = .45, .6, .75, .9, 1.2                      # px：試す、レンズのぼけ（本物の動画は、形の変わり方の分だけ狭く読みがちなので、.45 から）
HOLDS = .3, .1, .03, .01                           # 試す、なめらかさの重み（これより小さいと、画素の格子の縞と、縁の暗いふちが出る）
EDGE = 4.                  # 0〜255（目で見る明るさ）：となりとの差がこれより大きい所は、縁とみて、ならす力を弱める
EASE = .25                 # 暗い所ほど、同じ光の差が目には大きく見える。その効き方の上限を決める、明るさ（0〜1）
TONE = 2.2                 # 画面の明るさ → 光の強さ。ぼけは、光の強さの上で起きる
BEND = .97                 # 曲がった動きは、見せていないコマの外れがこの割合より小さくなる時だけ使う
HALF = .7                  # 一致がこれより低い細かさは、「ある」と言わない
CALM = .3                  # 食い違いの小さい方から、この割合の所を、雑音だけの所とみなす
GENTLE = .03               # ほとんど動かない物では、なめらかさの重みをこれより小さくしない（同じ誤りが何コマにも出て、当てになる物に見える）
THIN = .25                 # 支えるコマが少ない時の、なめらかさの重みの下限（これ ÷ コマ数）。少ないコマで弱くならすと、面がでこぼこになる
STILL = 8                  # 物が写った場所がこれより少なければ、止まっているとみなす（細かさは増えない）
APART = .5                 # px：物がこれだけ動くと、圧縮や画素の誤りが、別の出方になるとみなす
TURNS = 12                 # 1 回の解き直しで、くり返す回数（設定を決める時と、仕上げで、同じにする）
DOUBT = 1.01               # 見せていないコマの外れが、いちばん良い物のこの倍までなら、1 つ広いぼけも、本当かもしれないとみなす
NEAR = 7                   # 見本に近い方から、このコマ数で土台を作る（動く物は、向きが変わると形も変わる）
TRUST = 2.                 # 土台との食い違いが、雑音のこの倍になった所は、重さを半分にする
SHARE = .5                 # いちばん支えの厚い所に比べて、この割合に届かない所（背景など）も、同じ
FEW = 3.                   # 重さを足して、このコマ分に届かない所は、重ねが効いていないとみなす
MILD = 4.                  # px：これより大まかな明るさと色は、見本のコマに合わせる（日なたから日陰に入る車は、コマごとに明るさが変わる）
CAREFUL = .85              # 知らせる倍率に掛ける、控えめの分（本物の車で、答えより大きめに出た分）
STEP = 1.06                # 大きさがこの比だけ違うコマは、別のぼけとして扱う


class CameraError(ValueError):
    pass


@dataclass
class Shot:
    picture: np.ndarray                  # (h*k, w*k, 3) 0〜255：枠の中の、直した絵
    single: np.ndarray                   # 見本のコマを、そのまま拡大した絵
    off_map: np.ndarray                  # (h*k, w*k)：もう一度ぼかして、元のコマと比べた食い違い。1 を超えた所は、雑音では説明できない
    sure: np.ndarray                     # (h*k, w*k) 0〜1：同じ動きをしていて、重ねが効いた所
    scale: int
    box: tuple                           # 見本のコマでの枠（左・上・幅・高さ）
    used: list                           # 使ったコマの番号
    blur: float                          # 読んだレンズのぼけ（px）
    hold: float                          # 決めた、なめらかさの重み
    noise: float                         # 1 コマの雑音（0〜255）
    worth: float                         # 意味のある拡大の倍率（コマの画素の細かさを 1 として）
    told: dict = field(default_factory=dict)      # その内訳
    ways: list = field(default_factory=list)      # コマの画素 → 見本の画素


@dataclass
class Way:
    """コマの画素 → 見本の画素 の動き。N：まっすぐな分（2×3）。Q：曲がりの分（2×3。mid を中心に unit で割った x²・xy・y² に掛ける）"""
    N: np.ndarray
    Q: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))
    mid: tuple = (0., 0.)
    unit: float = 1.

    def __call__(self, x, y):
        a, b = (x - self.mid[0]) / self.unit, (y - self.mid[1]) / self.unit
        return tuple(self.N[i, 0] * x + self.N[i, 1] * y + self.N[i, 2] + self.Q[i, 0] * a * a + self.Q[i, 1] * a * b + self.Q[i, 2] * b * b for i in (0, 1))


YUV = np.float32([[.299, .587, .114], [-.1687, -.3313, .5], [.5, -.4187, -.0813]])
RGB = np.float32(np.linalg.inv(YUV))


def light(a):
    return np.float32(np.clip(np.float32(a) / 255, 0, 1) ** TONE * 255)


def shown(a):
    return np.float32(np.clip(np.float32(a) / 255, 0, 1) ** (1 / TONE) * 255)


def grey(a: np.ndarray) -> np.ndarray:
    return np.float32(a) @ LUMA if a.ndim == 3 else np.float32(a)


def tinted(a: np.ndarray) -> np.ndarray:
    """画面の色 → 明るさと色味（3 枚）。赤い車と灰色の道路は、明るさだけでは見分けられない"""
    return np.float32(a) @ YUV.T


def seen_as(v: np.ndarray) -> np.ndarray:
    """光の強さの上の明るさと色味 → 画面の上の明るさと色味"""
    return tinted(shown(v @ RGB.T))


# ── 追う ─────────────────────────────────────────────
def _slope(m):
    return cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3, scale=.125), cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3, scale=.125)


def fit(model: np.ndarray, k: float, corner, sure: np.ndarray, frame: np.ndarray, way: Way, turns: int = 12, far: bool = True, bend: bool = False):
    """frame の画素 → 見本の画素 の動きを直す。model：見本の細かい絵（k 倍、corner から。もう写りと同じだけぼかした、画面の上の明るさと色味）。sure：重み（model と同じ形）。
    返す物：動き・残りの外れ・使えた重みの割合"""
    h, w = frame.shape[:2]
    H, W = model.shape[:2]
    gx, gy = _slope(model)
    whole = float(sure.sum()) / k ** 2
    out = (way, np.inf, 0.)
    for turn in range(turns):
        M = cv2.invertAffineTransform(way.N)                             # 物が写っているあたりだけを見る
        ends = np.float64([[0, 0, 1], [W / k, 0, 1], [0, H / k, 1], [W / k, H / k, 1]])
        ends[:, :2] += corner
        q = ends @ M.T
        x0, y0 = np.clip(np.floor(q.min(0)).astype(int), 0, (w, h))
        x1, y1 = np.clip(np.ceil(q.max(0)).astype(int) + 1, 0, (w, h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            break
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        X, Y = (np.float32((v - c + .5) * k - .5) for v, c in zip(way(xx, yy), corner))
        m, ax, ay, s = (cv2.remap(a, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for a in (model, gx, gy, sure))
        y = frame[y0:y1, x0:x1]
        if s.sum() < .3 * whole * max(abs(np.linalg.det(M[:, :2])), .05):
            break
        t = (s / s.sum())[..., None]
        my, mm = (t * y).sum((0, 1)), (t * m).sum((0, 1))
        gain = np.ones(3, np.float32)                                    # 強さの違いは、明るさだけに認める
        gain[0] = np.clip((t * (y - my) * (m - mm))[..., 0].sum() / max(float((t * (m - mm) ** 2)[..., 0].sum()), 1e-6), .5, 2.)
        r = y - my - gain * (m - mm)
        e = np.sqrt((r ** 2).sum(2))
        size = 1.4826 * float(np.median(e[s > .3])) + .5 if (s > .3).any() else 1.
        t = s / (1 + (e / (3 * size)) ** 2) ** 2                         # 別の動きをする所（背景・隠れた所）は、軽くする
        cost = float(np.sqrt((t * e ** 2).sum() / t.sum()))
        if cost < out[1]:
            out = (way, cost, float(t.sum() / max(s.sum(), 1e-9)))
        mid, unit = ((x0 + x1) / 2, (y0 + y1) / 2), max(x1 - x0, y1 - y0) / 2
        if bend:                                                         # 曲がりの中心は、はじめに決めた所のまま
            if way.unit == 1.:
                way = Way(way.N, way.Q, mid, unit)
            mid, unit = way.mid, way.unit
        a, b = np.float32((xx - mid[0]) / unit), np.float32((yy - mid[1]) / unit)
        terms = [np.ones_like(a)] + ([] if far and turn < 3 else [a, b]) + ([a * a, a * b, b * b] if bend else [])
        n, A, z = len(terms), 0, 0
        for c in range(3):
            J = np.stack([(g[..., c] * v).ravel() for v in terms for g in (ax, ay)] + [np.full(a.size, float(c == i), np.float32) for i in range(3)], 1)
            J[:, :-3] *= gain[c] * k
            K = J * t.ravel()[:, None]
            A, z = A + K.T @ J, z + K.T @ r[..., c].ravel()
        stiff = np.full(len(A), 1e-4)
        if n == 6:
            stiff[6:12] = 1e-2
        A[np.diag_indices(len(A))] += stiff * np.trace(A) / len(A)
        d = np.linalg.solve(A, z)[:-3].reshape(n, 2).T
        N, Q = way.N.copy(), way.Q.copy()
        N[:, 2] += np.clip(d[:, 0], -2, 2)
        if n >= 3:
            N[:, :2] += d[:, 1:3] / unit
            N[:, 2] -= d[:, 1:3] @ mid / unit
        if n == 6:
            Q += d[:, 3:6]
        way = Way(N, Q, way.mid, way.unit)
        if np.abs(d).max() < 2e-3 and (n > 1 or not far):
            break
    return out


def _moving(frames, at: int, box, reach: int):
    """枠の中（2 倍の大きさ）の、止まった背景と違う所の重さ。道の模様や影の境ではなく、動く物を追うため。
    物も背景も止まっている時・カメラごと動く時は、どこも同じ重さ。
    返す物：重さ・背景（画面の上の明るさと色味。分からない時は None）"""
    x, y, w, h = box
    near = [f for f in (frames(at + int(i)) for i in np.unique(np.rint(np.linspace(-reach, reach, 11)))) if f is not None]
    one = np.ones((h * 2, w * 2), np.float32)
    if len(near) < 5:
        return one, None
    back = np.median(np.stack(near), 0)
    gap = np.abs(np.float32(frames(at)) - back).max(2)
    gap = cv2.GaussianBlur(np.float32(gap), (0, 0), 1)
    low = np.median(gap)
    apart = np.float32(np.clip(gap / (4 * low + 6) - 1, 0, 1))
    apart = cv2.GaussianBlur(cv2.dilate(apart, np.ones((3, 3), np.uint8)), (0, 0), 1)[y:y + h, x:x + w]
    if not .1 < apart.mean() < .95:
        return one, None
    return cv2.resize(.05 + .95 * apart, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR), cv2.GaussianBlur(tinted(back), (0, 0), .7)


def _leaps(m, sure, frame, box, many: int = 3) -> list:
    """最初の 1 歩の当たり：となりのコマで、物がよく合う所をいくつか"""
    x, y, w, h = box
    far = max(4, min(w, h) // 3)
    big = cv2.copyMakeBorder(np.float32(frame), far, far, far, far, cv2.BORDER_REPLICATE)[y:y + h + 2 * far, x:x + w + 2 * far]
    small, heavy = (cv2.resize(np.float32(v), (w, h), interpolation=cv2.INTER_AREA) for v in (m, sure))
    miss = cv2.matchTemplate(big, small, cv2.TM_SQDIFF, mask=np.dstack([heavy] * 3))
    out = []
    for _ in range(many):
        v, u = np.unravel_index(int(np.argmin(miss)), miss.shape)
        out.append(Way(np.float64([[1, 0, far - u], [0, 1, far - v]])))
        miss[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = np.inf
    return out


def follow(frames, at: int, box, reach: int):
    """見本のコマの枠の物を、前と後ろへ 1 コマずつ追う。返す物：{コマ: (動き, 外れ, 割合)}"""
    x, y, w, h = box
    g = tinted(frames(at))
    m = cv2.resize(cv2.GaussianBlur(g, (0, 0), .7)[y:y + h, x:x + w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    v, u = np.mgrid[:h * 2, :w * 2]
    sure = np.float32(np.exp(-2 * (((u + .5) / w - 1) ** 4 + ((v + .5) / h - 1) ** 4)))                   # まん中ほど重く
    apart, back = _moving(frames, at, box, reach)
    sure = sure * apart
    out = {at: (Way(np.float64([[1, 0, 0], [0, 1, 0]])), 0., 1.)}

    def empty(f, q):
        """見つけたという場所が、見本の物より、だれもいない背景に似ているか（道の模様に張りついた迷子）"""
        if back is None:
            return False
        A = cv2.invertAffineTransform(q[0].N) @ np.float64([[.5, 0, x - .25], [0, .5, y - .25], [0, 0, 1]])                # 見本（2 倍）の画素 → コマの画素
        gap = cv2.warpAffine(f - back, A, (w * 2, h * 2), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        t = sure * cv2.warpAffine(np.ones(f.shape[:2], np.float32), A, (w * 2, h * 2), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        return float(np.sqrt((t * (gap ** 2).sum(2)).sum() / max(float(t.sum()), 1e-6))) < q[1]

    for way in (1, -1):
        N, before, lost = out[at][0], None, 0
        for i in range(1, reach + 1):
            f = frames(at + way * i)
            if f is None:
                break
            f = cv2.GaussianBlur(tinted(f), (0, 0), .7)
            guess = N if before is None else Way(2 * N.N - before.N)     # 同じ速さで動いているとして、当たりを付ける
            tries = [fit(m, 2, (x, y), sure, f, q) for q in ((guess, N) if before is not None else (N, *_leaps(m, sure, f, box)))]
            best = min(tries, key=lambda r: r[1])
            before, N = N, best[0]
            if np.isfinite(best[1]) and best[2] >= .35 and not empty(f, best):
                out[at + way * i], lost = best, 0
                continue
            N, lost = guess, lost + 1
            if lost > 2:                               # 2 コマまでは、同じ速さで進んだとして待つ
                break
    return out


# ── 解く ─────────────────────────────────────────────
class Lens:
    """見本の細かい絵 → 全部のコマの画素。と、その正確な逆向き（転置）"""
    def __init__(self, places: list, spans: list, k: int, corner, size, blur: float):
        """places：コマの画素 → 見本の画素。spans：コマごとの、計算する画素の場所（(n, 2)：横・縦）"""
        self.size, self.k = size, k
        H, W = size
        self.pad = p = 2 * k
        self.full = FT.next_fast_len(H + 2 * p), FT.next_fast_len(W + 2 * p)
        fy, fx = np.fft.fftfreq(self.full[0])[:, None], np.fft.rfftfreq(self.full[1])[None]
        big = np.array([np.sqrt(abs(np.linalg.det(v.N[:, :2]))) for v in places])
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
                X, Y = ((v - c + .5) * k - .5 + p for v, c in zip(places[j](*q.T.astype(float)), corner))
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


def solve(lens: Lens, y: np.ndarray, hold: float, x: np.ndarray, seen: np.ndarray | None = None, turns: int = TURNS, rounds: int = 2,
          weigh=1.) -> np.ndarray:
    """x から始めて、全部のコマを説明できる絵へ（共役勾配法）。hold：なめらかさの重み（コマの数を掛けた物）。縁のある所は、ならす力を弱めて解き直す。
    seen：明るさの絵（なめらかさは、目で見る明るさの上で量る。None なら、光の強さのまま）。weigh：画素ごとの、当てにする重さ"""
    x = np.float32(x).copy()
    ease = 1.
    if seen is not None:                                                 # 光の差 → 目で見る明るさの差
        ease = np.maximum(cv2.GaussianBlur(shown(seen), (0, 0), lens.k / 2) / 255, EASE)[..., None] ** (1 - TONE) / TONE
    for turn in range(rounds + 1):
        dy, dx = np.diff(x, axis=0, append=x[-1:]) * ease, np.diff(x, axis=1, append=x[:, -1:]) * ease
        slope = np.sqrt((dx ** 2 + dy ** 2).sum(2, keepdims=True) / EDGE ** 2 + 1) if turn else 1.
        q = np.float32(np.broadcast_to(hold * ease ** 2 / slope, x.shape[:2] + (1,)))

        def pull(v):
            a, b = np.diff(v, axis=1, append=v[:, -1:]) * q, np.diff(v, axis=0, append=v[-1:]) * q              # noqa: B023
            out = -a - b
            out[:, 1:] += a[:, :-1]
            out[1:] += b[:-1]
            return out
        r = lens.back(weigh * (y - lens.go(x))) - pull(x)
        p, rr = r.copy(), float((r * r).sum())
        end = 1e-7 * rr
        for _ in range(turns):
            z = lens.back(weigh * lens.go(p)) + pull(p)
            a = rr / max(float((p * z).sum()), 1e-20)
            x += np.float32(a) * p
            r -= np.float32(a) * z
            new = float((r * r).sum())
            if new < end:
                break
            p = r + np.float32(new / rr) * p
            rr = new
    return x


# ── まとめる ─────────────────────────────────────────────
TINT = 6.                  # 色味は、明るさよりこの倍なめらかだとする（動画は、色味を半分の細かさでしか持っていない）


def _spans(ways, box, shape):
    """コマごとの、枠の中を写した画素の場所"""
    x, y, w, h = box
    out = []
    for v in ways:
        M = cv2.invertAffineTransform(v.N)
        q = np.float64([[a, b, 1] for a in (x - 4, x + w + 4) for b in (y - 4, y + h + 4)]) @ M.T
        lo = np.maximum(np.ceil(q.min(0)).astype(int), 0)
        hi = np.minimum(np.floor(q.max(0)).astype(int), (shape[1] - 1, shape[0] - 1))
        g = np.mgrid[lo[1]:max(hi[1] + 1, lo[1]), lo[0]:max(hi[0] + 1, lo[0])].reshape(2, -1)[::-1].T
        a, b = v(*g.T.astype(float))
        out.append(g[(a >= x - 3) & (a <= x + w + 2) & (b >= y - 3) & (b <= y + h + 2)])
    return out


class Job:
    """1 つの物を、決まった動きで解く"""
    def __init__(self, frames, ids, ways, box, k, weigh=None, low=None):
        """weigh：コマごと・画素ごとの、当てにする重さ。low：コマごとの、大まかな明るさと色の違い（光の強さの上）"""
        self.ids, self.ways, self.k = ids, ways, k
        x, y, w, h = box
        self.corner, self.size = (x - ROOM, y - ROOM), ((h + 2 * ROOM) * k, (w + 2 * ROOM) * k)
        self.spans = _spans(ways, box, frames(ids[0]).shape)
        self.seen = [light(frames(i)[q[:, 1], q[:, 0]]) @ YUV.T for i, q in zip(ids, self.spans)]
        self.raw = self.seen
        if low is not None:
            self.seen = [a + b for a, b in zip(self.seen, low)]
        self.weigh = weigh or [np.ones(len(q), np.float32) for q in self.spans]
        self.every = list(range(len(ids)))
        self.halves = self.every[::2], self.every[1::2]

    def lens(self, which, blur):
        L = Lens([self.ways[j] for j in which], [self.spans[j] for j in which], self.k, self.corner, self.size, blur)
        L.weigh = L.lined([self.weigh[j] for j in which])[:, None]
        return L, L.lined([self.seen[j] for j in which])

    def heavy(self, which) -> float:
        """重さを足して、何コマ分か"""
        return max(sum(float(self.weigh[j].mean()) for j in which if len(self.weigh[j])), 1.)

    def colour(self, L, y, hold, x, which=None):
        n = hold * self.heavy(which or self.every)
        return np.concatenate([solve(L, y[:, c:c + 1], n * (1 if c == 0 else TINT), x[..., c:c + 1], x[..., 0], weigh=L.weigh) for c in range(3)], 2)

    def predict(self, sure, noise, start, blurs, holds):
        """半分のコマで作った絵で、残り半分のコマを言い当てた時の外れ：{(ぼけ, 重み): 外れ}"""
        table = {}
        for blur in blurs:
            (A, a), (B, b) = (self.lens(h, blur) for h in self.halves)
            weigh, b = B.go(sure[..., None])[:, 0].clip(0) * B.weigh[:, 0], shown(b[:, 0])
            for hold in holds:
                x = solve(A, a[:, :1], hold * self.heavy(self.halves[0]), start[..., :1], start[..., 0], weigh=A.weigh)
                e = np.minimum(np.abs(shown(B.go(x)[:, 0]) - b), 4 * noise + 4)
                table[blur, hold] = float(np.sqrt((weigh * e ** 2).sum() / weigh.sum()))
        return table


def onto(L: Lens, v: np.ndarray) -> np.ndarray:
    """画素ごとの値を、見本の細かい絵の上に集めて平均する"""
    one = L.back(np.ones((len(v), 1), np.float32))
    return (L.back(np.float32(v)[:, None]) / np.maximum(one, 1e-3 * float(one.max())))[..., 0]


def alike(a: np.ndarray, b: np.ndarray, k: int, sure: np.ndarray, both: bool) -> float:
    """2 枚が一致する、いちばん細かい波を、倍率で言う（1：コマの画素で写せる限界）。both：別々に作った半分ずつ（合わせた絵の確かさに直す）"""
    h, w = a.shape
    soft = np.outer(np.hanning(h + 2)[1:-1], np.hanning(w + 2)[1:-1]) ** .5 * sure
    A, B = (FT.rfft2((v - (v * soft).sum() / max(soft.sum(), 1e-9)) * soft) for v in (a, b))
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]) * k
    step = max(.05, 1.5 * k / min(h, w))
    r = np.rint(f / step).astype(int)
    total = lambda v: np.bincount(r.ravel(), v.ravel())                  # noqa: E731
    c = total((A * B.conj()).real) / np.maximum(np.sqrt(total(np.abs(A) ** 2) * total(np.abs(B) ** 2)), 1e-9)
    if both:
        c = 2 * np.maximum(c, 0) / (1 + np.maximum(c, 0))
    bad = np.flatnonzero(c[1:int(.5 * k / step) + 1] < HALF)
    return 2 * float((bad[0] + .5) * step if len(bad) else .5 * k)


def _flat(spots: np.ndarray, v: np.ndarray) -> np.ndarray:
    """見本のコマの画素ごとの値を、四角い絵に並べる（spots：横・縦）"""
    x, y = spots.T
    out = np.zeros((y.max() - y.min() + 1, x.max() - x.min() + 1), np.float32)
    out[y - y.min(), x - x.min()] = v
    return out


def _places(ways, box, weigh) -> float:
    """物のまん中が写った画素の場所が、何か所に散らばっているか（止まった物は 1）。weigh：コマごとの重さ。1 か所に固まっていれば、少なく数える"""
    x, y, w, h = box
    sums = {}
    for v, q in zip(ways, weigh):
        p = tuple(np.rint(cv2.invertAffineTransform(v.N) @ (x + w / 2, y + h / 2, 1) / APART).astype(int))
        sums[p] = sums.get(p, 0) + q
    q = np.array(list(sums.values()))
    return float(q.sum() ** 2 / (q ** 2).sum())


def enlarge(frames, at: int, box, scale: int = 4, reach: int = 30, say=None) -> Shot:
    """frames(i) → (縦, 横, 3) 0〜255 か、無ければ None。at：見本のコマ。box：その中の物の枠（左・上・幅・高さ）。reach：前と後ろへ、何コマまで使うか"""
    say = say or (lambda t: None)
    first = frames(at)
    if first is None:
        raise CameraError("見本のコマがありません")
    H, W = first.shape[:2]
    x, y, w, h = box = tuple(int(v) for v in box)
    if not (0 <= x and 0 <= y and x + w <= W and y + h <= H and w >= 12 and h >= 12):
        raise CameraError(f"枠が画面（{W}×{H}）からはみ出ているか、小さすぎます（12 px 以上）")
    if not 2 <= scale <= 8:
        raise CameraError("倍率は 2〜8 です")
    say("前後のコマで、物を追っています")
    road = follow(frames, at, box, reach)
    ids = sorted(road)
    if len(ids) < 4:
        raise CameraError("物を追えたコマが 4 コマありません（枠を物に合わせるか、見本のコマを変えてください）")
    ways = [road[i][0] for i in ids]
    k = min(scale, 4)
    corner = x - ROOM, y - ROOM

    def plain(k):
        X, Y = np.meshgrid(*((np.arange((n + 2 * ROOM) * k) + .5) / k - .5 + c for n, c in zip((w, h), corner)))
        return np.clip(cv2.remap(np.float32(first), np.float32(X), np.float32(Y), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, 255)
    start = light(plain(k)) @ YUV.T
    size = start.shape[:2]
    inside = np.zeros(size, np.float32)
    inside[ROOM * k:-ROOM * k, ROOM * k:-ROOM * k] = 1
    fy, fx = np.fft.fftfreq(size[0])[:, None] * k, np.fft.rfftfreq(size[1])[None] * k
    say(f"{len(ids)} コマを追えました。ぼけの幅と、戻す強さを決めています")

    def model(X, blur):                                                  # 写りと同じだけぼかした絵
        see = np.sinc(fy) * np.sinc(fx) * np.exp(-2 * (np.pi * blur) ** 2 * (fy ** 2 + fx ** 2))
        return seen_as(np.float32(FT.irfft2(FT.rfft2(X, axes=(0, 1)) * see[..., None], size, axes=(0, 1))))

    def spread_out(j, J, v, wide):
        """コマの画素ごとの値を、まわりとならす"""
        q = J.spans[j] - J.spans[j].min(0)
        return cv2.GaussianBlur(_flat(J.spans[j], v), (0, 0), wide)[q[:, 1], q[:, 0]]

    def judge(J, X, blur, low=None):
        """土台の絵と比べて、コマごとに、画素ごとの食い違い（まわりとならした物）と、光の強さの上の差"""
        L, _ = J.lens(J.every, blur)
        said, n, wrong, gap = L.go(X), 0, {}, {}
        for j, m in zip(L.order, L.long):
            wrong[j], gap[j] = np.zeros(0, np.float32), np.zeros((0, 3), np.float32)
            if m:
                a, b = said[n:n + m], J.raw[j] + (0 if low is None else low[j])
                e = ((seen_as(a) - seen_as(b)) ** 2).sum(1)
                wrong[j] = np.sqrt(np.maximum(spread_out(j, J, e, 1.5) / np.maximum(spread_out(j, J, np.ones(m, np.float32), 1.5), 1e-6), 0))
                gap[j] = a - J.raw[j]
            n += m
        return [wrong[j] for j in J.every], [gap[j] for j in J.every]

    def trusted(wrong, noise):
        return [np.float32(1 / (1 + (e / (TRUST * noise)) ** 4)) for e in wrong]

    def again(ids, ways, weigh, low, blur, hold, bend):
        """直した絵を作り、当てになる所を見分け、その絵で動きを読み直す"""
        J = Job(frames, ids, ways, box, k, weigh, low)
        close = sorted(J.every, key=lambda j: abs(ids[j] - at))[:NEAR]
        use = close if weigh is None else J.every
        L, seen = J.lens(use, blur)
        X = J.colour(L, seen, hold, start, use)
        base = model(X, blur)
        cover = inside if weigh is None else inside * np.clip(onto(L, L.weigh[:, 0]) * 2, 0, 1)
        new = [fit(base, k, corner, cover, tinted(frames(i)), v, 8, False, bend) for i, v in zip(ids, ways)]
        keep = [j for j, q in enumerate(new) if np.isfinite(q[1]) and q[2] > .3 or ids[j] == at]
        ids, ways = [ids[j] for j in keep], [new[j][0] for j in keep]
        J = Job(frames, ids, ways, box, k)
        wrong, gap = judge(J, X, blur)
        close = sorted(J.every, key=lambda j: abs(ids[j] - at))[:NEAR]
        noise = float(np.quantile(np.concatenate([wrong[j] for j in close]), CALM)) + .3
        low = []                                                         # 大まかな明るさと色の違いは、合っている所だけから読む。そろえないと、画素の格子の縞になる
        for j, t in enumerate(trusted(wrong, noise)):
            t = t if ids[j] != at else np.ones_like(t)
            full = spread_out(j, J, t, MILD)[:, None] + .05 if len(t) else 1.
            low.append(np.stack([spread_out(j, J, gap[j][:, c] * t, MILD) for c in range(3)], 1) / full if len(t) else gap[j])
        wrong, _ = judge(J, X, blur, low)
        J.weigh = [t if i != at else np.ones_like(t) for i, t in zip(ids, trusted(wrong, noise))]
        kept = [j for j in J.every if ids[j] == at or len(J.weigh[j]) and J.weigh[j].mean() > .05]
        ids, ways, weigh, low = ([v[j] for j in kept] for v in (ids, ways, J.weigh, low))
        J = Job(frames, ids, ways, box, k, weigh, low)
        L, _ = J.lens(J.every, blur)
        much = onto(L, L.weigh[:, 0]) * len(ids)                         # 何コマ分が、そこを支えているか
        few = max(FEW, SHARE * float(np.quantile(much[inside > 0], .9)))
        sure = np.float32(np.clip((much - few / 2) / (few / 2), 0, 1)) * inside
        return ids, ways, weigh, low, sure, noise, J
    weigh = low = None
    for _ in range(2):
        ids, ways, weigh, low, sure, noise, J = again(ids, ways, weigh, low, .6, .03, False)
    if len(ids) < 4:
        raise CameraError("同じ物を写したコマが 4 コマありません")
    table = J.predict(sure, noise, start, BLURS[:4], HOLDS[1:])
    blur, hold = min(table, key=table.get)
    straight = again(ids, ways, weigh, low, blur, hold, False)
    curved = again(ids, ways, weigh, low, blur, hold, True)
    tables = [q[-1].predict(sure, straight[-2], start, BLURS, HOLDS) for q in (straight, curved)]
    curve = min(tables[1].values()) < BEND * min(tables[0].values())
    ids, ways, weigh, low, sure, noise, J = curved if curve else straight
    spread = _places(ways, box, [float(v.mean()) if len(v) else 0. for v in weigh])
    least = GENTLE if spread < STILL else min(GENTLE, THIN / J.heavy(J.every))
    table = {q: v for q, v in tables[int(curve)].items() if q[1] >= least}
    blur, hold = min(table, key=table.get)
    say(f"ぼけ {blur} px・重み {hold:g} に決めました。仕上げています")
    # 意味のある倍率 1：半分ずつ別々に作った 2 枚の一致
    halves = [shown(solve(L, v[:, :1], hold * J.heavy(p), start[..., :1], start[..., 0], weigh=L.weigh)[..., 0]) for p in J.halves for L, v in (J.lens(p, blur),)]
    fine = alike(*halves, k, sure, True)
    # 意味のある倍率 2：答えの分かる物差しの絵を、同じ動き・同じぼけ・同じ雑音で写して、戻るか。止まった物の誤りは、何コマ重ねても消えない
    rng = np.random.default_rng(0)
    L, seen = J.lens(J.every, blur)
    X = J.colour(L, seen, hold, start)
    off = seen[:, :1] - L.go(X[..., :1])                                  # 本当に出た食い違いを、コマごとに裏返して使う（圧縮の荒れは、画素ごとにばらばらではない）
    off = off * np.repeat(rng.choice([-1., 1.], len(L.long)), L.long)[:, None]
    test = FT.irfft2(FT.rfft2(np.float32(rng.normal(0, 1, size))) / np.maximum(np.hypot(fy, fx), 2 / min(w, h)), size)        # 本物の絵のように、細かい物ほど弱い
    solid = sure > .5
    test = test / test.std() * max(float(X[..., 0][solid].std()) if solid.any() else 20., 5.)
    test = np.float32(test)
    beside = BLURS[min(BLURS.index(blur) + 1, len(BLURS) - 1)]           # ぼけの読みがはっきりしない時は、1 つ悪い方で見積もる
    could = beside if min(v for (b, _), v in table.items() if b == beside) <= DOUBT * min(table.values()) else blur
    worse, _ = J.lens(J.every, could)
    shot = worse.go(test[..., None]) + np.float32(off * np.sqrt(max(J.heavy(J.every) / spread, 1)))
    ruler = alike(solve(L, shot, hold * J.heavy(J.every), np.zeros((*size, 1), np.float32), None, 3 * TURNS, 0, L.weigh)[..., 0], test, k, sure, False)
    worth = min(CAREFUL * min(fine, ruler), 1. if spread < STILL else np.inf)
    # 検査：直した絵をもう一度ぼかして、元のコマと比べる
    some = np.maximum(onto(L, L.weigh[:, 0]), 1e-3)
    pairs = [[onto(L, v[:, c] * L.weigh[:, 0]) / some for v in (seen_as(L.go(X)), seen_as(seen))] for c in range(3)]
    span = float(np.ptp(np.percentile(pairs[0][1], (1, 99))))
    off_map = np.max([proof.misfit(*q, noise / np.sqrt(max(spread, 1)), k, .02, span) for q in pairs], 0) * (sure > .5)
    # 見本のコマそのものとも比べる：動いて形が変わった物は、平均とは合っても、見本とは合わない
    me = J.ids.index(at)
    one, _ = J.lens([me], blur)
    seen = J.raw[me]
    grid = [np.float32(v) for v in np.meshgrid(*((np.arange(n) + .5) / k - .5 + c - lo for n, c, lo in zip(size[::-1], corner, J.spans[me].min(0))))]
    pairs = [[cv2.remap(_flat(J.spans[me], v[:, c]), *grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for v in (seen_as(one.go(X)), seen_as(seen))] for c in range(3)]
    same = np.max([proof.misfit(*q, noise, 1.2 * k, span=span) for q in pairs], 0)
    slow = np.dstack([cv2.GaussianBlur(b - a, (0, 0), MILD * k) for a, b in pairs])
    hiss = noise / (2 * np.sqrt(np.pi) * MILD)                           # ならした後に残る、見本のコマの雑音
    slow = slow * (slow ** 2 / (slow ** 2 + (2 * hiss) ** 2))
    sure = sure * np.float32(np.clip(3 - 2 * cv2.dilate(same, np.ones((2 * k + 1, 2 * k + 1), np.uint8)), 0, 1))
    if scale != k:
        J = Job(frames, ids, ways, box, scale, weigh, low)
        start = light(plain(scale)) @ YUV.T
        X = J.colour(*J.lens(J.every, blur), hold, start)
        sure, off_map, slow = (cv2.resize(v, start.shape[1::-1], interpolation=cv2.INTER_LINEAR) for v in (sure, off_map, slow))
        k = scale
    single = plain(k)
    s = cv2.GaussianBlur(np.clip(sure * 1.6 - .3, 0, 1), (0, 0), .5 * k)[..., None]                 # 別の動きをする背景は、見本のコマのまま
    out = np.clip(shown(X @ RGB.T) + np.float32(slow) @ RGB.T, 0, 255) * s + single * (1 - s)
    cut = np.s_[ROOM * k:-ROOM * k, ROOM * k:-ROOM * k]
    return Shot(out[cut], single[cut], off_map[cut], s[cut][..., 0], k, box, ids, blur, hold, noise, worth, {"halves": fine, "ruler": ruler, "places": spread, "still": spread < STILL, "curved": curve, "could": could, "heavy": J.heavy(J.every), "miss": min(table.values()), "bend": min(tables[1].values()) / min(tables[0].values())}, ways)


def movers(frames, many: int, at: int, least: int = 12) -> list:
    """見本のコマの、動く物の枠（大きい順）。ほかのコマの真ん中の値を、背景とみなす"""
    pick = [frames(int(i)) for i in np.unique(np.linspace(0, many - 1, 25).astype(int))]
    pick = np.stack([cv2.GaussianBlur(grey(a), (0, 0), 1.) for a in pick if a is not None])
    back = np.median(pick, 0)
    noise = 1.4826 * float(np.median(np.abs(pick - back))) + .5
    on = np.uint8(np.abs(cv2.GaussianBlur(grey(frames(at)), (0, 0), 1.) - back) > 5 * noise + 6)
    on = cv2.morphologyEx(cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stat, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    H, W = on.shape
    out = []
    for x, y, w, h, area in sorted(stat[1:n].tolist(), key=lambda q: -q[4]):
        x0, y0, x1, y1 = max(x - 2, 0), max(y - 2, 0), min(x + w + 2, W), min(y + h + 2, H)
        mid = x + w / 2, y + h / 2
        if any(a <= mid[0] <= a + c and b <= mid[1] <= b + d for a, b, c, d in out):              # 大きい物の一部
            continue
        if x1 - x0 >= least and y1 - y0 >= least:
            out.append((x0, y0, x1 - x0, y1 - y0))
    return out
