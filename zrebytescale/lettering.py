"""字：小さな字の並ぶ所を見つけて、「紙とインクの二色しかない」ものとして解き直す。

ぼけた小さな字は、線がとなりどうしで混ざり、濃さもばらばらになる。けれど、字の並ぶ所には二つの色しか無い。その手がかりを使うと、
「この画素の何割がインクか」だけを決めればよくなり、つぶれかけた字が読める濃さで戻る。
  find    2 倍に解いた絵から、二色だけで説明でき、線の込み具合と向きが字らしい所を探す。細い線はインクの色が薄まっているので、
          近くの同じ色みの、いちばん濃いインクの色を使う
  write   そこだけ、割合（0〜1）を 4 倍の細かさで解く。0 か 1 に近づけながら、ぼかして縮めたら入力に戻るようにする
髪・壁・服などの線は、向きがそろっているか、二色では説明できないので、選ばれない。完全につぶれて別の字とも区別できない字は、これでも戻らない
（正しい字を教えてもらう retype を使う）。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import room
from .clear import LUMA, Wave, gaps, soft
from .inking import Flow

CELL, SPAN = 4, 7                    # 2 倍の絵の px：色を決める升。升の数：窓の幅
PICK = ((0, 0), (0, 2), (1, 1), (1, 3), (2, 0), (2, 2), (3, 1), (3, 3))      # 升の中で見る px
CONTRAST = 90.                       # 0〜441：紙とインクの色の差の下限
COVER = (.13, .6)                    # 字の並ぶ所の、線の占める割合
ONEWAY = .5                          # 線の向きがこれよりそろっていれば、字ではない（髪・しま）
MANY, SURE = 80, 300                 # 升：これより小さい所は、字と見なさない。これより広ければ、インクの色のばらつきは問わない
EVEN = (3., 1.05, 30.)               # 紙の色：となりの升との差、ひとかたまりの中のばらつき（9 割）の上限。インクの色のばらつきの上限
BOX = CELL * SPAN
THICK = (1.7, 1.1)                   # 入力の px：線の太さ（ぼけの分だけ太く見える）がこれをこえる字は、仕上げ（inking）の方がなめらか
NEARBY = ((8, 3), (24, 3), (96, 2))  # 2 倍の絵の px：濃いインクを探す升と、何升先まで見るか
BAND, APART = 64, 8                  # 升：いちどに読む帯の高さと、上下に付けて後で落とす分
TURN = 7.                            # 度：同じインクと見なす、色みの違い
PUSH = (0, 0, .5, 1., 2., 4., 8.)    # 0 か 1 へ寄せる強さ
STEPS = (4., 8., 16., 32., 64., 128., 256.)
TURNS, POWER, FLAT = 4, .5, .02
JOIN = .5                            # 入力の px：線に沿ってつなぐ長さ（σ）


@dataclass
class Plan:
    """字のある所と、その紙・インクの色（升ごと）"""
    light: np.ndarray                # 明るい側の色
    dark: np.ndarray                 # 暗い側の色
    where: np.ndarray                # 1：字のある升

    def share(self) -> float:
        return float(self.where.mean())


def _cells(a, h, w, how):
    """升ごとの値を、2 倍の絵の大きさへ"""
    gh, gw = a.shape[:2]
    b = cv2.resize(np.float32(a), (gw * CELL, gh * CELL), interpolation=how)
    return np.pad(b, ((0, h - gh * CELL), (0, w - gw * CELL)) + ((0, 0),) * (a.ndim - 2), mode="edge")


def _mean(a, gh, gw):
    return cv2.resize(np.float32(a)[:gh * CELL, :gw * CELL], (gw, gh), interpolation=cv2.INTER_AREA)


def _all(work, at) -> list:
    """at のそれぞれに work を、いくつか同時に"""
    with ThreadPoolExecutor(room.share()) as ex:
        return list(ex.map(work, at))


def _pair(q, fl, noise):
    """窓の画素 q (窓, 画素, 3) を、明るい側・暗い側の二色で説明する。fl：平らな画素"""
    y = q @ LUMA
    m = q.shape[1]
    k = max(m // 33, 3)
    i = np.argpartition(y, (k, m - k - 1), axis=1)
    lo, hi = (np.take_along_axis(q, p[..., None], 1).mean(1) for p in (i[:, :k], i[:, -k:]))
    faces = []
    for turn in range(2):
        d = hi - lo
        c2 = (d * d).sum(1) + 1e-3
        e = q - lo[:, None]
        a = (e * d[:, None]).sum(2) / c2[:, None]
        if turn == 0:                                                    # 平らな面のある側は、その面の色で
            for up in (True, False):
                on = fl & ((a > .7) if up else (a < .3))
                much = on.mean(1)
                face = (q * on[..., None]).sum(1) / np.maximum(on.sum(1), 1)[:, None]
                faces.append(much)
                if up:
                    hi = np.where((much > .05)[:, None], face, hi)
                else:
                    lo = np.where((much > .05)[:, None], face, lo)
    con = np.sqrt(c2)
    off = np.sqrt(np.maximum((e * e).sum(2) - a * a * c2[:, None], 0))    # 二色を結ぶ線からの外れ
    wide, thin = faces
    bad = (off > 6 + 2 * noise + .08 * con[:, None]) | (a < -.12 - 6 / con[:, None]) & (thin > .05)[:, None] | (a > 1.12 + 6 / con[:, None]) & (wide > .05)[:, None]
    mid = fl & (a > .18) & (a < .82)                                     # 二色の間の、平らな面（三つ目の色）
    ok = np.clip(2 - bad.mean(1) / .02, 0, 1) * np.clip(2 - mid.mean(1) / .012, 0, 1) * ((wide > .12) | (thin > .12)) * (con > CONTRAST / 2)
    return hi, lo, wide > .05, thin > .05, ok * con


def _windows(two, noise):
    """升ごとの (明るい側の色, 暗い側の色, 明るい側に平らな面があるか, 暗い側は, 二色で説明できるか)"""
    gh, gw = two.shape[0] // CELL, two.shape[1] // CELL
    n, o = SPAN, SPAN // 2
    if gh < n or gw < n:
        return None
    three = np.ones((3, 3), np.uint8)
    g, y = np.zeros(two.shape[:2], np.float32), np.zeros((gh * CELL, gw * CELL), np.float32)
    for i, v in enumerate(LUMA):                                         # 色の面ごとに（絵全体の写しを、いくつも作らない）
        q = np.float32(two[..., i])
        for side in (1, 0):
            np.maximum(g, np.abs(np.roll(q, -1, side) - q), out=g)
        y += q[:gh * CELL, :gw * CELL] * v
    flat = cv2.erode(np.uint8(cv2.dilate(g, three) < 5 + noise), three)
    C = np.stack([np.float32(two[:gh * CELL, :gw * CELL][i::CELL, j::CELL]) for i, j in PICK], 2)
    F = np.stack([flat[:gh * CELL, :gw * CELL][i::CELL, j::CELL] for i, j in PICK], 2)
    box = np.ones((n * CELL, n * CELL), np.uint8)
    far = _mean(cv2.dilate(y, box) - cv2.erode(y, box), gh, gw)[o:gh - o, o:gw - o]            # 明暗の差が無い窓は、見ない
    calm = cv2.blur(np.float32(F.mean(2)), (n, n))[o:gh - o, o:gw - o]
    may = (far > CONTRAST * .35) & (calm > .1)
    may[1::2], may[:, 1::2] = False, False                               # 窓は、ひとつおきに見れば足りる
    r, c = np.nonzero(may)
    if not len(r):
        return None
    view = np.lib.stride_tricks.sliding_window_view
    P, Q = view(C, (n, n), (0, 1)), view(F, (n, n), (0, 1))
    out = [np.zeros((gh, gw, 3), np.float32), np.zeros((gh, gw, 3), np.float32), np.zeros((gh, gw), bool), np.zeros((gh, gw), bool), np.zeros((gh, gw), np.float32)]

    def look(s):
        a, b = r[s:s + 1500], c[s:s + 1500]
        got = _pair(P[a, b].transpose(0, 1, 3, 4, 2).reshape(len(a), -1, 3), Q[a, b].reshape(len(a), -1) > 0, noise)
        for X, v in zip(out, got):
            X[a + o, b + o] = v
    _all(look, range(0, len(r), 1500))
    score = out[4]
    best, at = np.zeros((gh, gw), np.float32), np.zeros((gh, gw), np.int64)
    here = np.arange(gh * gw).reshape(gh, gw)
    for j in range(-o + 1, o):                                           # 升ごとに、その升を含む窓のうち、いちばん差のはっきりした物
        for i in range(-o + 1, o):
            m = np.float32([[1, 0, i], [0, 1, j]])
            near = cv2.warpAffine(score, m, (gw, gh), flags=cv2.INTER_NEAREST)
            up = near > best
            best = np.where(up, near, best)
            at = np.where(up, np.roll(here, (j, i), (0, 1)), at)
    pick = [v.reshape(gh * gw, -1)[at.ravel()].reshape(v.shape) for v in out[:4]]
    return (*pick, best > 0)


def _plates(X, r, cost=1.2):
    """まわりの、いちばん明るい所・暗い所の色（遠いほど少し不利）"""
    y = X @ LUMA
    yh, yl, hi, lo = y.copy(), y.copy(), X.copy(), X.copy()
    h, w = y.shape
    n = int(r) + 1
    for d, j, i in sorted((np.hypot(j, i), j, i) for j in range(-n, n + 1) for i in range(-n, n + 1) if 0 < np.hypot(j, i) <= r + .01):
        a, b = np.clip(np.arange(h) + j, 0, h - 1), np.clip(np.arange(w) + i, 0, w - 1)
        q, c = y[a][:, b], X[a][:, b]
        m = q - cost * d > yh
        yh, hi = np.where(m, q - cost * d, yh), np.where(m[..., None], c, hi)
        m = q + cost * d < yl
        yl, lo = np.where(m, q + cost * d, yl), np.where(m[..., None], c, lo)
    return hi, lo


def _strong(m, col, c):
    """c px の升ごとに、差のいちばん強い色を二つ"""
    h, w = m.shape
    gh, gw = -(-h // c), -(-w // c)

    def cut(a):
        a = np.pad(a, ((0, gh * c - h), (0, gw * c - w)) + ((0, 0),) * (a.ndim - 2), mode="edge")
        return a.reshape(gh, c, gw, c, -1).transpose(0, 2, 1, 3, 4).reshape(gh, gw, c * c, -1)
    k, q = cut(m)[..., 0], [max(c * c // 60, 1), max(c * c // 12, 2)]
    i = np.argpartition(-k, q, axis=2)[..., q]
    return np.take_along_axis(k, i, 2), np.take_along_axis(cut(col), i[..., None], 2)


def _darkest(X, r):
    """X（絵の一部）の、升（8・24・96 px）ごとの、差のいちばん強い色：(暗い側, 明るい側)。それぞれ {升: _strong の答え}"""
    e = int(r) + 1

    def band(s):
        lo, n = max(s - e, 0), min(4 * NEARBY[-1][0], len(X) - s)
        hi_, lo_ = (v[s - lo:s - lo + n] for v in _plates(np.float32(X[lo:s + n + e]), r))
        con = np.linalg.norm(hi_ - lo_, axis=2)
        return {(side, c): _strong(con, col, c) for c, _ in NEARBY if min(X.shape[:2]) >= c for side, col in ((0, lo_), (1, hi_))}
    rows = _all(band, range(0, len(X), 4 * NEARBY[-1][0]))               # 帯は、どの升でも割り切れる高さ
    return [{c: tuple(np.concatenate(v) for v in zip(*(q[side, c] for q in rows))) for c, _ in NEARBY if (side, c) in rows[0]} for side in (0, 1)]


def _ink(paper, D, at, strong, blur):
    """細い字で薄まったインクを、何倍濃くすれば、近くの同じ色みのいちばん濃いインクになるか。近い所から順に探す"""
    most = 1.2 + 1.3 * blur
    size = np.linalg.norm(D, axis=1) + 1e-6
    u, T = D / size[:, None], np.ones(len(D), np.float32)
    for c, R in NEARBY:
        todo = np.flatnonzero(T < 1.12)
        if not len(todo) or c not in strong:
            break
        best, ref = strong[c]
        gh, gw = best.shape[:2]
        cy, cx, t = at[0][todo] // c, at[1][todo] // c, np.ones(len(todo), np.float32)
        for j in range(-R, R + 1):
            for i in range(-R, R + 1):
                if j * j + i * i > R * R + 1:
                    continue
                y, x = np.clip(cy + j, 0, gh - 1), np.clip(cx + i, 0, gw - 1)
                for q in (0, 1):
                    d = ref[y, x, q] - paper[todo]
                    n = np.linalg.norm(d, axis=1) + 1e-6
                    turn = np.degrees(np.arccos(np.clip((d * u[todo]).sum(1) / n, -1, 1)))
                    f = n / size[todo]
                    ok = np.minimum(np.clip(2 - turn / (TURN + np.degrees(3 / size[todo])), 0, 1) * 1.5, 1) * np.clip((1.4 * most - f) / (.4 * most), 0, 1)
                    t = np.maximum(t, 1 + (np.clip(f, 1, most) - 1) * ok * (best[y, x, q] > 50))
        T[todo] = t
    return T


def _spread(a, on):
    """on の升の値を、いちばん近い升へ広げる"""
    _, lab = cv2.distanceTransformWithLabels(np.uint8(~on), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    at, i = np.zeros(lab.max() + 1, np.int64), np.flatnonzero(on.ravel())
    at[lab.ravel()[i]] = i
    return a.reshape(-1, 3)[at[lab.ravel()]].reshape(a.shape)


def _wander(v, lab, n):
    """かたまりごとの、色のばらつき（真ん中の色からの隔たりの、9 割の所）"""
    out = np.full(n, np.inf)
    order = np.argsort(lab, kind="stable")
    for i, part in enumerate(np.split(order, np.cumsum(np.bincount(lab, minlength=n))[:-1])):
        if len(part):
            out[i] = np.quantile(np.linalg.norm(v[part] - np.median(v[part], 0), axis=1), .9)
    return out


def _sheets(P, side, q):
    """紙の色が同じ升どうしをつなげた、かたまりの番号（-1：字の候補でない）"""
    no = np.full(q.shape, -1)
    no[q] = np.arange(q.sum())
    links = []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        ok = q[a] & q[b] & (side[a] == side[b]) & (np.linalg.norm(P[a] - P[b], axis=2) < EVEN[0])
        links.append(np.stack([no[a][ok], no[b][ok]]))
    i, j = np.hstack(links)
    n, lab = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), shape=(q.sum(),) * 2), directed=False)
    out = np.full(q.shape, -1)
    out[q] = lab
    return out, n


def _lines(two, A, B, fa):
    """升ごとの、(線の占める割合, 線の向きのそろい方, インクの広さ, ふちの長さ)。横長の帯に分けて読む（大きな絵でも、メモリを食わない）"""
    gh, gw = fa.shape
    out = [np.empty((gh, gw), np.float32) for _ in range(4)]
    for s in range(0, gh, BAND):
        lo, hi = max(s - APART, 0), min(s + BAND + APART, gh)
        T = np.float32(two[lo * CELL:hi * CELL if hi < gh else None])
        h, w = T.shape[:2]
        a, b, up = (_cells(v[lo:hi], h, w, cv2.INTER_NEAREST) for v in (A, B, fa))
        d, up = a - b, up > .5
        t = np.clip(((T - b) * d).sum(2) / ((d * d).sum(2) + 1), 0, 1)   # 明るい側の割合
        ink = np.where(up, 1 - t, t)                                     # 線（面の無い側）
        cover = cv2.blur(np.float32(ink > .35), (BOX, BOX))
        q = soft(t, .8)
        x, y = cv2.Sobel(q, cv2.CV_32F, 1, 0), cv2.Sobel(q, cv2.CV_32F, 0, 1)
        xx, yy, xy = (cv2.blur(v, (BOX, BOX)) for v in (x * x, y * y, x * y))
        oneway = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-4)
        rim = np.hypot(*(cv2.Sobel(ink, cv2.CV_32F, *v) / 8 for v in ((1, 0), (0, 1))))
        for v, m in zip(out, (cover, oneway, ink, rim)):
            v[s:s + BAND] = _mean(m, hi - lo, gw)[s - lo:s - lo + BAND]
    return out


def find(two: np.ndarray, blur: float, noise: float) -> Plan | None:
    """字の並ぶ所（無ければ None）。two：2 倍に解いた絵（RGB、0〜255）"""
    got = _windows(two, min(noise, 3.))
    if got is None:
        return None
    A, B, fa, fb, q = got
    gh, gw = q.shape
    h, w = two.shape[:2]
    three = np.ones((3, 3), np.uint8)
    q = q & ~(fa & fb)                                                   # 両方の色に面があれば、字ではなく、面の境
    con = np.linalg.norm(A - B, axis=2)
    cover, oneway, area, rim = _lines(two, A, B, fa)
    q = q & (cover > COVER[0]) & (cover < COVER[1]) & (oneway < ONEWAY) & (con > CONTRAST)
    q = cv2.dilate(cv2.morphologyEx(np.uint8(q), cv2.MORPH_OPEN, three), three) > 0
    q = q & (con > 1) & (fa | fb)
    if not q.any():
        return None
    lab, n = _sheets(np.where(fa[..., None], A, B), fa, q)               # 紙の色が一定の所だけが、字の並ぶ所。髪や肌や木は、地の色が動く
    good = (np.bincount(lab[q], minlength=n) >= MANY) & (_wander(np.where(fa[..., None], A, B)[q], lab[q], n) < EVEN[1])
    q = q & good[lab]
    if not q.any():
        return None
    r, c = np.nonzero(q)
    t0, b0, l0, r0 = (max(0, r.min() * CELL - 200), min(h, r.max() * CELL + 200), max(0, c.min() * CELL - 200), min(w, c.max() * CELL + 200))
    for side, other, face, strong in zip((B, A), (A, B), (fb, fa), _darkest(two[t0:b0, l0:r0], 2 * (1.1 + .4 * blur))):    # 面の無い側（細い線）の色を、近くの濃いインクへ
        yy, xx = np.nonzero(q & ~face)
        if len(yy):
            D = side[yy, xx] - other[yy, xx]
            side[yy, xx] = np.clip(other[yy, xx] + D * _ink(other[yy, xx], D, (yy * CELL - t0, xx * CELL - l0), strong, blur)[:, None], 0, 255)
    size = np.bincount(lab[q], minlength=n)
    wide = np.bincount(lab[q], area[q], n) / np.maximum(np.bincount(lab[q], rim[q], n), 1e-6)                                 # 線の太さ（入力の px）＝ 2 × 広さ ÷ ふちの長さ ÷ 2 倍
    q = q & (wide < THICK[0] + THICK[1] * blur)[lab]
    q = q & ((_wander(np.where(fa[..., None], B, A)[q], lab[q], n) < EVEN[2]) | (size >= SURE))[lab]
    if not q.any():
        return None
    for i in np.unique(lab[q]):                                          # 同じ紙の、同じ色みの字は、同じインクで書いてある
        at = q & (lab == i)
        for side, other, face in ((B, A, fb), (A, B, fa)):
            m = at & ~face
            if m.sum() < 8:
                continue
            D = side[m] - other[m]
            much = np.linalg.norm(D, axis=1)
            top = np.median(D[much >= np.quantile(much, .85)], 0)
            same = (D @ top) / (much * np.linalg.norm(top) + 1e-6) > np.cos(np.radians(TURN + 4))
            side[m] = np.where(same[:, None], np.clip(other[m] + top, 0, 255), side[m])
    return Plan(soft(_spread(A, q), 1.5), soft(_spread(B, q), 1.5), np.float32(q))


def write(X: np.ndarray, two: np.ndarray, pic: np.ndarray, plan: Plan, at: tuple[int, int], dirt) -> np.ndarray:
    """X（two の K/2 倍、K＝X/pic）の、字の所を描き替える。at：two の左上が、plan の絵のどこか（2 倍の px）"""
    h, w = two.shape[:2]
    K = X.shape[1] // pic.shape[1]
    j, i = at[0] / CELL, at[1] / CELL                                    # 升の並びから、この升目の分だけを取り出す
    y, x = np.float32((np.arange(h) + .5) / CELL - .5 + j), np.float32((np.arange(w) + .5) / CELL - .5 + i)
    mx, my = np.meshgrid(x, y)

    def get(a, how=cv2.INTER_LINEAR):
        return cv2.remap(a, mx, my, how, borderMode=cv2.BORDER_REPLICATE)
    where = np.float32(cv2.remap(plan.where, np.floor(mx + .5), np.floor(my + .5), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT))
    if where.sum() < 16:
        return X
    A, B, mask = get(plan.light), get(plan.dark), np.clip(soft(where, 1.5) * 2 - 1, 0, 1)

    def half(a):
        return cv2.resize(a, pic.shape[1::-1], interpolation=cv2.INTER_AREA)
    a1, b1 = half(A), half(B)
    d = a1 - b1
    n2 = (d * d).sum(2) + 1
    inside = half(mask) > .5
    if not inside.any():
        return X
    ref = float(np.sqrt(np.median(n2[inside])))
    g = np.clip(((pic - b1) * d).sum(2) / n2, -.6, 1.6)                  # 入力の、明るい側の割合
    d2 = A - B
    k, size = 4, (pic.shape[1] * 4, pic.shape[0] * 4)
    T = cv2.resize(np.float32(np.clip(((two - B) * d2).sum(2) / ((d2 * d2).sum(2) + 1), -.3, 1.3)), size, interpolation=cv2.INTER_CUBIC)[..., None]
    m4 = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)[..., None]
    S = Wave(g[..., None], k, (dirt.blur,), (max(dirt.noise / ref, .006),), over=dirt.over)
    for be, push in zip(STEPS, PUSH):
        for _ in range(TURNS):
            p, q = gaps(T)
            t = np.maximum(1 - FLAT / be * (np.sqrt(p * p + q * q) + 1e-6) ** (POWER - 2), 0)
            p, q = p * t, q * t
            to = np.float32(T > .5) if push else np.clip(T, 0, 1)
            to, ga = T + (to - T) * m4, push or .5
            T = S.solve(be * S.D + ga + 1e-6, be * (np.roll(p, 1, 1) - p + np.roll(q, 1, 0) - q) + ga * to).reshape(T.shape)
    T = np.clip(T[..., 0], 0, 1)
    to = X.shape[1::-1]
    if K != k:
        T, m4 = cv2.resize(T, to, interpolation=cv2.INTER_AREA), cv2.resize(m4, to, interpolation=cv2.INTER_AREA)
    A, B = (cv2.resize(q, to, interpolation=cv2.INTER_LINEAR) for q in (A, B))
    Y = B + T[..., None] * (A - B)
    much = JOIN * float(np.clip((dirt.blur - .6) / .4, 0, 1))            # ぼけの強い字は、線が途切れて見えるので、線に沿ってつなぐ
    if much > .1:
        F = Flow(Y, K)
        Y = F.along(Y, much, np.clip(F.sure * 1.4 - .25, 0, 1))
    return X + (Y - X) * m4.reshape(*to[::-1], 1)
