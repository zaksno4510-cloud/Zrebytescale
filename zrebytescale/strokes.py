"""線を 1 本ずつ取り出して、引き直す（「くっきり」の中身）。

ぼけた線は、太く薄くなり、両側の塗りの色もにじむ。けれど、線をひと続きの物として見れば、はっきり読めた所から、読みにくい所を埋められる。
  1. 取り出す   暗い線を、中心・両側の塗りの色・インクの量・深さの並びとして読む（find）
  2. 見分ける   線か、先の細い形（毛先・まつ毛の端）か。形は線にしないで、縁だけを立てる（steady）
  3. そろえる   線に沿って、位置・色・量をならす。隣の線と近すぎて読めない所は、同じ線の、読めた所から埋める（even）
  4. 塗り       線のあった所を、両側の色で塗り分ける（sides）。塗りと塗りの境も、同じように引き直す（borders）
  5. 引く       インクの量はそのままに、細く濃く引く（brush）
  6. 直す       ぼかして縮めて入力と比べ、外れから、線の位置と量を直す（tune）
どの長さも、入力の 1 px を s 倍に描いた絵の上で測る。学習済みのモデルや、ほかの絵は使わない。
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import cv2
import numpy as np
from scipy import ndimage as ND
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, depth_first_order

from .clear import LUMA, soft
from .draw.linetween import thin8
from .inking import _at as _remap
from .inking import _axis, ramp

REACH = 2.6                              # 入力の px：線の中心から、両側の地までの距離の上限
SEEN, STEP = (5., 12.), (6., 14.)        # 0〜255：線と見なす谷の深さ、境と見なす段差（いちばん違う色で）
LONG = 1.5                               # 入力の px：これより短い線は取らない
PLACE, TONE = 2.2, 1.5                   # 入力の px：線に沿ってならす長さ（位置、色と量）
STAY = .2                                # 入力の px：ならす時に、線の中心を動かす上限
GAP = 4.                                 # 入力の px：読めない所をまたいで、同じ線の前後から埋める長さ
CLOSE = 1.5                              # 入力の px：隣の線がこれより近い所では、その側の色は読めない
FINE = .45                               # 入力の px：引き直す線の、いちばん細い太さ
TAPER = 1.8, 2.3                         # 量÷深さ（いちばん細い線の何倍か）：線の多くの所がこれより太ければ、先の細い形
SWOLLEN = 1.25, 1.6                      # 同じ線の、ふつうの太さの何倍か：これより太く見える所は、隣の影とくっついている
STRAIGHT = .82                           # 交わる所で、これより向きの合う（曲がりが 35 度まで）2 本は、またいで続く 1 本の線
SPOILT = 1.2                             # 入力の px：ほかの線に突き当たる端の、この長さの間は、相手の線がにじんで、太さも色も読めない
LAP = .5                                 # 入力の px：ほかの線につながる端は、これだけ先まで引く（切れ目を作らない）
NEAR = 1.5                               # 入力の px：線・境から、地の始まる所までの外側の、この幅までを、引き直した所と見なす
WEIGHT = np.float32(LUMA)

# 線の表の列：x y・左の色・右の色・左右の幅・生きている度合い・インクの量・深さ・線の芯の色
AT, LEFT, RIGHT, SIDES, WIDTHS, LIVE, INK, DEEP, CORE = slice(0, 2), slice(2, 5), slice(5, 8), slice(2, 8), slice(8, 10), 10, 11, 12, slice(13, 16)


@dataclass
class Strokes:
    """線（または、塗りと塗りの境）の集まり。size と joined は線ごと、ほかは、線の順につないだ点ごとの値"""
    size: np.ndarray                     # 点の数
    joined: np.ndarray                   # 両端が、ほかの線につながっているか
    at: np.ndarray                       # x, y
    sides: np.ndarray                    # 両側の塗りの色（左 3・右 3）
    wide: np.ndarray                     # 左右の、地が始まる所までの幅（0：読めない）
    sure: np.ndarray                     # 0〜1：線として読めた確かさ
    more: np.ndarray                     # 線：インクの量・深さ・芯の色（3）。境：にじみの幅
    side: np.ndarray                     # 0〜1：両側の色が読めた確かさ
    alive: np.ndarray                    # 0〜1：線の続いている所（負は、まだ決めていない）

    @property
    def of(self):
        """点ごとの、線の番号"""
        return np.repeat(np.arange(len(self.size)), self.size)

    def only(self, keep):
        """keep の線だけ"""
        on = keep[self.of]
        return Strokes(*(getattr(self, q.name)[keep if q.name in ("size", "joined") else on] for q in fields(self)))


class Row:
    """長さの違う線を、まとめてならす。線どうしが混ざらないように、端の値をくり返した詰め物（pad 点ずつ）をはさんで、1 列に並べる"""

    def __init__(self, size, pad):
        long = size + 2 * pad
        of = np.repeat(np.arange(len(size)), long)
        self.k, self.n = np.arange(len(of)) - (np.cumsum(long) - long)[of] - pad, size[of]                 # 線の中での番号（詰め物では、負か n 以上）
        self.at, self.inner, self.of = (np.cumsum(size) - size)[of] + np.clip(self.k, 0, self.n - 1), (self.k >= 0) & (self.k < self.n), of

    def beyond(self, ends):
        """詰め物の点に、その端の値 ends（線ごとに、始まり・終わり）を配る。線の中の点は 1"""
        return np.where(self.k < 0, ends[self.of, 0], np.where(self.k >= self.n, ends[self.of, 1], 1)).astype(np.float32)

    def smooth(self, v, by, slope=False):
        """線に沿って σ by px でならす。slope：ならした後の、傾き"""
        r = int(4 * by + .5)
        g = np.exp(-.5 * (np.arange(-r, r + 1) / by) ** 2)
        v = np.float32(v)[self.at]
        q = cv2.sepFilter2D(v.reshape(len(v), -1), -1, np.ones(1), g / g.sum(), borderType=cv2.BORDER_REPLICATE).reshape(v.shape)
        return (np.gradient(q, axis=0) if slope else q)[self.inner]


def _ranked(v, on, of, n, q=.5):
    """線ごとの、on の点の値の、小さい方から q の割合の所の値（そういう点の無い線は 0）"""
    i = np.flatnonzero(on)
    if not len(i):
        return np.zeros(n, np.float32)
    i = i[np.lexsort((v[i], of[i]))]
    many = np.bincount(of[i], minlength=n)
    last = np.maximum(np.cumsum(many) - 1, 0)
    k = last - (1 - q) * np.maximum(many - 1, 0)
    a, w = np.floor(k).astype(int), v[i]
    return np.where(many > 0, w[a] + (w[np.minimum(a + 1, last)] - w[a]) * (k - a), 0).astype(np.float32)


def _look(a, x, y, most=30000):
    """(x, y) の所の値（cv2.remap は 32767 行までなので、分けて見る）"""
    return _remap(a, x, y) if len(x) <= most else np.concatenate([_remap(a, x[i:i + most], y[i:i + most]) for i in range(0, len(x), most)])


def _across(xx, yy, xy, s):
    """線・縁を横切る向きと、その強さ"""
    d = np.sqrt((xx - yy) ** 2 + 4 * xy * xy) + 1e-6
    big = (xx + yy + d) / 2
    w = np.maximum(big, 0) / d
    a, b = soft(np.float32((xx - yy) * w), .35 * s), soft(np.float32(2 * xy * w), .35 * s)
    n = np.sqrt(a * a + b * b) + 1e-6
    return *_axis(np.float32(a / n), np.float32(b / n)), np.float32(big)


def chains(on, least=1., look=6):
    """細い筋（真偽）を、端から順に並べる → (点の x y, 筋ごとの点の数, 両端が、ほかの筋につながっているか)。
    分かれ目では、まっすぐ続く 2 本を、1 本としてつなぐ（向きは、端から look 点で見る）。least：これより短い筋は取らない"""
    p = np.pad(on, 1)
    w, flat = p.shape[1], p.ravel()
    at, num, pairs = np.flatnonzero(flat), np.zeros(p.size, np.int32), []
    n = len(at)
    num[at] = np.arange(n)
    for go, by in ((1, ()), (w, ()), (w + 1, (1, w)), (w - 1, (-1, w))):            # 斜めは、まっすぐ 2 歩で行ける所では数えない（段々を、分かれ目と間違えないため）
        a = at[flat[at + go]]
        for o in by:
            a = a[~flat[a + o]]
        pairs.append((num[a], num[a + go]))
    i, j = np.concatenate(pairs, 1)
    i, j = np.append(i, j), np.append(j, i)
    fork = np.bincount(i, minlength=n) >= 3
    if fork.all():
        return np.zeros((0, 2), np.float32), np.zeros(0, int), np.zeros((0, 2), bool)

    def parts(on):
        """つながりのうち、on の物だけで結ばれる組の番号"""
        return connected_components(coo_matrix((np.ones(on.sum(), np.int8), (i[on], j[on])), (n, n)), directed=False)[1]
    way, out = ~fork[i] & ~fork[j], fork[j] & ~fork[i]
    hook = np.full((n, 2), -1)                                                      # 筋の端の、となりの分かれ目
    hook[i[out][::-1], 0] = j[out][::-1]
    two = hook[i[out], 0] != j[out]
    hook[i[out][two], 1] = j[out][two]
    lab, inner, q = parts(way), np.bincount(i[way], minlength=n) >= 2, np.flatnonzero(~fork)
    q = q[np.lexsort((inner[q], lab[q]))]
    first = q[np.append(True, lab[q][1:] != lab[q][:-1])]                           # 筋ごとの端（輪は、どこでもよい）
    a, b = np.append(i[way], np.full(len(first), n)), np.append(j[way], first)      # 1 点からすべての端へつなぐと、深さ優先でたどった順が、そのまま筋の順になる
    q = depth_first_order(coo_matrix((np.ones(len(a), np.int8), (a, b)), (n + 1, n + 1)).tocsr(), n, return_predecessors=False)[1:]
    cut = np.flatnonzero(lab[q][1:] != lab[q][:-1]) + 1
    lines, joined = [], []
    for v in np.split(q, cut):
        ends = (hook[v[0], 0], hook[v[-1], 0] if len(v) > 1 else hook[v[0], 1]) if not inner[v[0]] else (-1, -1)
        lines.append(np.concatenate([[k for k in ends[:1] if k >= 0], v, [k for k in ends[1:] if k >= 0]]).astype(int))
        joined.append((ends[0] >= 0, ends[1] >= 0) if not inner[v[0]] else (True, True))
    lines, joined = _linked(lines, joined, np.column_stack([at % w, at // w]), parts(fork[i] & fork[j]), fork, least, look)
    keep = [len(v) >= least for v in lines]
    lines, joined = [v for v, k in zip(lines, keep) if k], [v for v, k in zip(joined, keep) if k]
    if not lines:
        return np.zeros((0, 2), np.float32), np.zeros(0, int), np.zeros((0, 2), bool)
    path = at[np.concatenate(lines)]
    return np.float32(np.column_stack([path % w - 1, path // w - 1])), np.array([len(v) for v in lines]), np.array(joined, bool)


def _linked(lines, joined, spot, knot, fork, least, look):
    """分かれ目で切れた筋を、まっすぐ続く物どうしつなぐ。spot：点の x y。knot：となり合う分かれ目の組の番号"""
    meet = {}
    for i, v in enumerate(lines):
        for e in (0, 1):
            k = v[-e]
            if fork[k]:
                a = spot[k] - spot[v[min(look, len(v) - 1)] if e == 0 else v[max(-1 - look, -len(v))]]
                meet.setdefault(knot[k], []).append((i, e, *(a / max(np.hypot(*a), 1e-6)), len(v) < least))
    link = {}
    for q in meet.values():
        if len(q) < 2:
            continue
        for _, _, a, b in sorted((q[x][4] or q[y][4], q[x][2] * q[y][2] + q[x][3] * q[y][3], x, y) for x in range(len(q)) for y in range(x)):
            if q[a][2] * q[b][2] + q[a][3] * q[b][3] < -STRAIGHT and q[a][:2] not in link and q[b][:2] not in link:
                link[q[a][:2]], link[q[b][:2]] = q[b][:2], q[a][:2]
    out, ends, done = [], [], set()
    for ring in (False, True):                                                      # はじめに、端のある筋から。残りは、つないで輪になった物
        for i in range(len(lines)):
            if i in done or not ring and (i, 0) in link and (i, 1) in link:
                continue
            e = 1 if (i, 0) in link and not ring else 0                             # e：どちらの端から入るか
            path, now, began = [], (i, e), joined[i][e]
            while True:
                k, e = now
                done.add(k)
                v = lines[k] if e == 0 else lines[k][::-1]
                path.append(v[1:] if path and path[-1][-1] == v[0] else v)
                now = link.get((k, 1 - e))
                if now is None or now[0] in done:
                    break
            out.append(np.concatenate(path))
            ends.append((True, True) if ring else (began, joined[k][1 - e]))
    return out, ends


def _follow(on, s, long=LONG):
    """細い筋 → (点の x y, 横切る向き, 筋ごとの点の数, 両端がつながっているか)"""
    at, size, joined = chains(on, long * s, int(LONG * s))
    if not len(size):
        return None
    d = Row(size, int(3.2 * s + .5) + 1).smooth(at, .8 * s, slope=True)
    return at, np.column_stack([-d[:, 1], d[:, 0]]) / (np.hypot(d[:, 0], d[:, 1]) + 1e-6)[:, None], size, joined


def _shoulder(q, s):
    """中心から外へ見て、坂が終わる所（最初の平らな所か、次の坂との間）。q：(点, 0..n) → 位置。見つからない時は n"""
    d = np.diff(q, axis=1)
    n, k = d.shape[1], np.arange(d.shape[1])[None]
    top = d[:, :int(round(1.7 * s))].argmax(1)
    best = d[np.arange(len(d)), top]
    stop = (k > top[:, None]) & (d < np.maximum(.22 * best, .25)[:, None])
    return np.where(best <= .5, 0, np.where(stop.any(1), stop.argmax(1), n))


def _bounded(q, good, size, s):
    """片側の幅を、同じ線の、はっきり読めた所の幅までにおさえる"""
    of, n = np.repeat(np.arange(len(size)), size), len(size)
    whole = np.median(q[good]) if good.sum() >= 8 else 1.2 * s
    usual = np.where(np.bincount(of[good], minlength=n) >= np.maximum(4, .15 * size), _ranked(q, good, of, n), whole)
    return np.minimum(q, np.maximum(1.3 * usual, 3)[of])


def _neighbours(x, y, nx, ny, size, shape, n):
    """横切る向きの両側で、隣の線までの距離（px。無ければ 99）"""
    own, page = np.float32(np.repeat(np.arange(1, len(size) + 1), size)), np.zeros(shape, np.float32)
    page[np.clip(np.rint(y).astype(int), 0, shape[0] - 1), np.clip(np.rint(x).astype(int), 0, shape[1] - 1)] = own
    page, out = cv2.dilate(page, np.ones((3, 3), np.uint8)), []
    for side in (-1, 1):
        t = side * np.arange(1, 2 * n + 1, dtype=np.float32)
        q = np.concatenate([cv2.remap(page, x[i:i + 30000, None] + t * nx[i:i + 30000, None], y[i:i + 30000, None] + t * ny[i:i + 30000, None],
                                      cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) for i in range(0, len(x), 30000)])
        other = (q > 0) & (q != own[:, None])
        out.append(np.where(other.any(1), other.argmax(1) + 2, 99))
    return out


def _cuts(V, y, found, s, step=False):
    """線を横切る断面を読む。step：線でなく、塗りと塗りの境 → (中心, 向き, 明るさの断面, 色の断面, 両側の色, 両側の幅, 断面の位置)"""
    (px, py), (nx, ny), size = found[0].T, found[1].T, found[2]
    n, m, at = int(round(REACH * s)), max(1, int(round(.5 * s))), np.arange(len(px))
    t = np.arange(-n, n + 1, dtype=np.float32)

    def cut(a, t):
        return _look(a, px[:, None] + t * nx[:, None], py[:, None] + t * ny[:, None])
    for _ in range(2):                                                             # 中心を、谷の底・いちばん急な所へ寄せる
        q = cut(y, t[n - m - 1:n + m + 2])
        q = -np.abs(q[:, 2:] - q[:, :-2]) if step else q[:, 1:-1]
        k = q.argmin(1)
        c = np.clip(k, 1, 2 * m - 1)
        a, b, e = q[at, c - 1], q[at, c], q[at, c + 1]
        go = np.clip(.5 * (a - e) / np.maximum(a + e - 2 * b, 1e-3), -1, 1) * (k == c) + k - m
        px, py = np.float32(px + go * nx), np.float32(py + go * ny)
    Y, Z, far = cut(y, t), cut(V, t), max(1, int(round(.25 * s)))
    if step:
        up = np.where(Y[:, n + 1] >= Y[:, n - 1], 1, -1)[:, None]
        r, l = _shoulder(Y[:, n:] * up, s), _shoulder(-Y[:, n::-1] * up, s)                     # noqa: E741
    else:
        r, l = _shoulder(Y[:, n:], s), _shoulder(Y[:, n::-1], s)                                # noqa: E741
    good = (l < n) & (r < n) & (l > 0) & (r > 0)
    near = _neighbours(px, py, nx, ny, size, y.shape, n)
    l, r = (np.minimum(np.rint(_bounded(np.float32(q), good, size, s)), np.maximum(g // 2, 1)).astype(int) for q, g in zip((l, r), near))            # noqa: E741

    def colour(k, way, gap):
        return (Z[at, np.clip(n + way * k, 0, 2 * n)] + Z[at, np.clip(n + way * np.minimum(k + far, np.maximum(gap // 2, k)), 0, 2 * n)]) / 2
    side = colour(l, -1, near[0]), colour(r, 1, near[1])
    return np.float32(np.column_stack([px, py])), found[1], Y, Z, side, [np.where(g > CLOSE * s, q, 0) for q, g in zip((l, r), near)], t


def _tops(v, nx, ny, slack):
    """横切る向きに見て、となりより高い所"""
    gx, gy = np.meshgrid(np.arange(v.shape[1], dtype=np.float32), np.arange(v.shape[0], dtype=np.float32))
    return (v >= _remap(v, gx + nx, gy + ny) - slack) & (v >= _remap(v, gx - nx, gy - ny) - slack)


def find(V, s, least=6.) -> Strokes | None:
    """V：描く細かさの絵（RGB）の、暗い線"""
    y = soft(V @ WEIGHT, .3 * s)
    nx, ny, bend = _across(*(cv2.Sobel(y, cv2.CV_32F, a, b, ksize=3) / 4 for a, b in ((2, 0), (0, 2), (1, 1))), s)
    found = _follow(thin8(_tops(-y, nx, ny, .02) & (bend * s * s > least)), s)
    if found is None:
        return None
    at, way, Y, Z, (L, R), (l, r), t = _cuts(V, y, found, s)                       # noqa: E741
    k, n = np.arange(len(at)), len(t) // 2
    deep, inside = np.minimum(Y[k, n - l], Y[k, n + r]) - Y[:, n], ((t[None] <= r[:, None]) & (t[None] >= -l[:, None]))[..., None]
    ink = ((np.where((t < 0)[None, :, None], L[:, None], R[:, None]) - Z) * inside).sum(1)
    M, G = (L + R) / 2, R - L                                                      # 中心のわずかなずれを、色から見積もる：線は「両側の色を、同じ割合だけ暗くした物」に近い
    mm, mg, gg = (M * M).sum(1), (M * G).sum(1), (G * G).sum(1)
    off = np.clip((mg * (M * ink).sum(1) - mm * (G * ink).sum(1)) / (mm * (gg + 900.) - mg * mg + 1e-3), -.6 * s, .6 * s) * np.clip((np.sqrt(gg) - 15) / 40, 0, 1)
    ink, at = ink + off[:, None] * G, at - off[:, None] * way
    seen = (l > 0) & (r > 0)
    sure = np.float32(ramp(np.where(seen & (ink @ WEIGHT > 0), deep, 0), *SEEN))
    size, joined = found[2:]
    of, k = np.repeat(np.arange(len(size)), size), np.arange(len(at)) - np.repeat(np.cumsum(size) - size, size)
    clear = ~((k < SPOILT * s) & joined[of, 0] | (k >= size[of] - SPOILT * s) & joined[of, 1])
    clear |= (np.bincount(of, clear & (sure > .5), len(size)) < np.maximum(LONG * s, .3 * size))[of]               # 短い線は、あるだけの所から読む
    sure, seen = sure * clear, seen & clear
    more = np.float32(np.column_stack([ink @ WEIGHT, M @ WEIGHT - Z[:, n] @ WEIGHT, Z[:, n]]))
    return Strokes(*found[2:], np.float32(at), np.column_stack([L, R]), np.float32(np.column_stack([l, r])), sure, more, np.float32(seen), np.full(len(at), -1, np.float32))


def borders(V, s, least=5.) -> Strokes | None:
    """V：線を抜いた塗りの絵の、塗りと塗りの境"""
    g = soft(V, .3 * s)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    nx, ny, big = _across((x * x).sum(2), (y * y).sum(2), (x * y).sum(2), s)
    big = np.sqrt(np.maximum(big, 0))
    found = _follow(thin8(_tops(big, nx, ny, 1e-3) & (big * s > least)), s, 2 * LONG)
    if found is None:
        return None
    at, _, _, Z, (L, R), (l, r), t = _cuts(V, g @ WEIGHT, found, s, True)           # noqa: E741
    D, n = R - L, len(t) // 2
    far = np.linalg.norm(D, axis=1)
    q = (Z[:, n - 2:n + 3] * (D / (far[:, None] + 1e-3))[:, None]).sum(2)
    broad = np.float32(far / np.maximum(np.abs(np.diff(q, axis=1)).max(1), 1e-3))
    sure = np.float32(ramp(np.where((l > 0) & (r > 0), np.abs(D).max(1), 0), *STEP))
    return Strokes(*found[2:], at, np.column_stack([L, R]), np.float32(np.column_stack([l, r])), sure, broad[:, None], sure, np.full(len(at), -1, np.float32))


def thinnest(q: Strokes, s) -> float:
    """この絵の、いちばん細い線の、量÷深さ（描く絵の px）"""
    q = q.more[(q.sure > .8) & (q.more[:, 1] > 15)]
    return float(np.clip(np.quantile(np.maximum(q[:, 0], 0) / np.maximum(q[:, 1], 3.), .2), .8 * s, 2. * s)) if len(q) > 50 else 1.4 * s


def steady(q: Strokes, s, least) -> Strokes:
    """線ごとに、「線」か「先の細い形」かを決める。形は、ここでは引き直さない（両側の縁を、境として立てる）。線は、太さを、同じ線の、ふつうに読めた所で
    そろえる：隣の影とくっついて太く見えた所も、同じ線として続ける。ただし、両側とも線の色に近い所は、太い物の中に入っているので、そこで止める"""
    of, n, deep, good = q.of, len(q.size), q.more[:, 1], q.sure > .5
    broad, light = np.maximum(q.more[:, 0], 0) / np.maximum(deep, 3.), np.stack([q.sides[:, :3] @ WEIGHT, q.sides[:, 3:] @ WEIGHT])
    shape = np.where(np.bincount(of, good, n) >= LONG * s, ramp(_ranked(broad, good, of, n, .75) / least, *TAPER), 1)
    usual = np.maximum(_ranked(broad, good, of, n), 1e-3)
    fine = good & (broad < SWOLLEN[0] * usual[of])
    line = (shape <= .5) & (np.bincount(of, fine, n) >= 4)                          # 太さをそろえて、続ける線
    few = np.bincount(of, good, n) < LONG * s                                       # 読めた所が少なすぎて、決められない線
    ramps = np.where(line[of], 1 - ramp(broad / usual[of], *SWOLLEN), 1)
    sure = np.float32(q.sure * np.where(few, 1, 1 - shape)[of] * ramps)
    inside = np.maximum(*(v - _ranked(v, fine, of, n)[of] for v in light)) < (-.45 * _ranked(deep, fine, of, n))[of]
    row = Row(q.size, int(.5 * s) + 1)
    alive = 1 - cv2.dilate(np.float32(inside)[row.at], np.ones((int(.5 * s) | 1, 1), np.uint8)).ravel()[row.inner]
    return replace(q, sure=sure, side=np.where(line[of], np.maximum(sure, q.side), q.sure), alive=np.where(line[of], alive, q.alive))


def _filled(v, seen, of):
    """読めなかった点の値を、同じ線の、前後の読めた点の間で埋める"""
    n, i = len(v), np.arange(len(v))
    a, b = np.maximum.accumulate(np.where(seen, i, -1)), np.minimum.accumulate(np.where(seen, i, n)[::-1])[::-1]
    has, had = (a >= 0) & (of[a] == of), of[np.minimum(b, n - 1)] == of
    had &= b < n
    a, b = np.where(has, a, np.where(had, b, i)), np.where(had, b, np.where(has, a, i))
    return v[a] + (v[b] - v[a]) * np.float32((i - a) / np.maximum(b - a, 1))[:, None]


def even(found: Strokes, s, gap=GAP, place=PLACE, tone=TONE, stay=STAY, long=LONG, share=0.):
    """線に沿ってならす。読めない所は、同じ線の、読めた所から埋める → (線の表, 線ごとの点の数, 両端がつながっているか)。share：読めた所が、この割合より少ない線は捨てる"""
    many = np.bincount(found.of, found.sure > .5, len(found.size))
    q = found.only(many >= np.maximum(long * s, share * found.size))
    if not len(q.size):
        return None
    of, size = q.of, int(gap * s) | 1
    row = Row(q.size, max(int(4 * max(place, tone) * s + .5), size) + 1)
    shut, hole = np.ones((size, 1), np.uint8), (int(1.5 * s) | 1, 1)
    live = cv2.erode(cv2.dilate(np.where(row.inner, q.sure[row.at], row.beyond(q.joined)), shut), shut).ravel()[row.inner]
    live = np.where(q.alive >= 0, q.alive, live)

    def flat(v, seen):
        return row.smooth(ND.median_filter(_filled(v, seen, of)[row.at], size=hole, mode="nearest")[row.inner], tone * s)
    keep = np.clip(np.minimum(row.k, row.n - 1 - row.k)[row.inner] / (1.5 * place * s), 0, 1)                      # 端は動かさない
    go = (row.smooth(q.at, place * s) - q.at) * keep[:, None]
    go = go * np.minimum(1, stay * s / np.maximum(np.hypot(*go.T), 1e-3))[:, None]
    side, ends = q.side > .35, Row(q.size, int(2.8 * s + .5) + 1)
    g = cv2.getGaussianKernel(2 * int(2.8 * s + .5) + 1, .7 * s)
    live = cv2.sepFilter2D(np.float32(live[ends.at] * ends.beyond(q.joined))[:, None], -1, np.ones(1), g).ravel()[ends.inner]                                     # つながっていない端は、細く消える
    return np.float32(np.column_stack([q.at + go, ends.smooth(_filled(q.sides, side, of), .7 * s), flat(q.wide, side), live, flat(q.more, q.sure > .35)])), q.size, q.joined


class Lay:
    """線のまわりの px を、いちばん近い線の、いちばん近い場所に結びつける。線を少し動かしても、結びつきは使い回せる"""

    def __init__(self, table, shape, s):
        (A, size, joined), (h, w), reach = table, shape, REACH * s + 2
        of, n = np.repeat(np.arange(len(size)), size), len(A)
        same = of[1:] == of[:-1]
        self.first, self.last, self.shape = np.append(True, ~same), np.append(~same, True), shape
        self.lap = np.zeros(n, np.float32)
        self.lap[self.first], self.lap[self.last] = joined[:, 0] * LAP * s, joined[:, 1] * LAP * s
        B = np.rint(np.vstack([A[:, :2], (A[1:, :2] + A[:-1, :2])[same] / 2])).astype(int)
        src = np.append(np.arange(n), np.flatnonzero(same))
        ok = (B[:, 0] >= 0) & (B[:, 0] < w) & (B[:, 1] >= 0) & (B[:, 1] < h)
        spot = B[ok, 1] * w + B[ok, 0]
        far, idx = np.full(h * w, 255, np.uint8), np.zeros(h * w, np.int32)
        far[spot], idx[spot] = 0, src[ok]
        d, lab = cv2.distanceTransformWithLabels(far.reshape(h, w), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        to, zero = np.zeros(int(lab.max()) + 1, np.int32), np.flatnonzero(far == 0)
        to[lab.ravel()[zero]] = idx[zero]
        self.here = np.flatnonzero(d <= reach)
        self.x, self.y = np.float32(self.here % w), np.float32(self.here // w)
        i = to[lab.ravel()[self.here]]
        best, self.seg = np.full(len(i), 1e9, np.float32), np.zeros(len(i), np.int32)
        for o in (-2, -1, 0, 1):
            j = np.clip(i + o, 0, n - 2)
            q = np.where(same[j] & (of[j] == of[i]), self._project(A, j)[1], 1e9)
            go = q < best
            best, self.seg = np.where(go, q, best), np.where(go, j, self.seg)
        self.put(A)
        on = np.abs(self.d) - self.band < NEAR * s + 3                              # 地の始まる所より外は、もう使わない
        self.here, self.x, self.y, self.seg = self.here[on], self.x[on], self.y[on], self.seg[on]
        self.put(A)

    def _project(self, A, j):
        """区間 j のどこが近いか → (0〜1, 距離, 区間の向きに見た位置, 区間の長さ, 符号つきの距離)"""
        ax, ay = A[j, 0], A[j, 1]
        dx, dy, ox, oy = A[j + 1, 0] - ax, A[j + 1, 1] - ay, self.x - ax, self.y - ay
        m = dx * dx + dy * dy + 1e-9
        v, long = (ox * dx + oy * dy) / m, np.sqrt(m)
        u = np.clip(v, 0, 1)
        return u, np.hypot(ox - u * dx, oy - u * dy), v, long, (oy * dx - ox * dy) / long

    def put(self, A):
        """点の値を配る：b（px ごとの表の行）・d（線からの、符号つきの距離）・over（端からはみ出た長さ）・band（地の始まる所までの幅）"""
        j = self.seg
        u, far, v, long, side = self._project(A, j)
        before, after = (v < 0) & self.first[j], (v > 1) & self.last[j + 1]
        self.over = np.maximum(np.where(before, -v * long - self.lap[j], np.where(after, (v - 1) * long - self.lap[j + 1], 0)), 0)
        self.d = np.where(before | after, side, np.sign(side) * far)
        a = A[j]
        self.b = a + (A[j + 1] - a) * u[:, None]
        self.band, self.live = np.where(self.d < 0, self.b[:, 8], self.b[:, 9]), np.clip(self.b[:, LIVE], 0, 1)

    def page(self, v, where=slice(None)):
        """px ごとの値 v を、絵の形に（ほかの所は 0）"""
        out = np.zeros((self.shape[0] * self.shape[1], *v.shape[1:]), np.float32)
        out[self.here[where]] = v
        return out.reshape(*self.shape, *v.shape[1:])


def sides(V, at: Lay, much=1.):
    """線・境のまわりを、両側の色で塗り分けた絵"""
    much = np.clip(1 - (np.abs(at.d) - at.band) / 1.5, 0, 1) * np.clip(1 - at.over / 1.5, 0, 1) * at.live * much
    go = np.flatnonzero(much > 0)
    b, half, out, spot = at.b[go], np.clip(.5 + at.d[go], 0, 1)[:, None], V.reshape(-1, 3).copy(), at.here[go]
    here, L = out[spot], b[:, LEFT]
    out[spot] = here + (L + (b[:, RIGHT] - L) * half - here) * much[go, None]
    return out.reshape(V.shape)


def around(at: Lay, s):
    """線・境のそば（両側の地が始まる所の、少し先まで）か、0〜1"""
    return at.page(np.clip(NEAR - (np.abs(at.d) - at.band) / s, 0, 1) * np.clip(NEAR - at.over / s, 0, 1) * at.live)


def brush(at: Lay, s, dark, ink):
    """(線の濃さ, 線の色)。dark：見えている線を、何倍の濃さまで集めるか（その分、細くなる）。ink：この絵の、いちばん濃いインクの明るさ"""
    b, fine = at.b, FINE * s
    m, much, deep = (b[:, LEFT] + b[:, RIGHT]) @ WEIGHT / 2, np.maximum(b[:, INK], 0), np.maximum(b[:, DEEP], 3.)
    to = np.minimum(deep * dark, np.maximum(m - ink, 1.))
    wide = np.maximum(much / to, .25)
    to = np.where(wide < fine, much / np.sqrt(wide * fine), to)                     # 細くなりすぎる線は、薄いままにする
    wide = np.maximum(wide, np.minimum(np.sqrt(wide * fine), fine))
    line = np.clip(.5 + wide / 2 - np.abs(at.d), 0, 1) * np.clip(1 - at.over / 1.5, 0, 1) * np.minimum(wide, 1) * at.live
    go = np.flatnonzero(line > 0)
    b, m, to, deep = b[go], m[go], to[go], deep[go]
    L, R, core = b[:, LEFT], b[:, RIGHT], np.maximum(b[:, CORE], 0)
    M = (L + R) / 2
    a, c = M + (core - M) * (to / deep)[:, None], core * np.clip((m - to) / np.maximum(core @ WEIGHT, 1.), 0, 1)[:, None]
    apart = np.clip((np.abs(R - L).max(1) - 20) / 40, 0, 1)[:, None]                # 両側の色が違う所では、芯の色を、そのまま濃くする
    return at.page(line), at.page(np.clip(a + (c - a) * apart, 0, 255), go)


def tune(table, off, s, blur, much=.7):
    """入力との外れ off（描く細かさに広げた物）から、線の位置と、インクの量を直した表。blur：入力のぼけ（描く絵の px）"""
    (A, size, joined), n = table, int(round(2 * blur))
    t = np.arange(-n, n + 1, dtype=np.float32)
    g = np.exp(-t * t / (2 * blur * blur)) / (blur * (2 * np.pi) ** .5)
    dg = -t / blur ** 2 * g
    g0, g1, row = float((g * g).sum()), float((dg * dg).sum()), Row(size, int(3.2 * s + .5) + 1)
    d = row.smooth(A[:, AT], .5 * s, slope=True)
    k = np.hypot(d[:, 0], d[:, 1]) + 1e-6
    nx, ny = -d[:, 1] / k, d[:, 0] / k
    Z = _look(off, A[:, :1] + t * nx[:, None], A[:, 1:2] + t * ny[:, None])
    M, G = (A[:, LEFT] + A[:, RIGHT]) / 2, A[:, RIGHT] - A[:, LEFT]
    ink = M * (A[:, INK] / np.maximum(M @ WEIGHT, 8.))[:, None]
    zg, zd = np.einsum("ntc,t->nc", Z, g), np.einsum("ntc,t->nc", Z, dg)            # 外れ = c·(−G g ＋ ink g') ＋ a·(−M g)
    aa, bb, ab = (G * G).sum(1) * g0 + (ink * ink).sum(1) * g1 + 60 * g0, (M * M).sum(1) * g0 + 900 * g0, (G * M).sum(1) * g0
    u, v, det = -(G * zg).sum(1) + (ink * zd).sum(1), -(M * zg).sum(1), aa * bb - ab * ab
    w = np.clip(A[:, LIVE], 0, 1) + 1e-3
    q = row.smooth(np.column_stack([(u * bb - v * ab) / det * w, (v * aa - u * ab) / det * w, w]), .8 * s)
    c, a = np.clip(q[:, 0] / q[:, 2] * much, -.35 * s * much, .35 * s * much), q[:, 1] / q[:, 2] * much
    A = A.copy()
    A[:, 0] += c * nx
    A[:, 1] += c * ny
    A[:, INK] = np.maximum(A[:, INK] + a * (M @ WEIGHT), .15 * A[:, INK])
    return A, size, joined


def redraw(X, H, s, ink, dark, blur, off, turns=3):
    """X：ぼけを解いた絵。H：境まで立てた、線の下地（どちらも、入力の s 倍）。off(絵)：その絵を、ぼかして縮めた時の、入力との外れ
    → (線を抜いた塗り, 線の濃さ, 線の色, 線や境が読めた所のそばか 0〜1)"""
    shape = X.shape[:2]
    base, line, tint, near = H, np.zeros(shape, np.float32), np.zeros_like(X), np.zeros(shape, np.float32)
    found = find(X, s)
    table = found and even(steady(found, s, thinnest(found, s)), s)
    r = 2 * int(round(.8 * s)) + 1
    dot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    if table:
        at = Lay(table, shape, s)
        for i in range(turns + 1):
            (line, tint), base, near = brush(at, s, dark, ink), sides(H, at), around(at, s)
            base = base + (cv2.morphologyEx(base, cv2.MORPH_CLOSE, dot) - base) * soft(near, 1.)[..., None]                       # 抜き残しのごみ
            if i < turns:
                table = tune(table, cv2.resize(off(base + (tint - base) * line[..., None]), shape[::-1], interpolation=cv2.INTER_CUBIC), s, blur * s)
                at.put(table[0])
    found = borders(base, s)
    edges = found and even(found, s, 2., 1.2, 1., .15, 4., .6)
    if edges:
        q = edges[0][edges[0][:, LIVE] > .8, INK]                                   # 境では、この列がにじみの幅
        least = float(np.clip(np.quantile(q, .2), .8 * s, 2.5 * s)) if len(q) > 50 else 1.4 * s
        at = Lay(edges, shape, s)
        base, near = sides(base, at, 1 - ramp(at.b[:, INK] / least, 1.5, 2.4)), np.maximum(near, around(at, s))
    return base, line, tint, near
