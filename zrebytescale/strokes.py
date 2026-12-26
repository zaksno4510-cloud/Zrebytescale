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

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ND

from .clear import LUMA, soft
from .draw.linetween import thin8
from .draw.vecline import _trace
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
WEIGHT = np.float32(LUMA)

# 線の表の列：x y・左の色・右の色・左右の幅・生きている度合い・インクの量・深さ・線の芯の色
AT, LEFT, RIGHT, WIDTHS, LIVE, INK, DEEP, CORE = slice(0, 2), slice(2, 5), slice(5, 8), slice(8, 10), 10, 11, 12, slice(13, 16)


@dataclass
class Stroke:
    """ひと続きの線（または、塗りと塗りの境）。どれも点ごとの値"""
    at: np.ndarray                       # x, y
    left: np.ndarray                     # 両側の塗りの色
    right: np.ndarray
    wide: np.ndarray                     # 左右の、地が始まる所までの幅（0：読めない）
    sure: np.ndarray                     # 0〜1：線として読めた確かさ
    more: np.ndarray                     # 線：インクの量・深さ・芯の色（3）。境：にじみの幅
    joined: tuple                        # 両端が、ほかの線につながっているか
    side: np.ndarray | None = None       # 0〜1：両側の色が読めた確かさ（無ければ sure）
    alive: np.ndarray | None = None      # 0・1：線の続いている所（無ければ、sure から決める）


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


def _follow(on, s, long=LONG):
    """細い筋 → 筋ごとの (点の x, y, 横切る向き, 端がつながっているか)"""
    out, many = [], cv2.filter2D(np.uint8(on), cv2.CV_8U, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - 1
    for p, _ in _trace(on):
        if len(p) < long * s:
            continue
        joined = many[p[0]] >= 3, many[p[-1]] >= 3
        p = np.float32(p)
        d = np.gradient(ND.gaussian_filter1d(p, .8 * s, axis=0, mode="nearest"), axis=0)
        k = np.hypot(d[:, 0], d[:, 1]) + 1e-6
        out.append((np.float32(np.column_stack([p[:, 1], p[:, 0], -d[:, 0] / k, d[:, 1] / k])), joined))
    return out


def _shoulder(q, s):
    """中心から外へ見て、坂が終わる所（最初の平らな所か、次の坂との間）。q：(点, 0..n) → 位置。見つからない時は n"""
    d = np.diff(q, axis=1)
    n, k = d.shape[1], np.arange(d.shape[1])[None]
    top = d[:, :int(round(1.7 * s))].argmax(1)
    best = d[np.arange(len(d)), top]
    stop = (k > top[:, None]) & (d < np.maximum(.22 * best, .25)[:, None])
    return np.where(best <= .5, 0, np.where(stop.any(1), stop.argmax(1), n))


def _bounded(wide, good, size, s):
    """両側の幅を、同じ線の、はっきり読めた所の幅までにおさえる"""
    for q in wide:
        whole, a = np.median(q[good]) if good.sum() >= 8 else 1.2 * s, 0
        for k in size:
            v, g = q[a:a + k], good[a:a + k]
            usual = np.median(v[g]) if g.sum() >= max(4, .15 * k) else whole
            q[a:a + k] = np.minimum(v, max(1.3 * usual, 3))
            a += k
    return wide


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
    """線を横切る断面を読む。step：線でなく、塗りと塗りの境 → (線ごとの点の数, 中心, 向き, 明るさの断面, 色の断面, 両側の色, 両側の幅, 断面の位置)"""
    size = [len(q) for q, _ in found]
    px, py, nx, ny = np.concatenate([q for q, _ in found]).T
    n, m, at = int(round(REACH * s)), max(1, int(round(.5 * s))), np.arange(len(px))
    t = np.arange(-n, n + 1, dtype=np.float32)

    def cut(a):
        return _look(a, px[:, None] + t * nx[:, None], py[:, None] + t * ny[:, None])
    for _ in range(2):                                                             # 中心を、谷の底・いちばん急な所へ寄せる
        q = cut(y)[:, n - m - 1:n + m + 2]
        q = -np.abs(q[:, 2:] - q[:, :-2]) if step else q[:, 1:-1]
        k = q.argmin(1)
        c = np.clip(k, 1, 2 * m - 1)
        a, b, e = q[at, c - 1], q[at, c], q[at, c + 1]
        go = np.clip(.5 * (a - e) / np.maximum(a + e - 2 * b, 1e-3), -1, 1) * (k == c) + k - m
        px, py = np.float32(px + go * nx), np.float32(py + go * ny)
    Y, Z, far = cut(y), cut(V), max(1, int(round(.25 * s)))
    if step:
        up = np.where(Y[:, n + 1] >= Y[:, n - 1], 1, -1)[:, None]
        r, l = _shoulder(Y[:, n:] * up, s), _shoulder(-Y[:, n::-1] * up, s)                     # noqa: E741
    else:
        r, l = _shoulder(Y[:, n:], s), _shoulder(Y[:, n::-1], s)                                # noqa: E741
    good = (l < n) & (r < n) & (l > 0) & (r > 0)
    near = _neighbours(px, py, nx, ny, size, y.shape, n)
    l, r = (np.minimum(np.rint(q), np.maximum(g // 2, 1)).astype(int) for q, g in zip(_bounded([np.float32(l), np.float32(r)], good, size, s), near))      # noqa: E741

    def colour(k, way, gap):
        return (Z[at, np.clip(n + way * k, 0, 2 * n)] + Z[at, np.clip(n + way * np.minimum(k + far, np.maximum(gap // 2, k)), 0, 2 * n)]) / 2
    side = colour(l, -1, near[0]), colour(r, 1, near[1])
    return size, np.float32(np.column_stack([px, py])), np.column_stack([nx, ny]), Y, Z, side, [np.where(g > CLOSE * s, q, 0) for q, g in zip((l, r), near)], t


def _apart(size, joined, *values):
    """つなげて読んだ値を、線ごとに分ける"""
    ends = np.cumsum([0, *size])
    return [Stroke(*(v[a:b] for v in values), joined=j) for a, b, j in zip(ends[:-1], ends[1:], joined)]


def _tops(v, nx, ny, slack):
    """横切る向きに見て、となりより高い所"""
    gx, gy = np.meshgrid(np.arange(v.shape[1], dtype=np.float32), np.arange(v.shape[0], dtype=np.float32))
    return (v >= _remap(v, gx + nx, gy + ny) - slack) & (v >= _remap(v, gx - nx, gy - ny) - slack)


def find(V, s, least=6.):
    """V：描く細かさの絵（RGB）の、暗い線"""
    y = soft(V @ WEIGHT, .3 * s)
    nx, ny, bend = _across(*(cv2.Sobel(y, cv2.CV_32F, a, b, ksize=3) / 4 for a, b in ((2, 0), (0, 2), (1, 1))), s)
    found = _follow(thin8(_tops(-y, nx, ny, .02) & (bend * s * s > least)), s)
    if not found:
        return []
    size, at, way, Y, Z, (L, R), (l, r), t = _cuts(V, y, found, s)                              # noqa: E741
    k, n = np.arange(len(at)), len(t) // 2
    deep, inside = np.minimum(Y[k, n - l], Y[k, n + r]) - Y[:, n], ((t[None] <= r[:, None]) & (t[None] >= -l[:, None]))[..., None]
    ink = ((np.where((t < 0)[None, :, None], L[:, None], R[:, None]) - Z) * inside).sum(1)
    M, G = (L + R) / 2, R - L                                                      # 中心のわずかなずれを、色から見積もる：線は「両側の色を、同じ割合だけ暗くした物」に近い
    mm, mg, gg = (M * M).sum(1), (M * G).sum(1), (G * G).sum(1)
    off = np.clip((mg * (M * ink).sum(1) - mm * (G * ink).sum(1)) / (mm * (gg + 900.) - mg * mg + 1e-3), -.6 * s, .6 * s) * np.clip((np.sqrt(gg) - 15) / 40, 0, 1)
    ink, at = ink + off[:, None] * G, at - off[:, None] * way
    seen = (l > 0) & (r > 0)
    sure = ramp(np.where(seen & (ink @ WEIGHT > 0), deep, 0), *SEEN)
    more = np.column_stack([ink @ WEIGHT, M @ WEIGHT - Z[:, n] @ WEIGHT, Z[:, n]])
    out = _apart(size, [j for _, j in found], at, L, R, np.float32(np.column_stack([l, r])), np.float32(sure), np.float32(more))
    for q, v in zip(out, np.split(np.float32(seen), np.cumsum(size)[:-1])):
        q.side = v
    return out


def borders(V, s, least=5.):
    """V：線を抜いた塗りの絵の、塗りと塗りの境"""
    g = soft(V, .3 * s)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    nx, ny, big = _across((x * x).sum(2), (y * y).sum(2), (x * y).sum(2), s)
    big = np.sqrt(np.maximum(big, 0))
    found = _follow(thin8(_tops(big, nx, ny, 1e-3) & (big * s > least)), s, 2 * LONG)
    if not found:
        return []
    size, at, _, _, Z, (L, R), (l, r), t = _cuts(V, g @ WEIGHT, found, s, True)                 # noqa: E741
    D, n = R - L, len(t) // 2
    far = np.linalg.norm(D, axis=1)
    q = (Z * (D / (far[:, None] + 1e-3))[:, None]).sum(2)
    broad = far / np.maximum(np.abs(q[:, n - 1:n + 3] - q[:, n - 2:n + 2]).max(1), 1e-3)
    sure = ramp(np.where((l > 0) & (r > 0), np.abs(D).max(1), 0), *STEP)
    return _apart(size, [j for _, j in found], at, L, R, np.float32(np.column_stack([l, r])), np.float32(sure), np.float32(broad[:, None]))


def thinnest(found, s):
    """この絵の、いちばん細い線の、量÷深さ（描く絵の px）"""
    q = np.concatenate([p.more[(p.sure > .8) & (p.more[:, 1] > 15)] for p in found] or [np.zeros((0, 5))])
    return float(np.clip(np.quantile(np.maximum(q[:, 0], 0) / np.maximum(q[:, 1], 3.), .2), .8 * s, 2. * s)) if len(q) > 50 else 1.4 * s


def steady(found, s, least):
    """線ごとに、「線」か「先の細い形」かを決める。形は、ここでは引き直さない（両側の縁を、境として立てる）。線は、太さを、同じ線の、ふつうに読めた所で
    そろえる：隣の影とくっついて太く見えた所も、同じ線として続ける。ただし、両側とも線の色に近い所は、太い物の中に入っているので、そこで止める"""
    for p in found:
        ink, deep = p.more[:, 0], p.more[:, 1]
        broad, good, seen = np.maximum(ink, 0) / np.maximum(deep, 3.), p.sure > .5, p.side
        p.side = p.sure
        if good.sum() < LONG * s:
            continue
        shape = float(ramp(np.quantile(broad[good], .75) / least, *TAPER))
        p.sure = p.sure * (1 - shape)
        if shape > .5:
            continue
        usual = np.median(broad[good])
        fine = good & (broad < SWOLLEN[0] * usual)
        if fine.sum() < 4:
            continue
        inside = np.maximum(*(q @ WEIGHT - np.median(q[fine], 0) @ WEIGHT for q in (p.left, p.right))) < -.45 * np.median(deep[fine])
        p.sure = p.sure * np.float32(1 - ramp(broad / usual, *SWOLLEN))
        p.alive = np.float32(1 - ND.maximum_filter1d(np.float32(inside), int(.5 * s) | 1))
        p.side = np.maximum(p.sure, seen)
    return found


def even(found, s, gap=GAP, place=PLACE, tone=TONE, stay=STAY, long=LONG, share=0.):
    """線に沿ってならす。読めない所は、同じ線の、読めた所から埋める → 線ごとの表（列は AT から先）。share：読めた所が、この割合より少ない線は捨てる"""
    out = []
    for p in found:
        w, n = p.sure, len(p.sure)
        if (w > .5).sum() < max(long * s, share * n):
            continue
        size, k = int(gap * s) | 1, np.arange(n)
        live = p.alive if p.alive is not None else ND.minimum_filter1d(ND.maximum_filter1d(np.pad(w, size, mode="constant"), size), size)[size:-size]

        def fill(v, seen):
            return np.stack([np.interp(k, k[seen], c[seen]) for c in v.T], 1)

        def near(v, seen):
            return ND.gaussian_filter1d(fill(v, seen), .7 * s, axis=0, mode="nearest")

        def flat(v, seen):
            return ND.gaussian_filter1d(ND.median_filter(fill(v, seen), size=(int(1.5 * s) | 1, 1), mode="nearest"), tone * s, axis=0, mode="nearest")
        keep = np.clip(np.minimum(k, k[::-1]) / (1.5 * place * s), 0, 1)            # 端は動かさない
        go = (ND.gaussian_filter1d(p.at, place * s, axis=0, mode="nearest") - p.at) * keep[:, None]
        go *= np.minimum(1, stay * s / np.maximum(np.hypot(*go.T), 1e-3))[:, None]
        side, e = (p.side if p.side is not None else w) > .35, int(2 * s)
        q = np.pad(np.float32(live), e, mode="edge")                                # つながっていない端は、細く消える
        q[:e] *= p.joined[0]
        q[-e:] *= p.joined[1]
        out.append(np.float32(np.column_stack([p.at + go, near(p.left, side), near(p.right, side), flat(p.wide, side), ND.gaussian_filter1d(q, .7 * s)[e:-e], flat(p.more, w > .35)])))
    return out


class Lay:
    """線のまわりの px を、いちばん近い線の、いちばん近い場所に結びつける。線を少し動かしても、結びつきは使い回せる"""

    def __init__(s, table, shape, reach):
        h, w = shape
        A = np.concatenate(table)
        of = np.repeat(np.arange(len(table)), [len(p) for p in table])
        same, n = of[1:] == of[:-1], len(A)
        s.first, s.last = np.append(True, ~same), np.append(~same, True)
        B = np.rint(np.vstack([A[:, :2], (A[1:, :2] + A[:-1, :2])[same] / 2])).astype(int)
        src = np.concatenate([np.arange(n), np.flatnonzero(same)])
        ok = (B[:, 0] >= 0) & (B[:, 0] < w) & (B[:, 1] >= 0) & (B[:, 1] < h)
        far, idx = np.ones((h, w), np.uint8), np.zeros((h, w), np.int32)
        idx[B[ok, 1], B[ok, 0]] = src[ok]
        far[B[ok, 1], B[ok, 0]] = 0
        d, (iy, ix) = ND.distance_transform_edt(far, return_indices=True)
        s.y, s.x = np.nonzero(d <= reach + 1)
        i = idx[iy[s.y, s.x], ix[s.y, s.x]]
        best, s.seg = np.full(len(i), 1e9, np.float32), np.zeros(len(i), np.int64)
        for o in (-2, -1, 0, 1):
            j = np.clip(i + o, 0, n - 2)
            q = np.where((of[j] == of[j + 1]) & (of[j] == of[i]), s._project(A, j)[1], 1e9)
            go = q < best
            best, s.seg = np.where(go, q, best), np.where(go, j, s.seg)
        s.put(table)

    def _project(s, A, j):
        """区間 j のどこが近いか → (0〜1, 距離, 区間の向きに見た位置, 区間の長さ, 符号つきの距離)"""
        a, d = A[j, :2], A[j + 1, :2] - A[j, :2]
        m = (d * d).sum(1) + 1e-9
        ox, oy = s.x - a[:, 0], s.y - a[:, 1]
        v = (ox * d[:, 0] + oy * d[:, 1]) / m
        u = np.clip(v, 0, 1)
        return u, np.hypot(ox - u * d[:, 0], oy - u * d[:, 1]), v, np.sqrt(m), (-ox * d[:, 1] + oy * d[:, 0]) / np.sqrt(m)

    def put(s, table):
        """点の値を配る：b（px ごとの表の行）・d（線からの、符号つきの距離）・over（端からはみ出た長さ）"""
        A, j = np.concatenate(table), s.seg
        u, far, v, long, side = s._project(A, j)
        s.over = np.where((v < 0) & s.first[j], -v, np.where((v > 1) & s.last[j + 1], v - 1, 0)) * long
        s.d = np.where(s.over > 0, side, np.sign(side) * far)
        s.b = A[j] * (1 - u[:, None]) + A[j + 1] * u[:, None]
        return s


def sides(V, at: Lay, much=1.):
    """線・境のまわりを、両側の色で塗り分けた絵"""
    b, half = at.b, np.clip(.5 + at.d, 0, 1)[:, None]
    band = np.where(at.d < 0, b[:, 8], b[:, 9])
    much = np.clip(1 - (np.abs(at.d) - band) / 1.5, 0, 1) * np.clip(1 - at.over / 1.5, 0, 1) * np.clip(b[:, LIVE], 0, 1) * much
    out, here = V.copy(), V[at.y, at.x]
    out[at.y, at.x] = here + (b[:, LEFT] * (1 - half) + b[:, RIGHT] * half - here) * much[:, None]
    return out


def around(at: Lay, s, shape):
    """線・境のそば（両側の地が始まる所の、少し先まで）か、0〜1"""
    out, band = np.zeros(shape, np.float32), np.where(at.d < 0, at.b[:, 8], at.b[:, 9])
    out[at.y, at.x] = np.clip(1.5 - (np.abs(at.d) - band) / s, 0, 1) * np.clip(1.5 - at.over / s, 0, 1) * np.clip(at.b[:, LIVE], 0, 1)
    return out


def brush(at: Lay, s, shape, dark, ink):
    """(線の濃さ, 線の色)。dark：見えている線を、何倍の濃さまで集めるか（その分、細くなる）。ink：この絵の、いちばん濃いインクの明るさ"""
    b, fine = at.b, FINE * s
    L, R, much, deep, core = b[:, LEFT], b[:, RIGHT], np.maximum(b[:, INK], 0), np.maximum(b[:, DEEP], 3.), np.maximum(b[:, CORE], 0)
    M = (L + R) / 2
    m = M @ WEIGHT
    to = np.minimum(deep * dark, np.maximum(m - ink, 1.))
    wide = np.maximum(much / to, .25)
    to = np.where(wide < fine, much / np.sqrt(wide * fine), to)                     # 細くなりすぎる線は、薄いままにする
    wide = np.maximum(wide, np.minimum(np.sqrt(wide * fine), fine))
    a, c = M + (core - M) * (to / deep)[:, None], core * np.clip((m - to) / np.maximum(core @ WEIGHT, 1.), 0, 1)[:, None]
    apart = np.clip((np.abs(R - L).max(1) - 20) / 40, 0, 1)[:, None]                # 両側の色が違う所では、芯の色を、そのまま濃くする
    line, tint = np.zeros(shape, np.float32), np.zeros((*shape, 3), np.float32)
    line[at.y, at.x] = np.clip(.5 + wide / 2 - np.abs(at.d), 0, 1) * np.clip(1 - at.over / 1.5, 0, 1) * np.minimum(wide, 1) * np.clip(b[:, LIVE], 0, 1)
    tint[at.y, at.x] = np.clip(a * (1 - apart) + c * apart, 0, 255)
    return line, tint


def tune(table, off, s, blur, much=.7):
    """入力との外れ off（描く細かさに広げた物）から、線の位置と、インクの量を直す。blur：入力のぼけ（描く絵の px）"""
    n = int(round(2 * blur))
    t = np.arange(-n, n + 1, dtype=np.float32)
    g = np.exp(-t * t / (2 * blur * blur)) / (blur * (2 * np.pi) ** .5)
    dg = -t / blur ** 2 * g
    g0, g1, out = (g * g).sum(), (dg * dg).sum(), []
    for p in table:
        d = np.gradient(ND.gaussian_filter1d(p[:, AT], .5 * s, axis=0, mode="nearest"), axis=0)
        k = np.hypot(d[:, 0], d[:, 1]) + 1e-6
        nx, ny = -d[:, 1] / k, d[:, 0] / k
        Z = _look(off, p[:, :1] + t * nx[:, None], p[:, 1:2] + t * ny[:, None])
        M, G = (p[:, LEFT] + p[:, RIGHT]) / 2, p[:, RIGHT] - p[:, LEFT]
        ink = M * (p[:, INK] / np.maximum(M @ WEIGHT, 8.))[:, None]
        zg, zd = np.einsum("ntc,t->nc", Z, g), np.einsum("ntc,t->nc", Z, dg)        # 外れ = c·(−G g ＋ ink g') ＋ a·(−M g)
        aa, bb, ab = (G * G).sum(1) * g0 + (ink * ink).sum(1) * g1 + 60 * g0, (M * M).sum(1) * g0 + 900 * g0, (G * M).sum(1) * g0
        u, v, det = -(G * zg).sum(1) + (ink * zd).sum(1), -(M * zg).sum(1), aa * bb - ab * ab
        w = np.clip(p[:, LIVE], 0, 1) + 1e-3

        def flat(e):
            return ND.gaussian_filter1d(e * w, .8 * s, mode="nearest") / ND.gaussian_filter1d(w, .8 * s, mode="nearest") * much
        c, a = np.clip(flat((u * bb - v * ab) / det), -.35 * s * much, .35 * s * much), flat((v * aa - u * ab) / det)
        p = p.copy()
        p[:, 0] += c * nx
        p[:, 1] += c * ny
        p[:, INK] = np.maximum(p[:, INK] + a * (M @ WEIGHT), .15 * p[:, INK])
        out.append(np.float32(p))
    return out


def redraw(X, H, s, ink, dark, blur, off, turns=3):
    """X：ぼけを解いた絵。H：境まで立てた、線の下地（どちらも、入力の s 倍）。off(絵)：その絵を、ぼかして縮めた時の、入力との外れ
    → (線を抜いた塗り, 線の濃さ, 線の色, 線や境が読めた所のそばか 0〜1)"""
    shape = X.shape[:2]
    base, line, tint, near = H, np.zeros(shape, np.float32), np.zeros_like(X), np.zeros(shape, np.float32)
    found = find(X, s)
    table = even(steady(found, s, thinnest(found, s)), s)
    r = 2 * int(round(.8 * s)) + 1
    dot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    if table:
        at = Lay(table, shape, REACH * s + 1)
        for i in range(turns + 1):
            (line, tint), base, near = brush(at, s, shape, dark, ink), sides(H, at), around(at, s, shape)
            base = base + (cv2.morphologyEx(base, cv2.MORPH_CLOSE, dot) - base) * soft(near, 1.)[..., None]                       # 抜き残しのごみ
            if i < turns:
                table = tune(table, cv2.resize(off(base + (tint - base) * line[..., None]), shape[::-1], interpolation=cv2.INTER_CUBIC), s, blur * s)
                at.put(table)
    edges = even(borders(base, s), s, 2., 1.2, 1., .15, 4., .6)
    if edges:
        q = np.concatenate(edges)
        q = q[q[:, LIVE] > .8, INK]                                                 # 境では、この列がにじみの幅
        least = float(np.clip(np.quantile(q, .2), .8 * s, 2.5 * s)) if len(q) > 50 else 1.4 * s
        at = Lay(edges, shape, REACH * s + 1)
        base, near = sides(base, at, 1 - ramp(at.b[:, INK] / least, 1.5, 2.4)), np.maximum(near, around(at, s, shape))
    return base, line, tint, near
