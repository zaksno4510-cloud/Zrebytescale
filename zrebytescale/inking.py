"""線入れと仕上げ：ぼけを解いた絵を、4 倍の細かさで描き上げる。塗りの透明感には触らず、線だけを整える。

  流れ    縁に沿った向きにだけならす → 画素の段々が消える（縁をまたがないので、ぼけない）
  線入れ  にじんで太く薄くなった線を、インクの量はそのままに、細く濃く集める。もう濃い線・太い線・面の境には、何もしない
  立てる  境の、にじんだ途中の色を、両側の色のどちらかに寄せる
  合わせ  ぼかして縮めた時に元の絵に戻るよう、ずれを足し戻す（描き足しすぎの歯止め）。最後に、証拠の無いすじを切る（clear.Proof）
"""
from __future__ import annotations

import cv2
import numpy as np

from .clear import LUMA, Proof, rgb, shrink, soft, ycc

DARK, LIGHT = 1.5, 1.1       # 暗い線・明るい線を、何分の一まで細くするか
FLOW = .6                    # 入力の px：流れに沿ってならす長さ（σ）
SHARP = .6                   # 境を立てる強さ
REACH = 1.2                  # 入力の px：線の中心から、地までの距離の上限
THICK = (1.1, 1.8)           # 入力の px：これより太い線は、細くしない
FAINT = (2., 6.)             # 0〜255：これより浅い谷は、線と見なさない
ROUNDS = 2


def _at(a, x, y):
    return cv2.remap(np.float32(a), np.float32(x), np.float32(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(*x.shape, *a.shape[2:])


def ramp(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _axis(c2, s2):
    """2 倍角 → 向き"""
    return np.float32(np.sqrt(np.clip((1 + c2) / 2, 0, 1))), np.float32(np.sqrt(np.clip((1 - c2) / 2, 0, 1)) * np.where(s2 >= 0, 1, -1))


class Flow:
    """縁の流れ。s：入力の 1 px の大きさ（描く絵の px）。道は一度だけ、半分の細かさで引いて、何度も使う"""

    def __init__(self, X, s, wide=.8, step=.5, many=4):
        h, w = X.shape[:2]
        H = 2 if s >= 3 and h % 2 == w % 2 == 0 else 1
        g = soft(X, .35 * s) if H == 1 else soft(cv2.resize(X, (w // 2, h // 2), interpolation=cv2.INTER_AREA), .35 * s / 2)
        x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0) / H, cv2.Sobel(g, cv2.CV_32F, 0, 1) / H
        xx, yy, xy = (soft((q).sum(2), wide * s / H) for q in (x * x, y * y, x * y))
        d = np.sqrt((xx - yy) ** 2 + 4 * xy * xy) + 1e-3
        c2, s2, sure = (xx - yy) / d, 2 * xy / d, d / (xx + yy + 60.)
        nx, ny = _axis(c2, s2)
        x, y = np.meshgrid(np.arange(g.shape[1], dtype=np.float32), np.arange(g.shape[0], dtype=np.float32))
        self.x, self.y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)) if H == 2 else (x, y)
        self.s, self.step, self.path = s, step * s, []
        go = np.float32(self.step / H)
        for sg in (1, -1):
            dx, dy = -sg * ny, sg * nx
            px, py = x + go * dx, y + go * dy
            for i in range(1, many + 1):
                if H == 1:
                    self.path.append((i, px, py))
                else:                                                            # ずれは、いちばん近い所の物をそのまま使う（向きの符号が変わる所で、混ざらないように）
                    self.path.append((i, *(o + 2 * cv2.resize(q - b, (w, h), interpolation=cv2.INTER_NEAREST) for o, q, b in ((self.x, px, x), (self.y, py, y)))))
                if i < many:
                    a, b = _at(c2, px, py), _at(s2, px, py)
                    m = np.sqrt(a * a + b * b) + 1e-6
                    qx, qy = _axis(a / m, b / m)
                    f = np.where(-qy * dx + qx * dy < 0, np.float32(-1), np.float32(1))                      # 進む向きをそろえる
                    dx, dy = -qy * f, qx * f
                    px, py = px + go * dx, py + go * dy
        if H == 2:
            c2, s2, sure = (cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR) for q in (c2, s2, sure))
            m = np.sqrt(c2 * c2 + s2 * s2) + 1e-6
            nx, ny = _axis(c2 / m, s2 / m)
        self.sure, self.nx, self.ny = sure, nx, ny                               # nx・ny：縁を横切る向き

    def along(self, A, length, much=1.):
        """流れに沿った平均。length：入力の px（σ）。much：かけ具合（px ごとでもよい）"""
        A = np.float32(A)
        far, all_ = np.zeros_like(A), 0.
        for i, px, py in self.path:
            v = float(np.exp(-(i * self.step / self.s) ** 2 / (2 * length ** 2)))
            far = cv2.scaleAdd(_at(A, px, py), v, far).reshape(A.shape)
            all_ += v
        much = np.float32(much)
        if much.ndim and A.ndim == 3:
            much = much[..., None]
        return (A + far * much) / (1 + all_ * much)


PART = 4096, 8                                                   # いちどに断面を見る px（幅 × 段）


def _valleys(v, X, sure, x, y, nx, ny, n, s, sg, most, end):
    """縁を横切る断面から、線を読む。x・y：見る px → (重さ, 中心までのずれ, 細める倍率, 地の明るさ, 線の色)"""
    def at(a, t):
        return _at(a, x + t * nx, y + t * ny)
    off = np.arange(4 * n + 1, dtype=np.float32) - 2 * n
    order, off3 = np.arange(4 * n + 1)[:, None, None], off[:, None, None]
    Q = np.stack([at(v, t) for t in off])                                        # 断面（-2n〜2n px）
    i = (Q[n:3 * n + 1] + np.abs(off3[n:3 * n + 1]) * np.float32(4 / n)).argmin(0) + n                    # いちばん近い谷
    left, right = np.where((order <= i) & (order >= i - n), Q, np.float32(-1e9)), np.where((order >= i) & (order <= i + n), Q, np.float32(-1e9))
    la, ra = left.argmax(0), right.argmax(0)                                     # その両側の、いちばん高い所
    L, R, low = (np.take_along_axis(q, k[None], 0)[0] for q, k in ((left, la), (right, ra), (Q, i)))
    ground = np.minimum(L, R)
    deep = np.where((i <= n) | (i >= 3 * n), 0, np.maximum(ground - low, 0))     # 両側とも中心より高い時だけ、線
    real = ramp(deep, *FAINT) * sure
    body = np.maximum(ground - Q, 0) * ((order >= la) & (order <= ra))
    broad = body.sum(0) / np.maximum(deep, 1) / s                                # 線の太さ
    half = np.maximum(body - .5 * deep, 0)
    c = (half * off3).sum(0) / np.maximum(half.sum(0), 1e-3)                     # 線の中心（左右どちらから見ても同じになる、重心）
    by = 1 + (np.clip(np.maximum(ground - end * sg, 0) / np.maximum(deep, 1), 1, most) - 1) * (1 - ramp(broad, *THICK))      # 濃くできる余地と太さで決まる、細める倍率
    a = np.clip(.5 + (R - L) / (.2 * deep + 4), 0, 1)[..., None]                 # 地の色：中心に近い側。同じくらいなら、両方の平均
    side = a * at(X, np.float32(la - 2 * n)) + (1 - a) * at(X, np.float32(ra - 2 * n))
    tint = (at(X, c) - side) / np.maximum(deep, 2.)[..., None]
    return np.float32(np.dstack([real, c, by, ground, tint])).reshape(-1, 7)


def lines(X, F, dark=DARK, light=LIGHT, ink=0., glow=255.):
    """線入れ。ink・glow：この絵の、いちばん濃いインク・いちばん明るい線の明るさ（これを超えて濃く・明るくはしない）"""
    s, n = F.s, int(round(REACH * F.s))
    y = soft(X @ LUMA, .25 * s)
    sure = np.clip(F.sure * 1.8 - .35, 0, 1)
    out, box, wide = X.copy(), np.ones((2 * n + 1, 2 * n + 1), np.uint8), PART[0]
    for sg, most, end in ((1, dark, ink), (-1, light, glow)):
        if most <= 1:
            continue
        v = y * sg                                                               # 谷のある所だけ、縁を横切る断面を見る
        row, col = np.nonzero((sure > 0) & (cv2.dilate(np.uint8(cv2.morphologyEx(v, cv2.MORPH_CLOSE, box) - v > .5), box[:3, :3]) > 0))
        if not len(row):
            continue
        fill = -len(row) % wide                                                  # px の並びを、細長い絵として扱う
        row, col = np.pad(row, (0, fill), mode="edge").reshape(-1, wide), np.pad(col, (0, fill), mode="edge").reshape(-1, wide)
        nx, ny = F.nx[row, col], F.ny[row, col]
        got = np.vstack([_valleys(v, X, sure[row[a:a + PART[1]], col[a:a + PART[1]]], np.float32(col[a:a + PART[1]]), np.float32(row[a:a + PART[1]]), nx[a:a + PART[1]], ny[a:a + PART[1]], n, s, sg, most, end)
                         for a in range(0, len(row), PART[1])]).reshape(*row.shape, 7)
        real = got[..., 0]
        if not (real > .01).any():
            continue
        w = real + 1e-4
        page = np.zeros((*y.shape, 8), np.float32)
        page[row, col] = m = np.dstack([w, w * got[..., 1] * nx, w * got[..., 1] * ny, w[..., None] * got[..., 2:]])
        for k, px, py in F.path:                                                 # 線に沿って、そろえる
            m = cv2.scaleAdd(_at(page, px[row, col], py[row, col]), float(np.exp(-(k * F.step / s) ** 2 / (2 * 1.2 ** 2))), m)
        m[..., 1:] /= m[..., :1]
        c, by, ground, tint = m[..., 1] * nx + m[..., 2] * ny, m[..., 3], m[..., 4], m[..., 5:]
        now = np.zeros(y.shape, np.float32)
        now[row, col] = mine = np.maximum(ground - v[row, col], 0)
        go = (1 - by) * c
        new = np.maximum(_at(now, col + go * nx, row + go * ny), 0) * by         # 中心から by 倍遠い所の深さを、by 倍に
        new = np.minimum(new, np.maximum(ground - end * sg, 0))
        out[row, col] += tint * ((new - mine) * real)[..., None]
    return np.clip(out, 0, 255)


def shock(X, F, much):
    """境の途中の色を、両側の色のどちらかへ寄せる"""
    s = F.s
    g = soft(X @ LUMA, .4 * s)
    xx, yy, xy = cv2.Sobel(g, cv2.CV_32F, 2, 0), cv2.Sobel(g, cv2.CV_32F, 0, 2), cv2.Sobel(g, cv2.CV_32F, 1, 1)
    bend = xx * F.nx * F.nx + 2 * xy * F.nx * F.ny + yy * F.ny * F.ny
    r = max(.5, .12 * s)
    A, B = _at(X, F.x + r * F.nx, F.y + r * F.ny), _at(X, F.x - r * F.nx, F.y - r * F.ny)
    a, b, y = A @ LUMA, B @ LUMA, X @ LUMA
    dark, light = np.where((a <= b)[..., None], A, B), np.where((a > b)[..., None], A, B)
    to = np.where((bend > 0)[..., None], np.where((np.minimum(a, b) < y)[..., None], dark, X), np.where((np.maximum(a, b) > y)[..., None], light, X))
    return X + (to - X) * (np.clip(np.abs(bend) * max(.4 * s, 1) / 1.5, 0, 1) * much)[..., None]


def small(X, k):
    return X if k == 1 else cv2.resize(X, (X.shape[1] // k, X.shape[0] // k), interpolation=cv2.INTER_AREA).reshape(X.shape[0] // k, X.shape[1] // k, -1)


def crisp(X, s, rounds):
    """境の途中の色を、両側の色のどちらかへ寄せ切る。最後に、縁に沿ってならして、段々を消す"""
    for _ in range(rounds):
        F = Flow(X, s)
        X = shock(F.along(X, .5, np.clip(F.sure * 1.4 - .25, 0, 1)), F, 1.)
    F = Flow(X, s)
    return F.along(soft(X, .12 * s), .7, np.clip(F.sure * 1.6 - .3, 0, 1))


def missed(X, pic, dirt):
    """描いた絵 X を、ぼかして縮めた時の、入力 pic との外れ"""
    return np.float32(pic) - shrink(small(X, X.shape[1] // pic.shape[1] // 2), dirt.blur, dirt.over)


def stand(X, pic, dirt, rounds=(2, 2), much=.7):
    """ぼけを解いた絵 X の、境を立て切った物。ぼかして縮めると入力に戻るように、外れを足しては立て直す。rounds：立てる回数（初め, 足した後…）"""
    s = X.shape[1] / pic.shape[1]
    H, add = crisp(X, s, rounds[0]), 0
    for n in rounds[1:]:
        add = add + much * cv2.resize(missed(H, pic, dirt), X.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        H = np.clip(crisp(np.float32(X + add), s, n), 0, 255)
    return H


def fit(X, pic, blur, noise=0., bleed=None, over=0., b=.8):
    """ぼかして縮めた時の、元の絵とのずれを足し戻す（雑音ぶんは追わない）。色は、色のにじみ bleed で比べる（でないと、にじんだ色へ引き戻す）"""
    k = X.shape[1] // pic.shape[1]
    q = ycc(small(X, k // 2))
    r = ycc(pic) - np.dstack([shrink(q[..., :1], blur, over), shrink(q[..., 1:], blur if bleed is None else bleed, over)])
    if noise > 2:
        r = np.sign(r) * np.maximum(np.abs(r) - noise / 2, 0)
    return np.clip(X + b * rgb(cv2.resize(r, X.shape[1::-1], interpolation=cv2.INTER_CUBIC)), 0, 255)


def finish(X, pic, blur, noise=0., bleed=None, dark=DARK, light=LIGHT, sharp=SHARP, ink=0., glow=255., rounds=ROUNDS, proof: Proof | None = None, over=0.):
    """X：描く細かさ（入力の k 倍）に広げた、ぼけを解いた絵"""
    s = X.shape[1] / pic.shape[1]
    for i in range(rounds):
        F = Flow(X, s)
        X = F.along(X, FLOW, np.clip(F.sure * 1.4 - .25, 0, 1))
        if i == rounds - 1 and max(dark, light) > 1:
            X = lines(X, F, dark, light, ink, glow)
        if sharp:
            X = shock(X, F, sharp)
        X = fit(X, pic, blur, noise, bleed, over)
    return X if proof is None else np.clip(rgb(proof.cut(ycc(X))), 0, 255)
