"""性能の限界を測るための、難しい素材を計算で描く（自作。だれの絵も使っていない）。

細かさの足りない絵を「答え」にすると、拡大が良くなっても点が伸びない。ここの元の絵は入力の 8 倍の細かさで、題材ごとに 1 枚ずつ描く。
    sen   線：太さの変わる曲線・ペンのかけ線・渦・毛束      iro   色面：線の無い色の境（明るさが同じで色だけ違う境も）・細い色の筋・粒
    moyo  模様：16 種の模様を、回し、奥へ傾けて            ha    葉：重なり合う葉と草
    moji  文字：6〜16 px の和文と英文                     nuno  布と髪：しわで曲がった織り目・細い髪の流れ
    hoshi 解像の表：放射の縞と、周期 8〜1.1 px の縞
連番は、元の絵をずらして縮めて作る（shots）。人物の部位ごとの動き（ugoki）・明るさのゆれや外れ値（hazure）も作れる。
    python bench/hard.py <出力フォルダ> [種の番号] [題材 …]      （既定：種 1、全部。3840 の元の絵 <題材><種>.png を書く）
単位 u ＝ 入力の 1 画素 ＝ 元の絵の 8 画素。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

U = 8                    # 入力の 1 画素が、元の絵の何画素か
SIDE = 480               # 元の絵の一辺（u）
FONT = "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"
LATIN = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
WORDS = "春の海ひねもすのたりのたりかな古池や蛙飛びこむ水の音閑さや岩にしみ入る蝉の声菜の花や月は東に日は西に雀の子そこのけそこのけお馬が通る朝顔に釣瓶とられてもらひ水"
ROMAN = "The quick brown fox jumps over the lazy dog 0123456789 Sphinx of black quartz judge my vow Pack my box with five dozen liquor jugs "
PALETTE = [(38, 34, 48), (244, 238, 226), (196, 62, 58), (58, 92, 158), (238, 186, 72), (70, 138, 96), (228, 142, 120), (122, 86, 150), (96, 174, 196), (158, 112, 74),
           (246, 214, 206), (34, 66, 74), (206, 206, 214), (252, 248, 250), (150, 40, 72), (176, 200, 120)]


def _hue(r, near=None):
    """色をひとつ。near があれば、明るさはほぼ同じで色だけ違う色"""
    if near is None:
        return np.float32(PALETTE[r.integers(len(PALETTE))]) + r.normal(0, 8, 3)
    w = np.float32((.299, .587, .114))
    c = r.uniform(30, 225, 3)
    return np.float32(np.clip(c + (near @ w - c @ w), 0, 255))


def _canvas(c, side=SIDE):
    return np.full((side * U, side * U, 3), np.uint8(np.clip(c, 0, 255)), np.uint8)


def _col(c):
    return tuple(int(v) for v in np.clip(c, 0, 255))


def _wave(r, n, size, grain):
    """なめらかなでたらめの場（−1〜1 ほど）。grain：うねりの大きさ（u）"""
    m = max(int(size / U / grain), 1) + 4
    f = cv2.resize(np.float32(r.normal(0, 1, (m, m, n))), (size, size), interpolation=cv2.INTER_CUBIC)
    return f.reshape(size, size, n)


def _curve(points, m=24):
    """点を通るなめらかな曲線（Catmull-Rom）"""
    p = np.vstack([points[:1], points, points[-1:]])
    t = np.linspace(0, 1, m, endpoint=False)[:, None]
    seg = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    return np.vstack(seg + [points[-1:]])


def _stroke(img, line, wide, c):
    """太さの変わる線。line：(n,2) u、wide：(n,) u"""
    d = np.gradient(line, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    half = n * wide[:, None] / 2
    q = np.vstack([line + half, (line - half)[::-1]]) * U * 16
    a, b = line + half, line - half
    quads = np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1) * U * 16
    if len(q) > 3:
        for z in np.int32(np.rint(quads)):                              # 曲がりのきつい所で裏返らないよう、短い四角ずつ塗る
            cv2.fillConvexPoly(img, z, c, cv2.LINE_AA, 4)


def sen(r, side=SIDE):
    img = _canvas(PALETTE[13], side)
    area = side * side / 480 ** 2
    for _ in range(int(16 * area)):                                      # 色の下敷き
        at, k = r.uniform(0, side, 2), r.uniform(20, 60)
        a = np.sort(r.uniform(0, 2 * np.pi, 9))
        p = at + np.stack([np.cos(a), np.sin(a)], 1) * (k * r.uniform(.6, 1.2, 9))[:, None]
        cv2.fillPoly(img, [np.int32(_curve(np.vstack([p, p[:1]])) * U)], _col(_hue(r)), cv2.LINE_AA)
    ink = _col(PALETTE[0])
    for _ in range(int(20 * area)):                                      # かけ線
        at, a, gap, long = r.uniform(0, side, 2), r.uniform(0, np.pi), r.uniform(1.6, 4.5), r.uniform(16, 44)
        for turn in (0, .9)[: 1 + (r.random() < .4)]:
            d, n = np.float64([np.cos(a + turn), np.sin(a + turn)]), np.float64([-np.sin(a + turn), np.cos(a + turn)])
            for i in np.arange(-long / 2, long / 2, gap):
                s = at + n * (i + r.normal(0, .08)) + d * r.normal(0, 1.5)
                line = _curve(np.stack([s + d * q + n * r.normal(0, .15) for q in np.linspace(-long / 2, long / 2, 4)]), 6)
                _stroke(img, line, gap * r.uniform(.2, .36) * np.sin(np.linspace(.15, np.pi - .1, len(line))) ** .6, ink)
    for _ in range(int(6 * area)):                                       # 渦
        at, gap = r.uniform(30, side - 30, 2), r.uniform(2.4, 5)
        t = np.linspace(.5, 2 * np.pi * r.uniform(4, 8), 500)
        _stroke(img, at + np.stack([np.cos(t), np.sin(t)], 1) * (gap * t / 2 / np.pi)[:, None], np.full(500, gap * .28), ink)
    for _ in range(int(9 * area)):                                       # 毛束
        p, q = r.uniform(0, side, (4, 2)), r.normal(0, 1, (4, 2))
        p = p[0] + np.cumsum(r.normal(0, 26, (4, 2)), 0)
        for s in np.linspace(-1, 1, 26):
            line = _curve(p + q * (s * np.float64([9, 6, 3.5, .6]))[:, None], 12)
            _stroke(img, line, r.uniform(.3, .75) * np.sin(np.linspace(.5, np.pi - .03, len(line))), ink)
    for _ in range(int(46 * area)):                                      # 太さの変わる長い線
        p = r.uniform(0, side, 2) + np.cumsum(r.normal(0, 30, (r.integers(3, 7), 2)), 0)
        line = _curve(p)
        w = r.uniform(.5, 2.8) * np.sin(np.linspace(.03, np.pi - .03, len(line))) ** r.uniform(.4, 1.2)
        _stroke(img, line, w + .18, ink if r.random() < .8 else _col(_hue(r)))
    return img


def iro(r, side=SIDE):
    size = side * U
    n = int(420 * (side / 480) ** 2)
    seeds = np.full((size, size), 255, np.uint8)
    at = r.integers(0, size, (n, 2))
    seeds[at[:, 1], at[:, 0]] = 0
    which = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    f = _wave(r, 2, size, 16) * 3.2 * U + _wave(r, 2, size, 5) * .5 * U
    y, x = np.mgrid[:size, :size].astype(np.float32)
    which = cv2.remap(np.float32(which), x + f[..., 0], y + f[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101).astype(np.int32)
    first = np.stack([_hue(r) for _ in range(n + 1)])
    tint = np.stack([_hue(r, first[r.integers(n)]) if r.random() < .5 else c for c in first])
    img = tint[which]
    img = np.uint8(np.clip(img + _wave(r, 1, size, 60) * 7, 0, 255))
    for _ in range(int(150 * (side / 480) ** 2)):                        # 細い色の筋と粒
        p = r.uniform(0, side, 2)
        if r.random() < .5:
            line = _curve(p + np.cumsum(r.normal(0, 13, (4, 2)), 0))
            _stroke(img, line, r.uniform(.6, 2.4) * np.sin(np.linspace(.1, np.pi - .1, len(line))), _col(_hue(r)))
        else:
            cv2.circle(img, tuple(int(v * U * 16) for v in p), int(r.uniform(.5, 3) * U * 16), _col(_hue(r)), -1, cv2.LINE_AA, 4)
    return img


def _cell(u, v, p, q=None):
    q = q or p
    return np.floor(u / p), np.floor(v / q), np.mod(u / p, 1), np.mod(v / q, 1)


def _pattern(kind, u, v):
    """(0〜2 の番号の絵, 明るさ)。u・v：周期 1 の模様の座標"""
    one = np.ones_like(u)
    if kind == 0:                                                        # 縞
        return np.int32(np.mod(u, 1) < .5), one
    i, j, a, b = _cell(u, v, 1.)
    if kind == 1:                                                        # 市松
        return np.int32(np.mod(i + j, 2)), one
    if kind == 2:                                                        # 水玉
        s = np.mod(j, 2) * .5
        return np.int32(np.hypot(np.mod(u + s, 1) - .5, b - .5) < .3), one
    if kind == 3:                                                        # 平織り
        up = np.mod(i + j, 2) > .5
        t = np.where(up, a, b)
        w = np.where(up, b, a)
        return np.where(np.abs(t - .5) > .44, 2, np.int32(up)), .72 + .28 * np.sin(np.pi * t) * (.6 + .4 * np.sin(np.pi * w))
    if kind == 4:                                                        # れんが
        a = np.mod(u / 2 + np.mod(j, 2) * .5, 1)
        k = np.floor(u / 2 + np.mod(j, 2) * .5)
        tone = np.mod(np.sin(k * 12.99 + j * 78.2) * 4375.85, 1)
        return np.where((a < .07) | (b < .13), 1, 0), .8 + .3 * tone
    if kind == 5:                                                        # 青海波
        out = np.zeros(u.shape, np.int32)
        done = np.zeros(u.shape, bool)
        row = np.floor(v / .25)
        for k in range(5, -3, -1):                                       # 手前（下）の円から
            c = row + k
            d = np.hypot(np.mod(u + np.mod(c, 2) * .5, 1) - .5, v - c * .25 - .25)
            here = (d < .5) & ~done
            out[here] = np.int32(np.mod(np.floor(d[here] * 8.), 2))
            done |= here
        return out, one
    if kind == 6:                                                        # 麻の葉
        y = v / (np.sqrt(3) / 2)
        x = u - y / 2
        fx, fy = np.mod(x, 1), np.mod(y, 1)
        low = fx + fy < 1
        p = np.stack([np.where(low, 1 - fx - fy, fx + fy - 1), np.where(low, fx, 1 - fx), np.where(low, fy, 1 - fy)])
        line = p.min(0) < .035
        for s in range(3):
            o, q, w = p[s], p[(s + 1) % 3], p[(s + 2) % 3]
            line |= (np.abs(q - w) < .06) & (o >= np.maximum(q, w))
        return np.int32(line), one
    if kind == 7:                                                        # 格子（タータン）
        def band(t):
            return .5 * (t < .34) + .3 * ((t > .5) & (t < .56)) + .35 * ((t > .72) & (t < .84))
        return np.int32(((a > .6) & (a < .64)) | ((b > .6) & (b < .64))) * 2, 1.05 - .42 * (band(a) + band(b))
    if kind == 8:                                                        # 杉綾
        s = np.mod(i, 2) * 2 - 1
        return np.int32(np.mod(v * 2 + s * a * 1.6, 1) < .5), one
    if kind == 9:                                                        # 編み目
        t = np.abs(a - .5) * 2
        return np.where(t < .1, 2, 0), .55 + .45 * np.abs(np.sin(np.pi * (v + .55 * t)))
    if kind == 10:                                                       # 網
        return np.int32((np.minimum(a, 1 - a) < .1) | (np.minimum(b, 1 - b) < .1)), one
    if kind == 11:                                                       # 亀甲
        w = np.stack([u, u * .5 + v * np.sqrt(3) / 2, -u * .5 + v * np.sqrt(3) / 2])
        q = np.sort(np.abs(np.stack([np.cos(np.pi * w[0] * 2), np.cos(np.pi * w[1] * 2), np.cos(np.pi * w[2] * 2)]) - 0), axis=0)
        return np.int32(q[0] + q[1] < .35), one
    if kind == 12:                                                       # 瓦
        a = np.mod(u + np.mod(j, 2) * .5, 1)
        return np.where(b < .1 + .12 * (2 * a - 1) ** 2, 1, 0), .5 + .55 * np.sin(np.pi * a)
    if kind == 13:                                                       # 二重の輪
        d = np.hypot(a - .5, b - .5)
        return np.int32((np.abs(d - .4) < .06) | (np.abs(d - .22) < .05)), one
    if kind == 14:                                                       # 風車
        return np.int32((a > b) ^ (a + b > 1)), one
    return np.where(np.abs(np.mod(u + v, 1) - .5) < .14, 1, np.where(np.abs(np.mod(u - v, 1) - .5) < .14, 2, 0)), one   # あじろ


def moyo(r, side=SIDE):
    img = np.zeros((side * U, side * U, 3), np.float32)
    n = 4 if side >= 480 else max(side // 120, 1)
    m = side * U // n
    y, x = np.mgrid[:m, :m].astype(np.float32) / U
    kinds = r.permutation(16)
    for t in range(n * n):
        c, s = np.cos(a := r.uniform(0, np.pi)), np.sin(a)
        far = r.uniform(.0025, .008)                                     # 奥へ傾いた分：端で周期が半分ほどになる
        q = (x * np.cos(b := r.uniform(0, 6.3)) + y * np.sin(b)) * far
        q = 1 + q - q.min()
        big = r.uniform(3.2, 11.) * (1.6 if kinds[t % 16] in (4, 5, 6, 7, 12, 13) else 1.)
        u, v = (x * c + y * s) * q / big, (y * c - x * s) * q / big
        k, light = _pattern(int(kinds[t % 16]), u, v)
        one = _hue(r)
        two = _hue(r)
        while np.abs(one - two).max() < 60:
            two = _hue(r)
        tint = np.stack([one, two, _hue(r)])
        j, i = divmod(t, n)
        img[j * m:(j + 1) * m, i * m:(i + 1) * m] = tint[k] * light[..., None]
    return np.uint8(np.clip(img, 0, 255))


def ha(r, side=SIDE):
    img = _canvas((30, 44, 40), side)
    base = np.float32([(52, 88, 52), (86, 124, 58), (124, 156, 74), (168, 186, 92), (64, 104, 86), (150, 120, 60)])
    n = int(9000 * (side / 480) ** 2)
    f = _wave(r, 2, side * U, 60)
    for i in range(n):                                                   # 奥（暗い）から手前（明るい）へ
        p = r.uniform(-4, side + 4, 2)
        y, x = np.clip(np.int32(p[::-1] * U), 0, side * U - 1)
        long, a = r.uniform(4, 12) * (.5 + .7 * i / n), r.normal(0, .9) + f[y, x, 0]
        d, m = np.float64([np.cos(a), np.sin(a)]), np.float64([-np.sin(a), np.cos(a)])
        t = np.linspace(0, 1, 9)
        w = np.sin(np.pi * t ** .8) * long * r.uniform(.14, .26)
        mid = p + d * (t * long)[:, None] + m * ((t - .5) ** 2 * long * r.normal(0, .3))[:, None]
        c = base[r.integers(6)] * (.45 + .75 * i / n) * (1 + .25 * f[y, x, 1]) + r.normal(0, 7, 3)
        for sgn, k in ((1, 1.12), (-1, .86)):                            # 葉脈をはさんで、明るい側と暗い側
            cv2.fillPoly(img, [np.int32(np.vstack([mid, (mid + sgn * m * w[:, None])[::-1]]) * U * 16)], _col(c * k), cv2.LINE_AA, 4)
        if long > 7:
            _stroke(img, mid, np.full(9, .22), _col(c * 1.35))
    for _ in range(int(500 * (side / 480) ** 2)):                        # 草
        p = np.float64([r.uniform(0, side), side + 2 - abs(r.normal(0, side * .1))])
        bend, up = r.normal(0, 14), r.uniform(30, 90)
        line = _curve(np.stack([p, p + (bend * .2, -up * .5), p + (bend, -up)]), 10)
        _stroke(img, line, r.uniform(.8, 2.4) * np.linspace(1, .08, len(line)), _col(base[r.integers(1, 4)] * r.uniform(.6, 1.25)))
    return img


def moji(r, side=SIDE):
    from PIL import Image, ImageDraw, ImageFont
    img = _canvas(PALETTE[13], side)
    n = max(side // 160, 1)
    m = side * U // n
    for j in range(n):
        for i in range(n):
            back, ink = (PALETTE[13], PALETTE[0]) if r.random() < .5 else (_hue(r), _hue(r))
            while np.abs(np.float32(back) - np.float32(ink)).max() < 110:
                back, ink = _hue(r), _hue(r)
            page = Image.new("RGB", (m * 3 // 2, m * 3 // 2), _col(back))
            pen, y = ImageDraw.Draw(page), 0
            while y < m * 3 // 2:
                size = r.choice([6, 7, 8, 9, 10, 12, 14, 16]) * U
                latin = r.random() < .4
                k = r.integers(60)
                pen.text((-r.integers(size), y), ((ROMAN if latin else WORDS) * 3)[k:k + 90], _col(ink), ImageFont.truetype(LATIN if latin else FONT, int(size * (.8 if latin else 1))))
                y += int(size * 1.35)
            a = float(r.choice([0, 0, 90, r.uniform(-25, 25)]))
            page = np.asarray(page.rotate(a, Image.BICUBIC, fillcolor=_col(back)))
            o = m // 4
            img[j * m:(j + 1) * m, i * m:(i + 1) * m] = page[o:o + m, o:o + m]
    return img


def nuno(r, side=SIDE):
    size = side * U
    y, x = np.mgrid[:size, :size].astype(np.float32) / U
    f = _wave(r, 3, size, 40)
    fold = cv2.GaussianBlur(f, (0, 0), 6 * U)
    img = np.zeros((size, size, 3), np.float32)
    half = side // 2
    for t, (sy, sx) in enumerate(((0, 0), (0, half), (half, 0))):        # しわで曲がった織り目：3 枚の布
        w = np.s_[sy * U:(sy + half) * U, sx * U:(sx + half) * U]
        big, a = r.uniform(3., 6.), r.uniform(0, np.pi)
        u = (x[w] + fold[w][..., 0] * 9) / big
        v = (y[w] + fold[w][..., 1] * 9) / big
        k, light = _pattern([3, 7, 9, 8, 5, 10][r.integers(6)] if t else 3, u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a))
        g = cv2.Sobel(fold[w][..., 0], cv2.CV_32F, 1, 1, ksize=5)
        shade = 1 + .28 * np.tanh((g / max(float(g.std()), 1e-6))) * .8
        one, two = _hue(r), _hue(r)
        while np.abs(one - two).max() < 70:
            two = _hue(r)
        img[w] = np.stack([one, two, _hue(r)])[k] * (light * shade)[..., None]
    img = np.uint8(np.clip(img, 0, 255))
    hair = np.ascontiguousarray(img[half * U:, half * U:])
    hair[:] = _col((46, 32, 34))
    root, flow = np.float64([half * .5, -30.]), r.normal(0, 1, 4)
    for i in range(1500):                                                # 髪
        s = r.normal(0, 1)
        p = np.stack([root + (s * 22, 0), root + (s * 45 + flow[0] * 14, half * .4), root + (s * 62 + flow[1] * 26, half * .8), root + (s * 70 + flow[2] * 30, half * 1.4)])
        c = np.float32((92, 62, 54)) * r.uniform(.5, 1.5) + (70 if r.random() < .12 else 0)
        line = _curve(p + r.normal(0, 1.2, p.shape), 12)
        _stroke(hair, line, np.full(len(line), r.uniform(.25, .9)), _col(c))
    img[half * U:, half * U:] = hair
    return img


PERIODS = (8, 6, 5, 4, 3.5, 3, 2.7, 2.5, 2.3, 2.1, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1)


def bars(side=240):
    """解像の表の縞の場所：[(周期 u, 向き, (x, y, 幅, 高さ) u)]。向き 0：横に並ぶ　1：縦に並ぶ　2：斜め"""
    out, w, h = [], side // 10, side // 6
    for i, p in enumerate(PERIODS):
        for d in range(3):
            out.append((p, d, ((i % 10) * w, (d * 2 + i // 10) * h, w, h)))
    return out


def hoshi(r=None, side=240):
    """sin の縞（明暗 40〜215）。縞の周期ごとに、どれだけの濃さが戻ったかを読む"""
    s = np.full((side * U, side * U), 127.5, np.float32)
    for p, d, (x, y, w, h) in bars(side):
        v, u = np.mgrid[:h * U, :w * U].astype(np.float32) / U
        t = (u, v, (u + v) / np.sqrt(2))[d]
        a = np.sin(2 * np.pi * (t + .37) / p) * 87.5
        edge = np.minimum(np.minimum(u, w - u), np.minimum(v, h - v))
        s[y * U:(y + h) * U, x * U:(x + w) * U] += a * np.clip((edge - .6) / .8, 0, 1)
    return np.uint8(np.rint(np.repeat(s[..., None], 3, 2)))


SCENES = {"sen": sen, "iro": iro, "moyo": moyo, "ha": ha, "moji": moji, "nuno": nuno}


def paint(name: str, seed: int = 1, side: int = SIDE) -> np.ndarray:
    """元の絵（side×8 の RGB uint8）"""
    if name == "hoshi":
        return hoshi(side=side)
    r = np.random.default_rng(1000 * seed + list(SCENES).index(name))
    return cv2.GaussianBlur(SCENES[name](r, side), (0, 0), .7)


def shrink(big: np.ndarray, k: int) -> np.ndarray:
    """1/k に（画素の中の平均）"""
    return cv2.resize(np.float32(big), (big.shape[1] // k, big.shape[0] // k), interpolation=cv2.INTER_AREA)


def warp(big: np.ndarray, M: np.ndarray, fill=None) -> np.ndarray:
    """M：u での動き（元の場所 → 写真の場所）。真ん中を中心に"""
    h, w = big.shape[:2]
    c = np.float64([[1, 0, -(w - 1) / 2], [0, 1, -(h - 1) / 2], [0, 0, 1]])
    m = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    m[:2, 2] *= U
    border = {"borderMode": cv2.BORDER_REFLECT_101} if fill is None else {"borderValue": fill}
    return cv2.warpAffine(np.float32(big), (np.linalg.inv(c) @ m @ c)[:2], (w, h), flags=cv2.INTER_LINEAR, **border)


def move(dx=0., dy=0., turn=0., grow=1.):
    a = np.deg2rad(turn)
    return np.float64([[np.cos(a) * grow, -np.sin(a) * grow, dx], [np.sin(a) * grow, np.cos(a) * grow, dy]])


def lens(big: np.ndarray, blur: float, disc: float = 0.) -> np.ndarray:
    """レンズのぼけ。blur：σ（u）、disc：ピンぼけの円の半径（u）"""
    big = np.float32(big)
    if disc:
        n = int(np.ceil(disc * U)) * 2 + 1
        y, x = np.mgrid[:n, :n] - n // 2
        k = np.float32(np.clip(disc * U + .5 - np.hypot(x, y), 0, 1))
        big = cv2.filter2D(big, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT_101)
    return cv2.GaussianBlur(big, (0, 0), blur * U, borderType=cv2.BORDER_REFLECT_101) if blur else big


def shoot(big: np.ndarray, r, noise: float = 2., gain: float = 1.) -> np.ndarray:
    """縮めて、雑音を足して、0〜255 の整数にする"""
    a = shrink(big, U) * gain
    return np.uint8(np.clip(np.rint(a + r.normal(0, noise, a.shape)), 0, 255))


def shots(big: np.ndarray, n: int, seed: int = 0, noise: float = 2., blur: float = 0., disc: float = 0., turn: float = 0., reach: float = 1.5) -> list:
    """手ぶれの連番：n 枚。1 枚目は動かさない。turn：回り（度）・大きさのゆれ"""
    r = np.random.default_rng(seed)
    soft = lens(big, blur, disc)
    out = [shoot(soft, r, noise)]
    for _ in range(n - 1):
        out.append(shoot(warp(soft, move(*r.uniform(-reach, reach, 2), r.normal(0, turn) if turn else 0., 1 + r.normal(0, turn / 120) if turn else 1.)), r, noise))
    return out


def hazure(big: np.ndarray, n: int, seed: int = 0) -> list:
    """外れ値の多い連番：明るさのゆれ、JPEG の跡、2 枚はピンぼけ、横切る物、光のちらつき"""
    r = np.random.default_rng(seed)
    out, h, w = [], big.shape[0] // U, big.shape[1] // U
    soft = lens(big, 1.1)
    bad = set(r.choice(np.arange(1, n), 2, False).tolist()) if n > 4 else set()
    for i in range(n):
        a = warp(soft if i in bad else big, move(*r.uniform(-1.5, 1.5, 2)) if i else move())
        for _ in range(3 if i else 0):                                   # 横切る物
            p = r.uniform(0, 1, 2) * (w, h) * U
            cv2.ellipse(a, tuple(int(v) for v in p), (int(r.uniform(5, 14) * U), int(r.uniform(3, 8) * U)), r.uniform(0, 180), 0, 360, _col(_hue(r)), -1, cv2.LINE_AA)
        f = shoot(a, r, 1.5, 1. if not i else r.uniform(.86, 1.12))
        if i:
            f = np.clip(np.float32(f) + r.uniform(-6, 6), 0, 255).astype(np.uint8)
        for _ in range(4 if i else 0):                                   # 光のちらつき
            cv2.circle(f, tuple(int(v) for v in r.uniform(0, 1, 2) * (w, h)), int(r.integers(1, 4)), (255, 255, 250), -1)
        out.append(cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 82, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, 0x111111])[1], cv2.IMREAD_COLOR))
    return out


def ugoki(n: int, seed: int = 1, side: int = 240, noise: float = 1.5):
    """部位ごとに動く人物の連番：(写真 n 枚, 1 枚目の元の絵)。背景・胴（柄の服）・頭・左右の腕（袖は縞、手に文字の札）・ゆれる髪が、別々に動く"""
    r = np.random.default_rng(77 + seed)
    size = side * U
    back = paint("ha", seed + 4, side) if seed % 2 else paint("moyo", seed + 4, side)
    back = np.uint8(np.float32(back) * .55 + 80)
    cloth, plate = paint("nuno", seed + 4, 480)[:size, :size], paint("moji", seed + 4, 240)[:size, :size]
    skin, ink, hue = _col((250, 224, 206)), _col(PALETTE[0]), _col(PALETTE[2 + seed % 4])
    y, x = np.mgrid[:size, :size].astype(np.float32) / U
    stripe = np.where((np.mod((x + .4 * y) / 3.4, 1) < .5)[..., None], np.uint8(PALETTE[3]), np.uint8(PALETTE[13])).astype(np.uint8)

    def poly(points, tex=None, c=None, close=True):
        """輪郭つきの部品：(色, 濃さ)"""
        line = _curve(np.vstack([points, points[:1]]) if close else points)
        a, col = np.zeros((size, size), np.uint8), np.zeros((size, size, 3), np.uint8)
        cv2.fillPoly(a, [np.int32(line * U * 16)], 255, cv2.LINE_AA, 4)
        col[:] = c if tex is None else 0
        if tex is not None:
            col = tex.copy()
        _stroke(col, line, np.full(len(line), 1.3), ink)
        b = np.zeros((size, size, 3), np.uint8)
        _stroke(b, line, np.full(len(line), 1.3), (255, 255, 255))
        return np.float32(col), np.float32(np.maximum(a, b[..., 0]))[..., None] / 255
    m = side / 240
    P = lambda *q: np.float64(q).reshape(-1, 2) * m                      # noqa: E731
    body = poly(P(92, 112, 120, 104, 148, 112, 160, 170, 170, 236, 70, 236, 80, 170), cloth)
    arm1 = poly(P(98, 116, 84, 132, 58, 156, 48, 150, 70, 120, 90, 108), stripe)
    arm2 = poly(P(142, 116, 158, 130, 182, 152, 192, 146, 170, 118, 150, 108), stripe)
    card = poly(P(24, 126, 70, 120, 74, 168, 28, 174), plate)
    head = list(poly(P(120, 34, 146, 48, 146, 82, 120, 104, 94, 82, 94, 48), c=skin))
    face = np.uint8(head[0])
    for ex in (106, 134):
        cv2.ellipse(face, tuple(int(v * m * U) for v in (ex, 72)), (int(4.5 * m * U), int(6 * m * U)), 0, 0, 360, hue, -1, cv2.LINE_AA)
        cv2.circle(face, tuple(int(v * m * U) for v in (ex + 1.5, 69.5)), int(1.4 * m * U), (255, 255, 255), -1, cv2.LINE_AA)
        _stroke(face, _curve(P(ex - 6, 66, ex, 63.5, ex + 6, 66)), np.full(49, 1.1), ink)
    _stroke(face, _curve(P(113, 90, 120, 93, 127, 90)), np.full(49, .8), ink)
    head[0] = np.float32(face)
    locks = []
    for i in range(9):
        a = P(90 + 7.5 * i, 40 + 10 * abs(i - 4) ** .9 * .4, 92 + 7 * i, 24, 120, 22, 96 + 6.6 * i, 52 + 3 * (i % 3), 93 + 6.8 * i, 60 + 5 * (i % 2))
        col = _col(np.float32((96, 66, 88)) * (.8 + .06 * i))
        t = poly(a, c=col)
        c = np.uint8(t[0])
        for q in np.linspace(-1.6, 1.6, 4):
            _stroke(c, _curve(a[1:] + (q * m, 0)), np.full(73, .35), ink)
        locks.append((np.float32(c), t[1]))
    parts = [(back, None)] + [body, tuple(head), arm1, arm2, card] + locks
    centre = np.float64([[0, 0], [0, 40], [0, -16], [-24, -8], [26, -8], [-24, -8]] + [[0, -70]] * 9) * m
    walk = [np.zeros((len(parts), 3)) for _ in range(1)]
    for _ in range(n - 1):
        q = np.zeros((len(parts), 3))
        q[0] = (*r.uniform(-2, 2, 2), 0)
        q[1] = (*r.uniform(-1.5, 1.5, 2), r.normal(0, .5))
        q[2] = q[1] + (*r.uniform(-1.2, 1.2, 2), r.normal(0, 1.5))
        q[3] = q[1] + (0, 0, r.normal(0, 4))
        q[4] = q[1] + (0, 0, r.normal(0, 4))
        q[5] = q[3]
        for i in range(9):
            q[6 + i] = q[2] + (*r.normal(0, .35, 2), r.normal(0, 1.2))
        walk.append(q)

    def pose(q):
        pic = None
        for (col, a), (dx, dy, turn), c in zip(parts, q, centre):
            M = move(0, 0, turn)
            M[:, 2] = np.float64([dx, dy]) + c - M[:, :2] @ c
            if a is None:
                pic = warp(col, M)
                continue
            z = warp(a, M, 0.)[..., None]
            pic = pic * (1 - z) + warp(col, M) * z
        return pic
    first = pose(walk[0])
    return [shoot(first if i == 0 else pose(q), r, noise) for i, q in enumerate(walk)], np.uint8(np.clip(np.rint(first), 0, 255))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out, seed = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or [*SCENES, "hoshi"]:
        cv2.imwrite(str(out / f"{name}{seed}.png"), paint(name, seed, 240 if name == "hoshi" else SIDE)[..., ::-1])
        print(name, seed, flush=True)
