"""アニメ絵と文字の、答えのある素材を自分で描く（自作。著作物は使わない）。きれいモードの検査用。

  kao     顔の寄り：大きな目（なだらかな虹彩・光）、まつ毛、髪の束とつや、ほおの赤み
  kanban  町の看板：空のなだらかな色、いろいろな大きさ・向き・書体の文字
  fuki    ふきだし：小さな縦書きの字
  telop   字幕：絵の上の、縁取りのある白い字

元の絵は、入力の 1 px あたり U×U px で描く。spoil() で、ぼけ・引き伸ばし・JPEG・色のまだらを付けて「直す前の絵」にする。
使い方：python bench/anime.py <出力フォルダ> [種] [書体のファイル …]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hard import FONT, U, _col, _curve, _hue, _stroke, lens, shrink, ugoki          # noqa: E402

SIDE = 240                                # 入力の絵の大きさ（px）
SHOPS = ("喫茶ひまわり", "本日営業中", "花屋", "駅前通り", "パン工房", "古書店", "大売出し", "薬局", "氷", "写真館", "お弁当", "酒", "海の見える町", "すし処", "理容", "郵便局", "三丁目", "たい焼き")
TALK = ("もう行くのか", "待ってくれ", "ありがとう", "雨があがったね", "ここで会えるとは", "本当なの", "約束だよ", "静かに", "あの海を見に行こう", "夏が終わる前に", "聞こえるか", "おかえり")
KINDS = ("b06", "b10", "b16", "up2", "jpg", "iro")


def _soft(size: int, spots: list) -> np.ndarray:
    """やわらかい明るさの重なり：[(x, y, 広がり, 色, 濃さ)]（入力の px で）"""
    s = size // 8
    y, x = np.mgrid[:s, :s].astype(np.float32) * 8 / U
    out = np.zeros((s, s, 4), np.float32)
    for cx, cy, wide, c, a in spots:
        g = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * wide ** 2)) * a
        out[..., :3] += g[..., None] * np.float32(c)
        out[..., 3] += g
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_CUBIC)


def _lay(img: np.ndarray, soft: np.ndarray) -> np.ndarray:
    a = np.clip(soft[..., 3:], 0, 1)
    return np.float32(img) * (1 - a) + soft[..., :3] / np.maximum(soft[..., 3:], 1e-3) * a


def _fall(size: int, top, bottom) -> np.ndarray:
    t = (np.arange(size, dtype=np.float32) / size)[:, None, None]
    return np.broadcast_to(np.float32(top) * (1 - t) + np.float32(bottom) * t, (size, size, 3)).copy()


def _fill(img, line, c, edge=None, wide=1.1):
    cv2.fillPoly(img, [np.int32(line * U * 16)], _col(c), cv2.LINE_AA, 4)
    if edge is not None:
        _stroke(img, line, np.full(len(line), wide), _col(edge))


def kao(r, side=SIDE):
    size, ink = side * U, (44, 30, 40)
    hair, eye = _hue(r, (120, 90, 120)), _hue(r, (70, 120, 190))
    img = np.uint8(_lay(_fall(size, _hue(r, (150, 190, 230)), _hue(r, (240, 225, 215))), _soft(size, [(*r.uniform(0, side, 2), r.uniform(8, 26), r.uniform(200, 255, 3), .6) for _ in range(9)])))
    m = side / 240
    P = lambda *q: np.float64(q).reshape(-1, 2) * m                       # noqa: E731
    skin = np.float32((253, 230, 216))
    face = _curve(P(52, 60, 50, 130, 74, 186, 120, 218, 166, 186, 190, 130, 188, 60, 120, 20, 52, 60))
    _fill(img, face, skin, ink)
    img = _lay(img, _soft(size, [(78 * m, 158 * m, 11 * m, (250, 160, 150), .5), (162 * m, 158 * m, 11 * m, (250, 160, 150), .5), (120 * m, 60 * m, 30 * m, (226, 178, 176), .45)]))
    img = np.uint8(np.clip(img, 0, 255))
    y, x = np.mgrid[:size, :size].astype(np.float32) / U / m
    for cx in (84, 156):
        s = 1 if cx < 120 else -1
        white = _curve(P(cx - 21, 128, cx - 14, 113, cx + 4, 108, cx + 20, 118, cx + 18, 142, cx - 2, 150, cx - 17, 143, cx - 21, 128))
        _fill(img, white, (252, 250, 252))
        q = ((x - cx) / 14.5) ** 2 + ((y - 129) / 19) ** 2                 # 虹彩：上は暗く、下は明るい
        a = np.clip((1 - np.sqrt(q)) * 14.5 * U + .5, 0, 1)[..., None]
        t = np.clip((y - 110) / 38, 0, 1)[..., None]
        iris = np.float32(eye) * (.35 + 1.1 * t) + 60 * t ** 3
        ring = np.clip((np.sqrt(q) - .86) * 14.5 * U * .5, 0, 1)[..., None]
        pupil = np.clip((1 - np.sqrt(((x - cx) / 6) ** 2 + ((y - 128) / 9.5) ** 2)) * 6 * U * .5 + .5, 0, 1)[..., None]
        iris = iris * (1 - ring * .6) * (1 - pupil * .75)
        inside = np.zeros((size, size), np.uint8)
        cv2.fillPoly(inside, [np.int32(white * U * 16)], 255, cv2.LINE_AA, 4)
        a = a * (inside[..., None] / 255)
        img = np.uint8(np.clip(img * (1 - a) + iris * a, 0, 255))
        cv2.ellipse(img, (int((cx - 5) * m * U), int(119 * m * U)), (int(4.6 * m * U), int(6 * m * U)), 20, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int((cx + 6) * m * U), int(139 * m * U)), int(2.2 * m * U), (255, 255, 255), -1, cv2.LINE_AA)
        lash = _curve(P(cx - 23, 126, cx - 14, 111, cx + 4, 106, cx + 21, 116))
        _stroke(img, lash, 3.4 * np.sin(np.linspace(.35, 2.7, len(lash))) + .4, _col(ink))
        for t0 in (.1, .3, .5, .72, .9):                                   # まつ毛（先が細い）
            p = lash[int(t0 * (len(lash) - 1))] / m
            tip = p + np.float64([(t0 - .5) * 11 - s * 1, -5.5])
            _stroke(img, _curve(P(*p, *((p + tip) / 2 + (.5, -.4)), *tip), 8), np.linspace(1.7, .15, 17), _col(ink))
        brow = _curve(P(cx - 17, 96 - s * 2, cx, 90, cx + 17, 96 + s * 2))
        _stroke(img, brow, 1.9 * np.sin(np.linspace(.3, 2.9, len(brow))) + .2, _col(np.float32(hair) * .55))
    _stroke(img, _curve(P(120, 160, 117.5, 168, 121, 170)), np.linspace(.3, 1.1, 49), _col((190, 120, 110)))
    _stroke(img, _curve(P(106, 188, 120, 193, 134, 188)), 1.3 * np.sin(np.linspace(.3, 2.9, 49)) + .2, _col((150, 60, 70)))
    n = 13
    for i in list(range(n))[::2] + list(range(n))[1::2]:                   # 前髪と横の髪：束ごとに、つやと細い線
        t = i / (n - 1)
        x0, x1 = 120 + (t - .5) * 90, 34 + t * 172
        end = 104 + 90 * abs(t - .5) ** 1.3 * 2 + r.uniform(-8, 8)
        bend = r.uniform(-7, 7)
        w = r.uniform(9, 13)
        lock = np.vstack([_curve(P(x0 - w, 2, (x0 + x1) / 2 - w + bend, 48, x1 + bend * .3, end)), _curve(P(x1 + bend * .3, end, (x0 + x1) / 2 + w + bend, 52, x0 + w, 2))])
        tone = np.float32(hair) * r.uniform(.82, 1.12)
        col = np.zeros_like(img)
        col[:] = _col(tone)
        shine = np.exp(-((y - 34 - 10 * np.cos((x - 120) / 40)) / 6) ** 2)[..., None] * .55 + np.clip((y - 60) / 200, 0, .35)[..., None]
        col = np.uint8(np.clip(col * (1 - shine) + 255 * shine, 0, 255))
        for q in np.linspace(-.6, .6, 5):
            _stroke(col, _curve(P(x0 + q * w, 2, (x0 + x1) / 2 + q * w + bend, 50, x1 + bend * .3, end)), np.linspace(.55, .12, 49), _col(tone * .6))
        a = np.zeros((size, size), np.uint8)
        cv2.fillPoly(a, [np.int32(lock * U * 16)], 255, cv2.LINE_AA, 4)
        img = np.uint8(img * (1 - a[..., None] / 255) + col * (a[..., None] / 255))
        _stroke(img, lock, np.full(len(lock), .95), _col(ink))
    return img, []


def _letters(text: str, font: str, size: int, ink, back=None, edge=None, tall: bool = False):
    """文字の板：(色 RGBA, [(字, x, y, w, h)])。size は元の絵の px"""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(font, size)
    step, room = int(size * 1.08), size // 3
    w, h = (size + 2 * room, step * len(text) + 2 * room) if tall else (step * len(text) + 2 * room, size + 2 * room)
    page = Image.new("RGBA", (w, h), (*_col(back), 255) if back is not None else (*_col(edge if edge is not None else ink), 0))
    pen, boxes = ImageDraw.Draw(page), []
    for i, c in enumerate(text):
        x, y = (room, room + i * step) if tall else (room + i * step, room)
        a, b, p, q = pen.textbbox((0, 0), c, font=f)
        at = (x + (size - (p - a)) / 2 - a, y + (size - (q - b)) / 2 - b) if tall is None else (x + (size - (p - a)) / 2 - a, y)
        pen.text(at, c, (*_col(ink), 255), f, stroke_width=0 if edge is None else max(1, size // 10), stroke_fill=None if edge is None else (*_col(edge), 255))
        boxes.append((c, x, y, size, size))
    return np.asarray(page), boxes


def _put(img: np.ndarray, page: np.ndarray, x: float, y: float, turn: float = 0., slant: float = 0.):
    """板を、(x, y)（入力の px）を左上にして置く。返り値：行列"""
    c, s = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
    M = np.float64([[c, -s + slant, x * U], [s, c, y * U]])
    size = img.shape[1::-1]
    a = cv2.warpAffine(page[..., 3], M, size, flags=cv2.INTER_AREA)[..., None] / 255
    col = cv2.warpAffine(page[..., :3], M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img[:] = np.uint8(np.clip(np.rint(img * (1 - a) + col * a), 0, 255))
    return M


def _seat(boxes, M, size, font, edged=False):
    """字の場所：[(字, 四隅（入力の px）, 大きさ, 書体, 縁取り)]"""
    out = []
    for c, x, y, w, h in boxes:
        q = np.float64([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]]) @ M.T / U
        if (q > 1).all() and (q < size - 1).all():
            out.append((c, q, w / U, font, edged))
    return out


def kanban(r, side=SIDE, fonts=(FONT,)):
    size, ink = side * U, (40, 34, 48)
    img = np.uint8(np.clip(_lay(_fall(size, (92, 158, 224), (232, 240, 246)), _soft(size, [(r.uniform(0, side), r.uniform(10, side * .4), r.uniform(7, 20), (255, 255, 255), .7) for _ in range(12)])), 0, 255))
    x, seats = -6., []
    while x < side:                                                        # 店のならび
        w, top = r.uniform(46, 78), r.uniform(36, 80)
        wall = _hue(r, (206, 186, 160))
        P = np.float64([[x, top], [x + w, top], [x + w, side + 4], [x, side + 4], [x, top]])
        _fill(img, P, wall, ink, 1.3)
        shade = np.zeros((size, size), np.uint8)
        cv2.fillPoly(shade, [np.int32(np.float64([[x, top], [x + w * .22, top], [x + w * .22, side], [x, side]]) * U * 16)], 255, cv2.LINE_AA, 4)
        img = np.uint8(img * (1 - shade[..., None] / 255 * .16))
        for j in range(int((side - top) / 38)):
            for i in range(2):
                a, b = x + w * (.3 + .36 * i), top + 46 + 38 * j
                q = np.float64([[a, b], [a + w * .24, b], [a + w * .24, b + 18], [a, b + 18], [a, b]])
                _fill(img, q, _hue(r, (150, 190, 214)), ink, .9)
                _stroke(img, np.float64([[a + 3, b + 14], [a + 11, b + 3]]), np.full(2, 1.6), (240, 248, 252))
        x += w
    for _ in range(9):
        text, font = SHOPS[r.integers(len(SHOPS))], str(fonts[r.integers(len(fonts))])
        tall, high = r.random() < .4, r.choice([9, 11, 13, 16, 20, 26])
        back = _hue(r)
        front = _hue(r)
        while np.abs(np.float32(back) @ (.3, .59, .11) - np.float32(front) @ (.3, .59, .11)) < 90:
            back, front = _hue(r), _hue(r) if r.random() < .5 else np.float32((250, 248, 240))
        page, boxes = _letters(text, font, int(high * U), front, back, None, tall)
        page = page.copy()
        cv2.rectangle(page, (0, 0), (page.shape[1] - 1, page.shape[0] - 1), (*_col(ink), 255), int(1.4 * U))
        w, h = page.shape[1] / U, page.shape[0] / U
        if w > side - 8 or h > side - 8:
            continue
        for _ in range(30):                                                # 重ならない場所
            px, py = r.uniform(3, side - w - 3), r.uniform(3, side - h - 3)
            if all(px + w < a - 2 or px > c + 2 or py + h < b - 2 or py > d + 2 for a, b, c, d in [s[0] for s in seats]):
                M = _put(img, page, px, py, r.choice([0, 0, r.uniform(-7, 7)]), r.choice([0, 0, r.uniform(-.15, .15)]))
                seats.append(((px, py, px + w, py + h), _seat(boxes, M, side, font)))
                break
    return img, [c for _, s in seats for c in s]


def fuki(r, side=SIDE, fonts=(FONT,)):
    img, _ = kao(r, side)
    seats = []
    for cx, cy, w, h in ((50, 62, 44, 54), (190, 70, 42, 58), (128, 194, 62, 40)):
        t = np.linspace(0, 2 * np.pi, 80)
        line = np.stack([cx + w * np.cos(t), cy + h * np.sin(t)], 1) * side / 240
        _fill(img, line, (255, 255, 255), (30, 26, 30), 1.5)
        high = r.choice([8, 9, 10, 12])
        rows = int(w * 1.25 / (high * 1.45))
        for i in range(max(rows, 1)):
            text = TALK[r.integers(len(TALK))][:int(h * 1.35 / high / 1.08)]
            font = str(fonts[r.integers(len(fonts))])
            page, boxes = _letters(text, font, int(high * U), (30, 26, 30), None, None, True)
            M = _put(img, page, (cx + (rows / 2 - i - 1) * high * 1.45 - high / 3) * side / 240, (cy - h * .72) * side / 240)
            seats += _seat(boxes, M, side, font)
    return img, seats


def telop(r, side=SIDE, fonts=(FONT,)):
    img = np.ascontiguousarray(ugoki(1, int(r.integers(1, 9)), side)[1])
    seats = []
    for y, high in ((side - 58, 16), (side - 33, 20)):
        text = (TALK[r.integers(len(TALK))] + "　" + TALK[r.integers(len(TALK))])[:int(side / high / 1.08 - 1)]
        font = str(fonts[r.integers(len(fonts))])
        page, boxes = _letters(text, font, int(high * U), (255, 255, 255), None, (24, 22, 34))
        M = _put(img, page, (side - page.shape[1] / U) / 2, y)
        seats += _seat(boxes, M, side, font, True)
    text, font = SHOPS[r.integers(len(SHOPS))], str(fonts[r.integers(len(fonts))])
    page, boxes = _letters(text, font, 11 * U, (255, 240, 120), None, (120, 20, 40))
    seats += _seat(boxes, _put(img, page, 8, 6), side, font, True)
    return img, [s for s in seats if s[0] != "　"]


SCENES = {"kao": kao, "kanban": kanban, "fuki": fuki, "telop": telop}


def paint(name: str, seed: int = 1, side: int = SIDE, fonts=(FONT,)):
    """(side*U, side*U, 3) の元の絵と、字の場所 [(字, 四隅, 大きさ, 書体, 縁取り)]"""
    r = np.random.default_rng([seed, sorted(SCENES).index(name), 5])
    return SCENES[name](r, side) if name == "kao" else SCENES[name](r, side, fonts)


def candidates() -> str:
    """読めるかの検査で、答えと競わせる字：かなと、JIS 第一水準の漢字 2965 字"""
    kana = "".join(chr(c) for a, b in ((0x3041, 0x3094), (0x30A1, 0x30F7)) for c in range(a, b)) + "ー"
    kanji = [bytes((a, b)).decode("euc_jp", "ignore") for a in range(0xB0, 0xD0) for b in range(0xA1, 0xFF)]
    return kana + "".join(kanji)


_seen: dict = {}


def _plates(font: str, edged: bool, n: int):
    """候補の字の、n×n の絵（行ごとに、平均 0・長さ 1）"""
    if (font, edged, n) not in _seen:
        out, size = [], 48
        for c in candidates():
            page, boxes = _letters(c, font, size, (255, 255, 255), None if edged else (0, 0, 0), (0, 0, 0) if edged else None)
            _, x, y, w, h = boxes[0]
            q = np.float32(page[y:y + h, x:x + w])
            q = q[..., 0] * q[..., 3] / 255 + 128 * (1 - q[..., 3] / 255) if edged else q[..., 0]
            out.append(_flat(cv2.resize(q, (n, n), interpolation=cv2.INTER_AREA)))
        _seen[font, edged, n] = np.stack(out)
    return _seen[font, edged, n]


def _flat(a):
    a = cv2.GaussianBlur(np.float32(a), (0, 0), a.shape[0] / 30).ravel()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def legible(pic: np.ndarray, seats: list, k: int, n: int = 24):
    """(正しい字が、候補すべての中でいちばん似ていた割合, 答えの字との似かたの平均)。pic：k 倍の絵"""
    all_, right, like = candidates(), 0, []
    grey = np.float32(pic) @ np.float32((.299, .587, .114))
    for c, q, _, font, edged in seats:
        if c not in all_:
            continue
        o = np.float32([[0, 0], [n * 2, 0], [n * 2, n * 2], [0, n * 2]])
        best, mine = None, 0.
        plates = _plates(font, edged, n)
        for dx, dy in ((0, 0), (.25, 0), (-.25, 0), (0, .25), (0, -.25)):             # 置き場所の、ほんのわずかなずれは許す
            M = cv2.getPerspectiveTransform(np.float32((q + (dx, dy)) * k - .5), o)
            v = _flat(cv2.resize(cv2.warpPerspective(grey, M, (n * 2, n * 2), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), (n, n), interpolation=cv2.INTER_AREA))
            s = plates @ v
            s = s if edged else np.abs(s)
            best = s if best is None else np.maximum(best, s)
        i = all_.index(c)
        mine = float(best[i])
        right += mine >= float(best.max()) - 1e-6
        like.append(mine)
    return (right / len(like), float(np.mean(like))) if like else (float("nan"), float("nan"))


def spoil(big: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    """直す前の絵：b06・b10・b16 ぼけ（σ px）　up2 小さい絵を 2 倍に引き伸ばした物　jpg 少しぼけて JPEG　iro 色のにじみ・まだら・ざらつき"""
    r = np.random.default_rng(seed)
    if kind == "up2":
        a = shrink(big, U * 2)
        return np.uint8(np.clip(np.rint(cv2.resize(np.float32(a), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)), 0, 255))
    a = shrink(lens(big, {"b06": .6, "b10": 1., "b16": 1.6, "jpg": .7, "iro": .6}[kind]), U)
    a = np.float32(a) + r.normal(0, 1., a.shape)
    if kind == "iro":                                                     # 色だけ、広くにじんで、まだら
        y = cv2.cvtColor(np.float32(np.clip(a, 0, 255)) / 255, cv2.COLOR_RGB2YCrCb)
        s = y.shape[:2]
        c = cv2.GaussianBlur(y[..., 1:], (0, 0), 1.7) + cv2.GaussianBlur(np.float32(r.normal(0, 1, (*s, 2))), (0, 0), 1.6) * .11
        y[..., 1:] = c + r.normal(0, .012, c.shape)
        a = cv2.cvtColor(np.float32(y), cv2.COLOR_YCrCb2RGB) * 255
    a = np.uint8(np.clip(np.rint(a), 0, 255))
    if kind in ("jpg", "iro"):
        q = {"jpg": 55, "iro": 80}[kind]
        a = cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(a)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out, seed = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out.mkdir(parents=True, exist_ok=True)
    for name in SCENES:
        cv2.imwrite(str(out / f"{name}{seed}.png"), paint(name, seed, fonts=sys.argv[3:] or (FONT,))[0][..., ::-1])
        print(name, seed, flush=True)
