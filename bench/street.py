"""監視カメラのような、画素の粗い動画を、答えつきで作る（どれも自作の絵。人や車や番号は、実在の物ではない）。

細かい絵（1 画素を 8×8 に分けた物）の中で車を動かし、レンズのぼけ・動きのぼけ・画素での平均・雑音・動画の圧縮（H.264）を順に掛ける。"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import cv2
import numpy as np

FINE = 8                                       # 1 画素を、縦横いくつに分けて描くか
SIZE = 180, 320                                # コマの大きさ（縦・横）
CAR = 480, 640                                 # 車の絵の大きさ（縦・横）
PLATE = 220, 330, 200, 60                      # 車の絵の中の、番号の板（左・上・幅・高さ）
FONT = cv2.FONT_HERSHEY_DUPLEX


@dataclass
class Street:
    frames: np.ndarray                         # (コマ, 縦, 横, 3) uint8 RGB
    truth: np.ndarray                          # 見本のコマの、ぼけも雑音も無い細かい絵（(縦, 横)×FINE、uint8）
    at: int                                    # 見本のコマ
    place: np.ndarray                          # (コマ, 3, 3)：車の絵 → コマの画素（ゆがみを掛ける前）
    box: tuple                                 # 見本のコマでの、車の枠（左・上・幅・高さ）
    number: str


def digit(c: str) -> np.ndarray:
    """数字 1 つの見本（60×34、黒地に白で 0〜1）"""
    a = np.zeros((60, 34), np.uint8)
    (w, h), _ = cv2.getTextSize(c, FONT, 1.55, 4)
    cv2.putText(a, c, ((34 - w) // 2, 30 + h // 2), FONT, 1.55, 255, 4, cv2.LINE_AA)
    return np.float32(a) / 255


def car(number: str, colour=(150, 60, 50)) -> tuple[np.ndarray, np.ndarray]:
    """後ろから見た車と、その形"""
    h, w = CAR
    a, m = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
    body = np.array([[60, 130], [130, 20], [510, 20], [580, 130], [600, 420], [40, 420]])
    for p in (m, a):
        cv2.fillPoly(p, [body], 255 if p is m else colour, cv2.LINE_AA)
    for x in (70, 480):
        cv2.rectangle(a, (x, 400), (x + 90, 475), (25, 25, 28), -1)
        cv2.rectangle(m, (x, 400), (x + 90, 475), 255, -1)
    cv2.fillPoly(a, [np.array([[95, 125], [150, 40], [490, 40], [545, 125]])], (40, 50, 62), cv2.LINE_AA)
    cv2.line(a, (180, 120), (240, 45), (95, 110, 125), 10, cv2.LINE_AA)
    cv2.line(a, (50, 200), (590, 200), tuple(int(c * .6) for c in colour), 5, cv2.LINE_AA)
    for x in (62, 498):
        cv2.rectangle(a, (x, 220), (x + 80, 280), (190, 30, 25), -1)
        cv2.rectangle(a, (x + 50 if x < 300 else x, 220), (x + 80 if x < 300 else x + 30, 280), (240, 190, 120), -1)
    for i, step in enumerate((5, 8, 12)):                                 # 細かさを見るための縞
        for x in range(170 + i * 105, 260 + i * 105, 2 * step):
            cv2.rectangle(a, (x, 222), (x + step - 1, 282), (235, 235, 230), -1)
    x, y, pw, ph = PLATE
    cv2.rectangle(a, (x, y), (x + pw, y + ph), (238, 238, 230), -1)
    for i, c in enumerate(number):
        d = cv2.resize(digit(c), (pw // len(number), ph))[..., None]
        q = a[y:y + ph, x + i * (pw // len(number)):x + (i + 1) * (pw // len(number))]
        q[:] = np.uint8(q * (1 - d) + np.float32((25, 50, 35)) * d)
    return a, m


def road(rng) -> np.ndarray:
    """道と建物（細かい絵）。まわりに余白を持つ"""
    h, w = (n * FINE + 160 for n in SIZE)
    rough = sum(cv2.resize(np.float32(rng.normal(0, s, (max(h // n, 2), max(w // n, 2)))), (w, h), interpolation=cv2.INTER_CUBIC) for n, s in ((4, 5), (16, 4), (90, 6)))
    a = np.float32(np.repeat((118 + rough)[..., None], 3, 2)) * np.float32((1, .99, .96))
    a[:h // 3] = a[:h // 3] * .3 + np.float32((165, 150, 130)) * .7
    for x in range(60, w, 330):
        cv2.rectangle(a, (x, 60), (x + 190, h // 3 - 130), (70, 85, 100), -1)
        cv2.line(a, (x + 95, 60), (x + 95, h // 3 - 130), (200, 195, 185), 14)
    cv2.rectangle(a, (0, h // 3), (w, h // 3 + 60), (185, 182, 175), -1)
    for x in range(0, w, 420):
        cv2.fillPoly(a, [np.array([[x, h * 3 // 5], [x + 230, h * 3 // 5], [x + 210, h * 3 // 5 + 34], [x - 20, h * 3 // 5 + 34]])], (228, 228, 222))
    return np.clip(a, 0, 255)


def coded(frames: np.ndarray, crf: int, rate: int = 15) -> np.ndarray:
    """H.264 で縮めて、開き直す"""
    h, w = frames.shape[1:3]
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(rate)]
    quiet = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    film = subprocess.run([*quiet, *raw, "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", "30", "-pix_fmt", "yuv420p", "-f", "matroska", "-"], input=frames.tobytes(), capture_output=True, check=True).stdout
    back = subprocess.run([*quiet, "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], input=film, capture_output=True, check=True).stdout
    return np.frombuffer(back, np.uint8).reshape(frames.shape).copy()


def film(many: int = 40, tall: float = 7., speed=(1.37, .43), grow: float = .006, turn: float = .0, blur: float = .6, light: float = 1., crf: int | None = 26,
         wide: float = 0., open_: float = .25, start=(120., 105.), seed: int = 1, number: str | None = None) -> Street:
    """tall：見本のコマで、番号の数字の高さが何画素か。speed：1 コマの動き（px）。grow・turn：1 コマの大きさ・傾き（度）の変わり方。blur：レンズのぼけ（px）。
    light：明るさ（小さいほど暗くて雑音が多い）。crf：圧縮の強さ（None で圧縮なし）。wide：広角のゆがみ。open_：1 コマの間の、どれだけ光を受けるか"""
    rng = np.random.default_rng(seed)
    number = number or "".join(str(c) for c in rng.permutation(10)[:6])
    (h, w), at = SIZE, many // 2
    back, (body, form) = road(rng), car(number)
    glyph = np.ptp(np.flatnonzero(digit("8").max(1) > .5)) + 1            # 車の絵の中での、数字の高さ
    base = tall / glyph
    shake = np.cumsum(rng.normal(0, .12, (many, 2)), 0) * .5
    yy, xx = np.mgrid[:h * FINE, :w * FINE].astype(np.float32)
    ux, uy = ((xx + .5) / FINE - w / 2) / (w / 2), ((yy + .5) / FINE - h / 2) / (w / 2)
    far = 1 + wide * (ux ** 2 + uy ** 2)                                  # ゆがんだ画面の場所 → ゆがみの無い場所
    px, py = ux * far * w / 2 + w / 2, uy * far * w / 2 + h / 2

    def pose(t):
        s, r = base * (1 + grow) ** (t - at), np.deg2rad(turn * (t - at))
        x, y = start[0] + speed[0] * (t - at), start[1] + speed[1] * (t - at)
        c = np.float64([[1, 0, -CAR[1] / 2], [0, 1, -CAR[0] / 2], [0, 0, 1]])
        return np.float64([[s * np.cos(r), -s * np.sin(r), x], [s * np.sin(r), s * np.cos(r), y], [0, 0, 1]]) @ c

    def draw(t):
        i = min(max(int(t), 0), many - 1)
        jx, jy = shake[i]
        a = cv2.remap(back, (px + np.float32(jx)) * FINE + 80, (py + np.float32(jy)) * FINE + 80, cv2.INTER_LINEAR)
        v = np.linalg.inv(pose(t) @ np.eye(3))
        qx, qy = px + np.float32(jx), py + np.float32(jy)
        mx, my = (np.float32(v[k, 0] * qx + v[k, 1] * qy + v[k, 2]) for k in (0, 1))
        s = np.hypot(v[0, 0], v[1, 0]) / FINE                             # 車の絵の細かさを、描く細かさに合わせてならす
        soft = (lambda q: cv2.GaussianBlur(q, (0, 0), .4 * s)) if s > 1.2 else (lambda q: q)
        o = cv2.remap(soft(np.float32(body)), mx, my, cv2.INTER_LINEAR)
        k = cv2.remap(soft(np.float32(form) / 255), mx, my, cv2.INTER_LINEAR)[..., None]
        return a * (1 - k) + o * k
    out = []
    for t in range(many):
        lin = np.mean([(draw(t + d) / 255) ** 2.2 for d in ((0,) if not open_ else np.linspace(-open_ / 2, open_ / 2, 3))], 0)
        lin = cv2.GaussianBlur(np.float32(lin), (0, 0), blur * FINE) if blur else np.float32(lin)
        lin = cv2.resize(lin, (w, h), interpolation=cv2.INTER_AREA)
        full = 4000 * light                                               # 真っ白の画素が受け取る光の粒
        lin = rng.poisson(lin * full) / full + rng.normal(0, 6 / full, lin.shape)
        out.append(np.uint8(np.rint(np.clip(lin, 0, 1) ** (1 / 2.2) * 255)))
    frames = np.stack(out)
    if crf is not None:
        frames = coded(frames, crf)
    ends = np.float64([[40, 20, 1], [600, 20, 1], [40, 475, 1], [600, 475, 1]]) @ pose(at).T[:, :2] - shake[at]
    q = (ends - (w / 2, h / 2)) / (w / 2)
    r = q.copy()
    for _ in range(20):
        r = q / (1 + wide * (r ** 2).sum(1, keepdims=True))
    ends = r * w / 2 + (w / 2, h / 2)
    x0, y0 = np.maximum(np.floor(ends.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(ends.max(0)).astype(int) + 1, (w, h))
    place = np.stack([np.float64([[1, 0, -shake[t][0]], [0, 1, -shake[t][1]], [0, 0, 1]]) @ pose(t) for t in range(many)])
    return Street(frames, np.uint8(np.rint(np.clip(draw(at), 0, 255))), at, place, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), number)


def read(picture: np.ndarray, corner, k: float, s: Street, wide: float = 0.) -> tuple[str, float]:
    """番号の板を、数字の見本とくらべて読む（測るためだけの物）。picture：見本のコマの corner（左・上）から始まる、k 倍の絵。当たった割合も返す"""
    x, y, pw, ph = PLATE
    n = len(s.number)
    (h, w), (gy, gx) = SIZE, np.mgrid[:ph, :pw].astype(np.float64)
    p = s.place[s.at] @ np.stack([gx.ravel() + x, gy.ravel() + y, np.ones(gx.size)])
    q = (p[:2] - np.float64([[w / 2], [h / 2]])) / (w / 2)
    r = q.copy()
    for _ in range(20):
        r = q / (1 + wide * (r ** 2).sum(0))
    q = r * w / 2 + np.float64([[w / 2], [h / 2]])
    got = np.float32(picture if picture.ndim == 2 else picture[..., :3].mean(2))
    mx, my = (np.float32((q[i] - corner[i]) * k - .5).reshape(ph, pw) for i in (0, 1))
    flat = cv2.remap(got, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    out, wide_ = "", pw // n
    for i in range(n):
        cell = flat[:, i * wide_:(i + 1) * wide_]
        best = (-2, "?")
        for c in "0123456789":
            d = cv2.resize(digit(c), (wide_, ph))
            for b in (2., 4., 7., 11.):
                for dx in (-3, 0, 3):
                    t = np.roll(cv2.GaussianBlur(d, (0, 0), b), dx, 1)
                    v = -np.corrcoef(t.ravel(), cell.ravel())[0, 1]
                    best = max(best, (v, c))
        out += best[1]
    return out, sum(a == b for a, b in zip(out, s.number)) / n


CASES = {
    "昼": dict(tall=5.),
    "遠い": dict(tall=3.5),
    "とても遠い": dict(tall=2.5),
    "強い圧縮": dict(tall=4.5, crf=33),
    "暗い": dict(tall=5., light=.01, crf=26),
    "広角の端": dict(tall=4.5, wide=.25, start=(255., 120.), speed=(.9, .35)),
    "近づく": dict(tall=3.5, speed=(.21, .55), grow=.018, turn=.12),
    "止まった車": dict(tall=3.5, speed=(0., 0.), grow=0.),
}
