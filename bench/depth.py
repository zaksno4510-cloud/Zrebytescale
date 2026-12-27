"""奥行きのある、答えのある絵を自分で描く（自作。著作物は使わない）：手前の人物ははっきり、背景（町と木）はぼけている。もう 1 つは、もともと柔らかい雲の空。「くっきり」の検査用。

使い方：python bench/depth.py [種の数]                     背景のぼけの幅ごとと、雲の空で、直した絵が答えにどれだけ近いかを測る
        python bench/depth.py --draw <出力フォルダ>         絵を書き出す（入力・答え）
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

U = 8                                     # 答えの絵を描く細かさ（入力の 1 px の何倍か）
SIDE = 224                                # 入力の絵の大きさ（px）


def town(seed: int = 3, side: int = SIDE) -> np.ndarray:
    """線の無い、塗りだけの背景：建物・窓・葉"""
    r, n = np.random.default_rng(seed), side * U
    a = np.full((n, n, 3), (170, 200, 225), np.uint8)
    for i in range(7):
        x, w, y = int(i * n / 7), int(n / 7 * .92), int(r.uniform(.15, .5) * n)
        cv2.rectangle(a, (x, y), (x + w, n), tuple(int(v) for v in r.integers(90, 190, 3)), -1)
        for q in range(y + n // 24, n, n // 9):
            cv2.rectangle(a, (x + w // 4, q), (x + w * 3 // 4, q + n // 20), (238, 222, 170) if r.random() < .5 else (60, 70, 96), -1)
    for _ in range(26):
        at, turn, green = tuple(int(v) for v in r.uniform(0, 1, 2) * (n, .3 * n)), float(r.uniform(0, 180)), int(r.integers(120, 190))
        cv2.ellipse(a, at, (n // 26, n // 40), turn, 0, 360, (70, green, 80), -1, cv2.LINE_AA)
    return a


def sky(seed: int = 1, side: int = SIDE, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """もともと縁の柔らかい雲の空：(入力, k 倍の答え)。答えの雲も柔らかいので、境を立てると、答えから遠くなる"""
    r, n = np.random.default_rng(seed), side * k * 2
    y, x = np.mgrid[:n, :n].astype(np.float32) / n
    a = np.float32((84, 146, 226)) + np.float32((92, 66, 18)) * y[..., None]
    for _ in range(4):
        cx, cy, w = r.uniform(.1, .9), r.uniform(.2, .9), r.uniform(.14, .26)
        m = np.zeros((n, n), np.float32)
        for t in r.uniform(-1, 1, 26):                                                                # もくもくした、大小の丸。縁の柔らかさは、丸ごとに違う
            q, e = w * (.12 + .3 * r.random()) * (1.2 - abs(t)), r.uniform(3., 9.) / side
            m = np.maximum(m, np.clip((q - np.hypot(x - cx - t * w, (y - cy + r.uniform(0, .55) * w * (1 - t * t)) * 1.1)) / e + .5, 0, 1))
        m = (m * m * (3 - 2 * m))[..., None]
        shade = np.clip((y - cy + .1 * w) / w + .12 * np.sin(38 * x + 6 * r.random()), 0, 1)[..., None]
        a = a * (1 - m) + (np.float32((252, 252, 252)) - np.float32((58, 40, 14)) * shade) * m
    T = cv2.resize(a, (side * k, side * k), interpolation=cv2.INTER_AREA)
    return np.uint8(np.clip(np.rint(cv2.resize(T, (side, side), interpolation=cv2.INTER_AREA)), 0, 255)), T


def figure(side: int = SIDE) -> tuple[np.ndarray, np.ndarray]:
    """手前の人物らしい物：(色, 不透明さ 0〜1)"""
    n, ink = side * U, (64, 40, 48)
    a, m = np.zeros((n, n, 3), np.uint8), np.zeros((n, n), np.uint8)
    p = lambda *q: tuple(int(v * n) for v in q)                                                      # noqa: E731
    body = np.int32(np.float32([[.36, 1.02], [.42, .62], [.62, .62], [.72, 1.02]]) * n)
    for page, cloth, skin, line in ((a, (120, 130, 190), (250, 224, 208), ink), (m, 255, 255, 255)):
        cv2.fillPoly(page, [body], cloth)
        cv2.polylines(page, [body], True, line, int(1.6 * U), cv2.LINE_AA)
        cv2.ellipse(page, p(.52, .45), p(.13, .17), 0, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.ellipse(page, p(.52, .45), p(.13, .17), 0, 0, 360, line, int(1.6 * U), cv2.LINE_AA)
    for x in (.47, .57):
        cv2.ellipse(a, p(x, .46), p(.018, .03), 0, 0, 360, (60, 70, 150), -1, cv2.LINE_AA)
    for t in np.linspace(-.1, .1, 7):                                                                 # 前髪
        cv2.line(a, p(.52 + t, .295 + abs(t) * .35), p(.52 + 1.12 * t, .39), ink, int(.9 * U), cv2.LINE_AA)
    return a, np.float32(m[..., None]) / 255


def shrink(a: np.ndarray, k: int) -> np.ndarray:
    """入力の k 倍の大きさの絵"""
    return cv2.resize(np.float32(a), None, fx=k / U, fy=k / U, interpolation=cv2.INTER_AREA)


def scene(blur: float = 2.6, seed: int = 3, side: int = SIDE, k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(入力, k 倍の答え, k 倍で見た人物 0〜1)。blur：背景だけにかけるぼけ（入力の px）"""
    back, (body, m) = np.float32(town(seed, side)), figure(side)
    seen = shrink(cv2.GaussianBlur(back, (0, 0), blur * U) * (1 - m) + body * m, 1)
    return np.uint8(np.clip(np.rint(seen), 0, 255)), shrink(back * (1 - m) + body * m, k), shrink(m, k)


def behind(m: np.ndarray, off: int = 20, rim: int = 16) -> np.ndarray:
    """測る所：人物から off px、絵の端から rim px 離れた背景"""
    q = cv2.dilate(m, np.ones((2 * off + 1, 2 * off + 1))) < .01
    q[:rim], q[-rim:], q[:, :rim], q[:, -rim:] = False, False, False, False
    return q


def near(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> float:
    """答えへの近さ（PSNR、dB）"""
    return float(10 * np.log10(255 ** 2 / max(float(((np.float32(a[..., :3]) - np.float32(b[..., :3])) ** 2)[where].mean()), 1e-9)))


if __name__ == "__main__":
    if "--draw" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--draw") + 1])
        out.mkdir(parents=True, exist_ok=True)
        for name, a in zip(("入力", "答え", "空_入力", "空_答え"), (*scene()[:2], *sky())):
            cv2.imencode(".png", np.uint8(np.clip(np.rint(a), 0, 255))[..., ::-1])[1].tofile(out / f"{name}.png")
        sys.exit()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from zrebytescale import kirei, kukkiri
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    print("背景のぼけ（入力の px）： 引き伸ばし / きれい / くっきり（dB、大きいほど答えに近い）")
    for blur in (1.5, 2.6, 4.):
        rows = []
        for seed in range(1, seeds + 1):
            f, T, m = scene(blur, seed)
            q, size = behind(m), T.shape[1::-1]
            a = np.dstack([f, np.full(f.shape[:2], 255, np.uint8)])
            way = kirei.decide(a)
            pics = cv2.resize(f, size, interpolation=cv2.INTER_CUBIC), kirei.enlarge(a, size, way=way)[0], kukkiri.enlarge(a, size, way=way)[0]
            rows.append([near(p, T, q) for p in pics])
        print(f"  {blur}： " + " / ".join(f"{v:.1f}" for v in np.mean(rows, 0)), flush=True)
    rows = []
    for seed in range(1, seeds + 1):
        f, T = sky(seed)
        a = np.dstack([f, np.full(f.shape[:2], 255, np.uint8)])
        way, size, q = kirei.decide(a), T.shape[1::-1], np.ones(T.shape[:2], bool)
        rows.append([near(p, T, q) for p in (cv2.resize(f, size, interpolation=cv2.INTER_CUBIC), kirei.enlarge(a, size, way=way)[0], kukkiri.enlarge(a, size, way=way)[0])])
    print("  もともと柔らかい雲： " + " / ".join(f"{v:.1f}" for v in np.mean(rows, 0)))
