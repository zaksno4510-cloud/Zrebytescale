"""月と惑星の、答えつきの動画を描く。空気のゆらぎは、ただのぼけではなく、光の波面の乱れ（Kolmogorov の統計）から計算する。

望遠鏡の口径をまたいで、乱れた空気の膜が 2 枚（地面の近くと、高い空）風で流れる。高い空の膜は、見る向きで通る場所が違うので、
画面の場所ごとに、ゆがみ方とぼけ方が違う。コマごとに良い瞬間と悪い瞬間があるのも、膜から自然に出る。"""
from __future__ import annotations

import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import fft as FT

PUPIL = 32               # px：口径の直径を、いくつに分けて計算するか


def screen(n: int, strength: float, r) -> np.ndarray:
    """空気の膜 1 枚の、波面の遅れ（ラジアン）。strength：口径 / r0（空気の粗さ）。px は口径の 1/PUPIL"""
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * PUPIL + 1e-12        # 口径 1 つあたりの波の数
    psd = .023 * strength ** (5 / 3) * f ** (-11 / 3)
    psd[0, 0] = 0
    c = (r.normal(size=(n, n)) + 1j * r.normal(size=(n, n))) * np.sqrt(psd) * PUPIL / n
    return np.float32(np.fft.fft2(c).real)


@dataclass
class Video:
    frames: np.ndarray       # (枚数, h, w[, 色])
    truth: np.ndarray        # 望遠鏡の口径だけで決まる、いちばん良い見え方（ゆらぎなし・雑音なし）。1 px は frames と同じ
    sharp: np.ndarray        # 元の絵（口径のぼけも無し）。同じ大きさ


def video(scene: np.ndarray, many: int, seeing: float = 3., high: float = .4, wide: float = 6., q: float = 2., light: float = 3000., read: float = 8., drift: float = 2., seed: int = 0, nodes: int = 9, hidden: float = .25, threads: int = 4) -> Video:
    """scene：元の絵（0〜1、1 px は frames の半分の大きさ）。seeing：口径 / r0。high：高い空の膜の割合。wide：画面の端から端までで、高い空の膜の上を口径いくつ分動くか。
    q：回折のぼけ（λ/D）が、カメラの何 px か（2 でちょうど写しきる）。light：明るさ 1 の画素の、光の粒の数"""
    r = np.random.default_rng(seed)
    H, W = scene.shape[:2]
    big = 1024
    low_, high_ = screen(big, seeing * (1 - high) ** .6, r), screen(big, seeing * high ** .6, r)
    N = int(round(PUPIL * 2 * q))                                        # ぼけを、scene の px で並べた時の大きさ
    y, x = np.mgrid[:PUPIL, :PUPIL] - (PUPIL - 1) / 2
    d = np.hypot(y, x) / (PUPIL / 2)
    pupil = np.float32((d <= 1) & (d >= hidden))
    fh, fw = FT.next_fast_len(H + N), FT.next_fast_len(W + N)
    top, left = (fh - H) // 2, (fw - W) // 2                              # まわりに余白を付けて、周期の計算の回り込みを捨てる
    spec = FT.rfft2(np.float32(cv2.copyMakeBorder(scene, top, fh - H - top, left, fw - W - left, cv2.BORDER_REFLECT_101)))
    gy, gx = np.linspace(0, H - 1, nodes), np.linspace(0, W - 1, nodes)

    def hat(n, g):                                                       # 節ごとの重み（となりの節まで、なめらかに 0 へ）
        t = np.clip(1 - np.abs(np.arange(n)[:, None] - g[None]) / (g[1] - g[0]), 0, 1)
        t = t * t * (3 - 2 * t)
        return np.float32(t / t.sum(1, keepdims=True))
    wy, wx = hat(H, gy), hat(W, gx)

    def seen(phase):
        P = np.fft.fft2(pupil * np.exp(1j * phase), (N, N))
        p = np.abs(P) ** 2
        p = np.fft.fftshift(p / p.sum())
        full = np.zeros((fh, fw), np.float32)
        full[:N, :N] = p
        full = np.roll(full, (-(N // 2), -(N // 2)), (0, 1))
        return FT.irfft2(spec * FT.rfft2(full), (fh, fw))[top:top + H, left:left + W]

    def cut(s, a, b):
        i, j = np.arange(int(a), int(a) + PUPIL) % big, np.arange(int(b), int(b) + PUPIL) % big
        return s[np.ix_(i, j)]
    wander = np.cumsum(r.normal(0, drift, (many, 2)), 0) * .3
    speed = r.uniform(5, 9, 2) * PUPIL / 8, r.uniform(-9, 9, 2) * PUPIL / 8
    where = r.uniform(0, big, (2, 2))
    # カメラの画素は、scene の 2×2 px の平均
    even = lambda a: a.reshape(H // 2, 2, W // 2, 2).mean((1, 3))        # noqa: E731

    def one(i):
        z = np.random.default_rng((seed, i))
        base = cut(low_, *(where[0] + speed[0] * i))
        out = np.zeros((H, W), np.float32)
        for a in range(nodes):
            for b in range(nodes):
                p = where[1] + speed[1] * i + np.float64([a, b]) / (nodes - 1) * wide * PUPIL
                m = wy[:, a, None] * wx[None, :, b]
                out += m * seen(base + cut(high_, *p))
        M = np.float32([[1, 0, wander[i, 0] * 2], [0, 1, wander[i, 1] * 2]])
        out = even(cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
        return np.float32((z.poisson(np.maximum(out, 0) * light) + z.normal(0, read, out.shape)) / light)
    with ThreadPoolExecutor(threads) as pool:
        frames = np.stack(list(pool.map(one, range(many))))
    return Video(frames, np.float32(even(seen(np.zeros_like(pupil)))), np.float32(even(scene)))


def jupiter(n: int = 512, seed: int = 0, size: float = .36) -> np.ndarray:
    """自作の縞のある惑星（n px 角、0〜1）。縞・渦・小さな白い点・衛星の影・まわりの暗い空"""
    r = np.random.default_rng(seed)
    y, x = (np.mgrid[:n, :n] - (n - 1) / 2) / (n * size)
    y = y * 1.07
    rad = np.hypot(x, y)
    z = np.sqrt(np.clip(1 - rad ** 2, 0, 1))
    lon, lat = np.arctan2(x, z + 1e-9), np.arcsin(np.clip(y, -1, 1))

    def cloud(a, b, seed_, octaves=5):
        q, out = np.random.default_rng(seed_), 0
        for o in range(octaves):
            k = 2 ** o
            g = q.normal(size=(8 * k + 4, 6 * k + 4)).astype(np.float32)
            out = out + cv2.remap(g, np.float32((a + 2) / 4 * 6 * k), np.float32((b + 2) / 4 * 8 * k), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) / k ** .8
        return out
    curl = cloud(lon * 1.2, lat * 2.5, seed + 1)
    v = lat + .025 * curl
    bands = sum(a * np.exp(-((v - c) / w) ** 2) for c, w, a in ((-.62, .07, -.16), (-.35, .05, -.10), (-.16, .085, -.34), (.17, .07, -.38), (.38, .04, -.14), (.56, .05, -.12), (.02, .02, -.08)))
    a = .82 + bands + .05 * cloud(lon * 2.2, lat * 5 + .1 * curl, seed + 2)
    spot = ((lon + .35) / .17) ** 2 + ((lat - .37) / .09) ** 2
    a = a - .22 * np.exp(-spot ** 2) + .10 * np.exp(-(spot - 1.5) ** 2 * 4)
    for _ in range(9):
        u, w = r.uniform(-1, 1), r.choice([-.5, .5, .05, .27]) + r.normal(0, .02)
        a = a + r.choice([.18, -.16]) * np.exp(-(((lon - u) ** 2 + (lat - w) ** 2) / r.uniform(.012, .028) ** 2))
    shadow = np.hypot(x - .3, y + .12)
    a = np.where(shadow < .05, .03, a)
    a = np.clip(a, 0, 1) * z ** .55
    soft = np.clip((1 - rad) * n * size + .5, 0, 1)
    return np.float32(np.clip(a * soft, 0, 1))


def saturn(h: int = 400, w: int = 640, seed: int = 0, globe: float = 98., tilt: float = 12., turn: float = 7.) -> np.ndarray:
    """自作の輪のある惑星（0〜1）。輪の細いすき間・濃さの違う輪・玉と輪の影・縞。globe：玉の半径（px）"""
    r = np.random.default_rng(seed)
    k = 3                                                                # 細かく描いて、縮める
    y, x = np.mgrid[:h * k, :w * k].astype(np.float32)
    y, x = (y - (h * k - 1) / 2) / (globe * k), (x - (w * k - 1) / 2) / (globe * k)
    c, s = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
    x, y = c * x + s * y, -s * x + c * y
    b = np.sin(np.deg2rad(tilt))
    flat = .92
    rad = np.hypot(x, y / flat)
    z = np.sqrt(np.clip(1 - rad ** 2, 0, 1))
    lat = y / flat * np.cos(np.deg2rad(tilt)) + z * b
    ball = .62 + .16 * np.exp(-((lat - .12) / .13) ** 2)
    for at, wide, much in zip(np.linspace(-.85, .9, 11), r.uniform(.02, .06, 11), r.uniform(-.09, .05, 11)):
        ball = ball + much * np.exp(-((lat - at) / wide) ** 2)
    ball = ball * z ** .5
    far = np.hypot(x, y / b)                                             # 輪の上の、中心からの遠さ
    ring = np.zeros_like(far)
    for a, e, much in ((1.24, 1.53, .13), (1.53, 1.70, .52), (1.70, 1.95, .74), (2.03, 2.21, .50), (2.225, 2.27, .44)):      # 暗い内輪・B 輪・すき間・A 輪・細いすき間
        ring = np.where((far >= a) & (far < e), much, ring)
    ring = ring * (1 + .05 * np.sin(far * 70) + .04 * np.sin(far * 31 + 1))
    front = y > 0
    shade = (rad < 1) & ~front
    out = np.where(rad < 1, ball, 0)
    cast = (rad < 1) & (np.abs(np.hypot(x, (y + .10) / b) - 1.75) < .2) & (y + .10 > 0)
    out = np.where(cast, out * .45, out)                                 # 玉に落ちた、輪の影
    dark = (np.hypot(x - .12, y / flat) < 1) & ~front                    # 輪に落ちた、玉の影
    out = np.where((ring > 0) & ~shade & ~(dark & (rad >= 1)), np.where((far < 1.53) & (rad < 1), out * .75 + ring * .3, ring), out)
    return np.float32(np.clip(cv2.resize(np.float32(out), (w, h), interpolation=cv2.INTER_AREA), 0, 1))


def write(folder) -> None:
    """ほかのソフトと比べるための、答えつきの惑星の動画 3 本（SER・16 ビット白黒）。答えは、同じ名前の 16 ビットの PNG（_望遠鏡の限界・_元の姿）"""
    folder.mkdir(parents=True, exist_ok=True)
    for name, scene, seeing, seed in (("jupiter_3", jupiter(512, 41), 3., 51), ("jupiter_5", jupiter(512, 42), 5., 52), ("saturn_4", saturn(400, 640, 43), 4., 53)):
        v = video(scene, 200, seeing, light=1500, wide=2., nodes=5, seed=seed)
        f = np.uint16(np.clip(np.rint(v.frames * 55000 + 2000), 0, 65535))
        with open(folder / f"{name}.ser", "wb") as out:
            out.write(b"LUCAM-RECORDER" + struct.pack("<7i", 0, 0, 0, f.shape[2], f.shape[1], 16, len(f)) + b" " * 120 + struct.pack("<2q", 0, 0))
            f.tofile(out)
        for kind, a in (("望遠鏡の限界", v.truth), ("元の姿", v.sharp)):
            (folder / f"{name}_{kind}.png").write_bytes(cv2.imencode(".png", np.uint16(np.clip(np.rint(a * 55000 + 2000), 0, 65535)))[1].tobytes())
        print(f"{name}：200 コマ、空気の粗さ {seeing:g}")


def main() -> None:
    import argparse
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from zrebytescale.moon import together
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, default=200, help="コマの数")
    p.add_argument("--seeing", type=float, nargs="+", default=[3., 4., 5.], help="空気の粗さ（口径 / r0）")
    p.add_argument("--write", type=Path, help="測らずに、答えつきの惑星の動画 3 本を、このフォルダに書く")
    a = p.parse_args()
    if a.write:
        return write(a.write)

    def near(x, t, e=34):
        """位置だけを合わせた時の、答えとの近さ（dB）"""
        box = np.float32(t[e:-e, e:-e])
        c = cv2.matchTemplate(np.float32(x), box, cv2.TM_CCOEFF_NORMED)
        y, q = np.unravel_index(np.argmax(c), c.shape)
        best = 1e9
        for d in np.mgrid[-.6:.61:.1, -.6:.61:.1].reshape(2, -1).T:
            b = cv2.warpAffine(np.float32(x), np.float32([[1, 0, -q - d[0]], [0, 1, -y - d[1]]]), box.shape[::-1], flags=cv2.INTER_CUBIC)
            best = min(best, float(np.mean((b - b.mean() - box + box.mean()) ** 2)))
        return -10 * np.log10(best / np.ptp(t) ** 2)
    print("答え 1：望遠鏡の限界の姿（moon は --lens 0）　答え 2：元の絵そのもの（moon は初期設定）。どれも dB\n粗さ　読んだ粗さ　｜答え 1：1 コマ　重ねただけ　moon　｜答え 2：1 コマ　重ねただけ　moon")
    for s in a.seeing:
        v = video(jupiter(512, 3), a.measure, s, light=1500, seed=7, wide=2., nodes=5)
        line = []
        for lens, answer in ((0., v.truth), (1., v.sharp)):
            m, _ = together(lambda i: v.frames[i][..., None], a.measure, lens=lens)
            line.append("　".join(f"{near(x[..., 0], answer):.1f}" for x in (m.one, m.plain, m.picture)))
        print(f"{s:g}　{m.rough:.1f}　｜" + "　｜".join(line), flush=True)


if __name__ == "__main__":
    main()
