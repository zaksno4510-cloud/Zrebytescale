"""夜空の連続写真（答えつき）：sky の試験と測り用。星・二重星・銀河・星雲を、ここで式から描く。実在の天体の写真は使わない。

    python bench/nightsky.py 出力フォルダ --frames 32          FITS の連番と、星の答えの表（答え.csv）を書き出す
    python bench/nightsky.py --measure 16                      1 枚・ふつうの平均・sky を比べる（空を変えて 3 回の平均。数は枚数）

1 枚ごとに変える物：望遠鏡の向き（1 画素より細かいずれと、わずかな回り）、大気のぼけ（太さ・ゆがみ）、うす雲（明るさ）、空の明るさの傾き、
光の粒の雑音と読み出しの雑音、宇宙線、熱い画素（いつも同じ場所）、人工衛星の筋。
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import gamma, kv

sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
GAIN = 1.5                # 電子 ÷ 数値


def moffat(fy, fx, fwhm, beta=3., ratio=1., turn=0.):
    """大気のぼけ（Moffat）が、細かさ (fy, fx)（1 px あたりの波の数）をどれだけ通すか。式のまま（Bessel 関数）"""
    a = fwhm / 2 / np.sqrt(2 ** (1 / beta) - 1)
    c, s = np.cos(turn), np.sin(turn)
    u, v = (fx * c + fy * s) * np.sqrt(ratio), (fy * c - fx * s) / np.sqrt(ratio)
    z = 2 * np.pi * a * np.sqrt(u * u + v * v)
    with np.errstate(invalid="ignore", over="ignore"):
        out = 2 * (z / 2) ** (beta - 1) * kv(beta - 1, z) / gamma(beta - 1)
    return np.where(z < 1e-6, 1., np.nan_to_num(out))


@dataclass
class Sky:
    """答え：stars は (x, y, 明るさ) の並び（基準の画素の座標）。wide は、星のほかの物（銀河・星雲）を、1/FINE px の細かさで描いた面"""
    stars: np.ndarray
    wide: np.ndarray
    size: int


FINE = 4


def sky(size=192, stars=120, pairs=6, wide=True, seed=0, faint=60., bright=60000.) -> Sky:
    r = np.random.default_rng(seed)
    f = faint * (bright / faint) ** (r.random(stars) ** 1.8)
    at = r.uniform(6, size - 7, (stars, 2))
    s = np.column_stack([at, f])
    for i in range(pairs):                                               # 二重星：1〜3 px 離れた、明るさの近い 2 つ
        d, t = r.uniform(1., 3.), r.uniform(0, 2 * np.pi)
        x, y = r.uniform(14, size - 15, 2)
        s = np.vstack([s, [x, y, 6000.], [x + d * np.cos(t), y + d * np.sin(t), 6000 * r.uniform(.4, 1.)]])
    n = size * FINE
    big = np.zeros((n, n), np.float32)
    if wide:
        y, x = (np.mgrid[:n, :n].astype(np.float32) + .5) / FINE - .5
        for _ in range(3):                                               # 楕円の銀河（まん中ほど急に明るい）
            cx, cy, t, q, h = *r.uniform(.15 * size, .85 * size, 2), r.uniform(0, np.pi), r.uniform(.35, .9), r.uniform(1.5, 4.)
            u, v = (x - cx) * np.cos(t) + (y - cy) * np.sin(t), ((y - cy) * np.cos(t) - (x - cx) * np.sin(t)) / q
            big += r.uniform(60, 220) * np.exp(-1.7 * (np.sqrt(u * u + v * v) / h) ** .7)
        cx, cy, h = *r.uniform(.3 * size, .7 * size, 2), .07 * size       # 渦巻き
        d, a = np.hypot(x - cx, (y - cy) / .7), np.arctan2((y - cy) / .7, x - cx)
        big += 90 * np.exp(-d / h) * (1 + .8 * np.cos(2 * a - 2.2 * np.log(d / h + .25) * 2)) + 200 * np.exp(-(d / (.18 * h)) ** 2)
        z = np.zeros((n, n), np.float32)                                 # 星雲：細い筋の重なり
        for w, m in ((40, 1.), (16, .6), (7, .35)):
            g = np.fft.rfft2(r.normal(size=(n, n)))
            k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]) * n / size * w
            z += m * np.float32((lambda q: 1 - np.abs(q / q.std()))(np.fft.irfft2(g * np.exp(-(k * 1.2) ** 2), (n, n))))
        big += 14 * np.clip(z, 0, None) * np.exp(-((x - .3 * size) ** 2 + (y - .75 * size) ** 2) / (.28 * size) ** 2)
    return Sky(s, big, size)


@dataclass
class Shot:
    photo: np.ndarray        # (h, w) float32：望遠鏡の出した数値
    move: np.ndarray         # (2, 3)：基準の座標 → この写真の座標
    fwhm: float
    clear: float             # うす雲を通った割合
    spoiled: np.ndarray      # 宇宙線・筋の乗った画素


def look(s: Sky, i: int, seed=0, fwhm=3., vary=.18, sky_level=300., read=6., turn=.0, drift=3., rays=6, trail=False, cloud=.25, hot=30, blur=None) -> Shot:
    """i 枚目の写真。blur：(fy, fx) → 通す割合 の関数を渡すと、大気のぼけの代わりに使う（本物の大気のぼけなど）"""
    r, n, m = np.random.default_rng((seed, i)), s.size, 16
    first = i == 0
    d = np.zeros(2) if first else r.uniform(-drift, drift, 2)
    t = 0. if first else np.deg2rad(r.normal(0, turn)) if turn else 0.
    c, q = (n - 1) / 2, np.float64([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    M = np.column_stack([q, np.float64([c, c]) - q @ [c, c] + d])
    w = fwhm * np.exp(r.normal(0, vary))
    ratio, way = 1 + abs(r.normal(0, .06)), r.uniform(0, np.pi)
    clear = 1. if first else 1 - cloud * r.random() ** 2
    N = n + 2 * m                                                        # まわりに余白を付けて、周期の計算の回り込みを捨てる
    fy, fx = np.fft.fftfreq(N * 2)[:, None] * 2, np.fft.rfftfreq(N * 2)[None] * 2            # 1/2 px の細かさで作ってから、画素の四角でならす
    pass_ = (blur(fy, fx) if blur else moffat(fy, fx, w, 3., ratio, way)) * np.sinc(fy) * np.sinc(fx)
    at = s.stars[:, :2] @ M[:, :2].T + M[:, 2] + m
    amount = s.stars[:, 2] * clear
    ey, ex = np.exp(-2j * np.pi * fy[:, 0][None] * at[:, 1:2]), np.exp(-2j * np.pi * fx[0][None] * at[:, :1])
    F = (ey * amount[:, None]).T @ ex                                    # 星は点なので、波の足し合わせで正確に置く
    if s.wide.any():
        import cv2
        big = cv2.warpAffine(s.wide, _fine(M, m), (N * FINE, N * FINE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) * clear
        W = np.fft.rfft2(big, norm="forward")                            # 1/FINE px の面の波 → 1/2 px の升の波
        gy, gx = np.fft.fftfreq(N * FINE) * FINE, np.fft.rfftfreq(N * FINE) * FINE
        iy, ix = np.flatnonzero(np.abs(gy) < 1 - 1e-9), np.flatnonzero(gx < 1 + 1e-9)
        P = np.zeros((2 * N, N + 1), complex)
        P[np.rint(gy[iy] * N).astype(int)[:, None], ix[None]] = (W * np.exp(2j * np.pi * (gy[:, None] + gx[None]) * -(.5 / FINE - .5)))[np.ix_(iy, ix)] * N * N
        F = F + P
    clean = np.fft.irfft2(F * pass_, (2 * N, 2 * N))[::2, ::2] * 4       # 画素のまん中の値（四角でならした後）
    clean = clean[m:m + n, m:m + n]
    y, x = np.mgrid[:n, :n] / n - .5
    level = sky_level * (1 + .15 * r.normal()) * (1 + r.uniform(-.12, .12) * x + r.uniform(-.12, .12) * y)
    e = np.maximum(clean + level, 0) * GAIN
    a = (r.poisson(e) + r.normal(0, read, e.shape)) / GAIN
    bad = np.zeros((n, n), bool)
    for _ in range(r.poisson(rays)):                                     # 宇宙線：短い線
        px, py, t, k = r.integers(0, n), r.integers(0, n), r.uniform(0, 2 * np.pi), r.integers(1, 9)
        for j in range(k):
            u, v = int(px + j * np.cos(t)), int(py + j * np.sin(t))
            if 0 <= u < n and 0 <= v < n:
                a[v, u] += r.uniform(300, 4000)
                bad[v, u] = True
    if trail:                                                            # 人工衛星の筋
        t, o = r.uniform(0, np.pi), r.uniform(-.3, .3) * n
        off = np.abs((x * np.cos(t) + y * np.sin(t)) * n - o)
        a += 350 * np.exp(-(off / 1.3) ** 2)
        bad |= off < 3
    h = np.random.default_rng((seed, 999)).integers(0, n, (hot, 2))      # 熱い画素：どの写真でも、同じ画素
    a[h[:, 0], h[:, 1]] += np.random.default_rng((seed, 998)).uniform(100, 3000, hot)
    bad[h[:, 0], h[:, 1]] = True
    return Shot(np.float32(np.round(a)), M, w, clear, bad)


def part(s: Sky, middle, side: int, seed=0, fwhm=3., uneven=0., turn=.3, sky_level=300., read=6., rays=3) -> Shot:
    """広い空のうち、middle (x, y) をまん中にした side px 角だけの写真（向きを変えて撮った写真）。uneven：すみほど暗くなる量。move は、空の座標 → 写真"""
    r, m = np.random.default_rng((seed, 77)), 16
    N, t = side + 2 * m, np.deg2rad(r.normal(0, turn))
    q = np.float64([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    M = np.column_stack([q, (side - 1) / 2 - q @ np.float64(middle)])
    w, clear = fwhm * np.exp(r.normal(0, .08)), 1 - .2 * r.random() ** 2
    fy, fx = np.fft.fftfreq(N * 2)[:, None] * 2, np.fft.rfftfreq(N * 2)[None] * 2
    at = s.stars[:, :2] @ M[:, :2].T + M[:, 2] + m
    on = ((at > -8) & (at < N + 8)).all(1)
    at, amount = at[on], s.stars[on, 2] * clear
    F = (np.exp(-2j * np.pi * fy[:, 0][None] * at[:, 1:2]) * amount[:, None]).T @ np.exp(-2j * np.pi * fx[0][None] * at[:, :1])
    a = np.fft.irfft2(F * moffat(fy, fx, w, 3., 1.04, r.uniform(0, 3)) * np.sinc(fy) * np.sinc(fx), (2 * N, 2 * N))[::2, ::2][m:m + side, m:m + side] * 4
    if s.wide.any():                                                     # 広がった光は、星の太さよりずっとなめらかな物だけ
        import cv2
        soft = cv2.resize(s.wide, None, fx=1 / FINE, fy=1 / FINE, interpolation=cv2.INTER_AREA)
        a = a + cv2.warpAffine(soft, M, (side, side), flags=cv2.INTER_LINEAR) * clear
    y, x = np.mgrid[:side, :side] / side - .5
    a = a + sky_level * (1 + .02 * r.normal()) * (1 + .01 * r.normal() * x + .01 * r.normal() * y) - 4 * uneven * ((x - .05) ** 2 + (y + .08) ** 2)
    a = (r.poisson(np.maximum(a, 0) * GAIN) + r.normal(0, read, a.shape)) / GAIN
    bad = np.zeros((side, side), bool)
    for y, x in r.integers(0, side, (rays, 2)):
        a[y, x] += r.uniform(300, 4000)
        bad[y, x] = True
    return Shot(np.float32(np.round(a)), M, w, clear, bad)


def _fine(M, m):
    """基準の座標 → 写真の座標 の動きを、1/FINE px の面どうしの動きに直す（余白 m px）"""
    up = np.float64([[1 / FINE, 0, .5 / FINE - .5], [0, 1 / FINE, .5 / FINE - .5], [0, 0, 1]])
    shift = np.float64([[1, 0, m], [0, 1, m], [0, 0, 1]])
    return (np.linalg.inv(up) @ shift @ np.vstack([M, [0, 0, 1]]) @ up)[:2]


def average(shots, k=2) -> np.ndarray:
    """ふつうの重ね方：答えのずれで合わせて、補間で k 倍にし、外れた値を除いて平均する"""
    import cv2
    n = len(shots[0].photo) * k
    up = np.float64([[1 / k, 0, .5 / k - .5], [0, 1 / k, .5 / k - .5], [0, 0, 1]])
    a = np.stack([cv2.warpAffine((h.photo - np.median(h.photo)) / h.clear, h.move @ up, (n, n), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for h in shots])
    m = np.median(a, 0)
    s = 1.4826 * np.median(np.abs(a - m), 0) + 1e-6
    ok = np.abs(a - m) < 3 * s
    return np.float32((a * ok).sum(0) / np.maximum(ok.sum(0), 1))


def judge(got, s: Sky) -> dict:
    """got：(x, y, 明るさ) の表を、答えと比べる"""
    from scipy.spatial import cKDTree
    x = s.stars
    d, j = cKDTree(got[:, :2]).query(x[:, :2])
    alone = (d < 1) & (cKDTree(x[:, :2]).query(x[:, :2], 2)[0][:, 1] > 6) & (x[:, 2] > 3000)
    pairs, apart = x[-12:], 0
    for i in range(0, 12, 2):
        e, k = cKDTree(got[:, :2]).query(pairs[i:i + 2, :2])
        apart += bool(k[0] != k[1] and e.max() < .5)
    return {"見つけた星": int((d < 1).sum()), "無い星": int((cKDTree(x[:, :2]).query(got[:, :2])[0] > 1.5).sum()), "場所の誤差": float(np.median(d[alone])), "分かれた二重星": apart}


def measure(many: int) -> None:
    from zrebytescale.sky import stack
    from zrebytescale.skyread import read
    rows = {}
    for seed in range(3):
        s = sky(192, seed=seed + 40, wide=False)
        shots = [look(s, i, seed, trail=i % 11 == 5) for i in range(many)]
        d = stack(lambda i: shots[i].photo[..., None], many, 2, 0)       # noqa: B023
        a = read(average(shots)).stars
        a = np.column_stack([(a[:, :2] + .5) / 2 - .5, a[:, 2]])
        for name, got in (("1 枚", read(shots[0].photo).stars), ("ふつうの平均", a), ("sky", d.stars)):
            rows.setdefault(name, []).append(judge(got, s))
    for name, r in rows.items():
        print(f"{name}　" + "　".join(f"{q} {np.mean([v[q] for v in r]):.3g}" for q in r[0]))
    print(f"答え：星 {len(s.stars)} 個・二重星 6 組")


def main() -> None:
    if sys.argv[1:2] == ["--measure"]:
        return measure(int((sys.argv + ["16"])[2]))
    from zrebytescale.skyfile import write_fits
    p = argparse.ArgumentParser(description="夜空の連続写真（答えつき）を作る")
    p.add_argument("out", type=Path)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s = sky(a.size, seed=a.seed)
    for i in range(a.frames):
        write_fits(a.out / f"{i:04d}.fits", look(s, i, a.seed, trail=i % 11 == 5, turn=.03).photo)
    np.savetxt(a.out / "答え.csv", s.stars, "%.4f", ",", header="x,y,明るさ", comments="", encoding="utf-8")
    print(f"{a.frames} 枚 → {a.out}")


if __name__ == "__main__":
    main()
