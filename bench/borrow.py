"""はっきりした絵から細部を借りる（zrebytescale.borrow）の、答えのある組を自分で描く（自作。著作物は使わない）。

使い方：python bench/borrow.py [組の名前 …]                組ごとに、直した絵が答えにどれだけ近いかを測る（絵を変えて 3 枚ずつの平均）
        python bench/borrow.py --draw <出力フォルダ>        絵を書き出す（ぼけた絵・はっきりした絵・答え）
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import anime                                                                      # noqa: E402
import depth                                                                      # noqa: E402

U, SIDE = 8, 200                          # 元の絵を描く細かさ（ぼけた絵の 1 px の何倍か）、ぼけた絵の大きさ（px）
SEEDS = 1, 2, 3                           # 測る時に使う絵の番号


@dataclass
class Case:
    said: str                             # どんな組か
    blur: float = 1.                      # ぼけ（σ、ぼけた絵の px）
    jpeg: int = 80                        # JPEG の画質
    turn: float = 0.                      # 回り（度）
    grow: float = 1.                      # 大きさ
    bend: float = 0.                      # なだらかなゆがみ（ぼけた絵の px）
    light: tuple | None = None            # (掛ける, 足す)：光の色
    shut: bool = False                    # 片目を閉じる
    moves: bool = False                   # 背景の上を、人物が動く
    other: bool = False                   # 別の絵を、はっきりした絵として渡す
    k: int = 3                            # 答え・はっきりした絵の細かさ


CASES = {"同じ絵": Case("縮めてぼけた、同じ絵"),
         "回して寄せた": Case("5 度回して、少し寄せた", turn=5., grow=1.12),
         "夕方の光": Case("夕方の色になった", light=((1.03, .86, .7), (-4., -8., -12.)), turn=-2.),
         "ゆがんだ": Case("なだらかにゆがんだ（描き直し・息づかい）", bend=2.2),
         "目を閉じた": Case("片目を閉じた", shut=True, turn=1.),
         "人物が動いた": Case("背景の上を、人物が動いた", moves=True),
         "ひどいぼけ": Case("ぼけ σ 2.5 px、JPEG 60", blur=2.5, jpeg=60, k=4),
         "別の絵": Case("別の人の絵を渡した", other=True)}


def _warped(a: np.ndarray, turn=0., grow=1., shift=(0., 0.), bend=0., border=cv2.BORDER_REFLECT_101) -> np.ndarray:
    """細かい絵 a を、回し・大きくし・ずらし（px は、ぼけた絵の px）・ゆがめる"""
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), turn, grow)
    M[:, 2] += np.float64(shift) * U
    if bend:
        r = np.random.default_rng(3)
        d = [cv2.resize(r.normal(0, 1, (4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) for _ in range(2)]
        y, x = np.mgrid[:h, :w].astype(np.float32)
        a = cv2.remap(a, *(np.float32(p + q / np.abs(q).max() * bend * U) for p, q in zip((x, y), d)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border).reshape(a.shape)


def pair(name: str, seed: int = 1, side: int = SIDE) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """(ぼけた絵, はっきりした絵, 答え, 答えの大きさで見た、変わった所, 答えの細かさ k)"""
    c = CASES[name]
    less = lambda a, k: cv2.resize(np.float32(a), None, fx=k / U, fy=k / U, interpolation=cv2.INTER_AREA)       # noqa: E731
    if c.moves:
        back, (body, m) = np.float32(depth.town(seed, side)), depth.figure(side)
        own = back * (1 - m) + body * m
        m1 = _warped(m, 2., 1., (13., 5.), border=cv2.BORDER_CONSTANT)
        now = _warped(back, shift=(-6., 1.)) * (1 - m1) + _warped(np.float32(body), 2., 1., (13., 5.)) * m1
        gone = np.zeros(now.shape[:2], np.float32)
    else:
        own = np.float32(anime.paint("kao", seed, side)[0])
        now, gone = own.copy(), np.zeros(own.shape[:2], np.float32)
        if c.shut:                                                                # 右目を閉じる（まぶたの色で塗って、線を引く）
            n = side * U
            at, wide = (int(.65 * n), int(.535 * n)), (int(.115 * n), int(.1 * n))
            now, m = np.ascontiguousarray(np.uint8(now)), np.zeros(own.shape[:2], np.uint8)
            cv2.ellipse(now, at, wide, 0, 0, 360, (253, 230, 216), -1, cv2.LINE_AA)
            cv2.ellipse(now, (at[0], at[1] + wide[1] // 4), (int(wide[0] * .8), wide[1] // 3), 0, 15, 165, (44, 30, 40), int(1.6 * U), cv2.LINE_AA)
            cv2.ellipse(m, at, (wide[0] + U, wide[1] + U), 0, 0, 360, 1, -1)
            now, gone = np.float32(now), np.float32(m)
        now, gone = _warped(now, c.turn, c.grow, bend=c.bend), _warped(gone, c.turn, c.grow, bend=c.bend)
        if c.light:
            now = np.clip(now * np.float32(c.light[0]) + np.float32(c.light[1]), 0, 255)
        if c.other:
            own = np.float32(anime.paint("kao", seed + 5, side)[0])[:, ::-1]
    small = less(cv2.GaussianBlur(now, (0, 0), c.blur * U), 1) + np.random.default_rng(seed).normal(0, .8, (side, side, 3))
    small = cv2.imdecode(cv2.imencode(".jpg", np.uint8(np.clip(np.rint(small), 0, 255))[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, c.jpeg])[1], cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(small), np.uint8(np.clip(np.rint(less(own, c.k)), 0, 255)), less(now, c.k), less(gone, c.k) > .5, c.k


def near(a: np.ndarray, answer: np.ndarray, on: np.ndarray | None = None) -> float:
    """答えとの近さ（PSNR、dB）。on：見る所。省くと、答えの絵の輪郭のまわり"""
    if on is None:
        g = np.float32(answer) @ np.float32((.299, .587, .114))
        on = cv2.dilate(np.uint8(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) > 60), np.ones((3, 3), np.uint8)) > 0
    return 10 * float(np.log10(255 ** 2 / max(float(((np.float32(a) - answer)[on] ** 2).mean()), 1e-6)))


def rgba(a: np.ndarray) -> np.ndarray:
    return np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])


def main(names) -> None:
    from zrebytescale.draw.enlargefolder import one
    print("組（輪郭の近さ、dB）    引き伸ばし  きれい  借りた   変わった所：きれい  借りた   借りた割合")
    for n in names or CASES:
        rows = []
        for seed in SEEDS:
            small, own, answer, gone, k = pair(n, seed)
            plain = one(rgba(small), k, "kirei")[0][..., :3]
            big, told = one(rgba(small), k, "kirei", clear=[own])
            big, wide = big[..., :3], cv2.resize(small, answer.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            rows.append([near(wide, answer), near(plain, answer), near(big, answer), *((near(a, answer, gone) for a in (plain, big)) if gone.any() else (np.nan,) * 2),
                         told["borrowed"]])
        wide, plain, big, was, now, share = np.mean(rows, 0)
        far = f"{was:6.1f}  {now:6.1f}" if was == was else "     -       -"
        print(f"{n:　<8}  {wide:12.1f}  {plain:6.1f}  {big:6.1f}   {far:>20}   {share:10.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--draw"]:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(CASES, 1):
            for said, a in zip(("ぼけた絵", "はっきりした絵", "答え"), pair(n)):
                cv2.imencode(".png", np.uint8(np.clip(np.rint(a), 0, 255))[..., ::-1])[1].tofile(out / f"{i}_{n}_{said}.png")
    else:
        main(sys.argv[1:])
