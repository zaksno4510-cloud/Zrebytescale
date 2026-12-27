"""動画を 1 枚ずつ直した時のちらつきを、連番（zrebytescale.film）がどれだけ消すか。絵は自分で描く（自作。著作物は使わない）。ffmpeg が要る

使い方：python bench/flicker.py [方式 …]                  既定は auto・kirei・kukkiri

  ちらつき   直した絵と正解との差を、物の動きに合わせて重ねた時に、コマからコマへ変わる量（線や色の境のそば。小さいほどよい）
  輪郭       線や色の境のそばの近さ（PSNR。大きいほどよい）
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import anime  # noqa: E402
import borrow as BB  # noqa: E402
import depth  # noqa: E402
import movie  # noqa: E402

from zrebytescale.clear import LUMA  # noqa: E402

MANY, SIDE, U, K = 8, 176, depth.U, 2                  # コマの数・コマの大きさ（px）・元の絵の細かさ（1 px の何倍か）・倍率
BLUR, CRF, EDGE = .9, 20, 8                            # ぼけ（px）・圧縮の強さ・測らない縁（px）
SCENES = "止まっている", "口だけ動く", "髪がゆれる", "人が歩く", "カメラが横へ", "カメラが寄る"


def _over(back: np.ndarray, body: np.ndarray, on: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    move = lambda a: cv2.warpAffine(np.float32(a), np.float32([[1, 0, dx * U], [0, 1, 0]]), a.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)     # noqa: E731
    m = move(on[..., 0])[..., None]
    return back * (1 - m) + move(body) * m, m[..., 0]


def moving(name: str) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """(細かい絵の列, コマ t の点が t+1 のどこへ行くか（K 倍の絵の px）, コマ t で追える所)"""
    back, (body, on), n, big = np.float32(depth.town(2, SIDE)), depth.figure(SIDE), SIDE * U, SIDE * K
    y, x = np.mgrid[:n, :n].astype(np.float32)
    Y, X = np.mgrid[:big, :big].astype(np.float32)
    still, clear, less = np.zeros((big, big, 2), np.float32), np.ones((big, big), bool), lambda m: cv2.resize(m, (big, big), interpolation=cv2.INTER_AREA)
    pics, flow, seen = [], [], []
    for t in range(MANY):
        go, see = still, clear
        if name == "人が歩く":
            pic, m = _over(back, body, on, 1.7 * t - 6)
            own, after = cv2.dilate(less(m), np.ones((5, 5))) > .01, cv2.dilate(less(_over(back, body, on, 1.7 * (t + 1) - 6)[1]), np.ones((5, 5))) > .01
            go, see = np.where(own[..., None], np.float32((1.7 * K, 0)), still), own | ~after          # 次のコマで人に隠れる背景は、追えない
        elif name == "髪がゆれる":
            face, sway = np.float32(anime.paint("kao", 3, SIDE)[0]), [2.2 * np.sin(2 * np.pi * (t + d) / MANY) for d in (0, 1)]
            top = lambda v, h: np.clip(1 - v / (.55 * h), 0, 1) ** 2                                   # noqa: E731
            pic = cv2.remap(face, x - np.float32(sway[0] * U) * top(y, n), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            go = np.dstack([np.float32((sway[1] - sway[0]) * K) * top(Y, big), still[..., 0]])
        else:
            pic = _over(back, body, on, 0)[0]
            if name == "口だけ動く":                                                                   # 2 コマずつ：閉じる・開く・半分・閉じる
                wide = (0, 1, .5, 0)[t // 2 % 4]
                pic = cv2.ellipse(np.uint8(pic), (int(.52 * n), int(.55 * n)), (int(.035 * n), int((.004 + .03 * wide) * n)), 0, 0, 360, (150, 60, 70), -1, cv2.LINE_AA)
                see = clear & ~cv2.dilate(np.uint8(np.hypot((X - .52 * big) / (.06 * big), (Y - .55 * big) / (.05 * big)) < 1), np.ones((3, 3), np.uint8)).astype(bool)
            elif name == "カメラが横へ":
                pic = cv2.warpAffine(np.float32(pic), np.float32([[1, 0, 1.7 * t * U], [0, 1, .4 * t * U]]), (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                go = still + np.float32((1.7 * K, .4 * K))
            elif name == "カメラが寄る":
                pic = cv2.warpAffine(np.float32(pic), cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), 0, 1.012 ** t), (n, n), flags=cv2.INTER_LINEAR)
                go = np.dstack([X - (big - 1) / 2, Y - (big - 1) / 2]) * np.float32(.012)
        pics.append(np.float32(pic))
        flow.append(go)
        seen.append(see)
    return pics, flow, seen


def shimmer(got: list[np.ndarray], true: list[np.ndarray], flow: list[np.ndarray], seen: list[np.ndarray]) -> float:
    h, w = true[0].shape[:2]
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    off, e, r = [(np.float32(a) - b) @ LUMA for a, b in zip(got, true)], EDGE * K, []
    for t in range(len(true) - 1):
        d = cv2.remap(off[t + 1], X + flow[t][..., 0], Y + flow[t][..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) - off[t]
        r.append(((d[on] ** 2).mean() / 2) if (on := _edges(true[t], seen[t], e)).any() else 0.)
    return float(np.sqrt(np.mean(r)))


def _edges(true: np.ndarray, seen: np.ndarray, e: int) -> np.ndarray:
    g, on = np.float32(true) @ LUMA, np.zeros(true.shape[:2], bool)
    near = cv2.dilate(np.uint8(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) > 60), np.ones((3, 3), np.uint8)) > 0
    on[e:-e, e:-e] = (near & seen)[e:-e, e:-e]
    return on


def one(task) -> tuple[str, str, bool, float, float]:
    from zrebytescale import film
    from zrebytescale.draw.enlargefolder import one as alone
    cv2.setNumThreads(1)
    name, way, row = task
    pics, flow, seen = moving(name)
    small = lambda a, k: cv2.resize(a, (SIDE * k, SIDE * k), interpolation=cv2.INTER_AREA)               # noqa: E731
    true = [small(p, K) for p in pics]
    frames = [BB.rgba(f) for f in movie.coded([np.uint8(np.clip(np.rint(small(cv2.GaussianBlur(p, (0, 0), BLUR * U), 1)), 0, 255)) for p in pics], CRF)]
    if way == "補間":
        got = [cv2.resize(f[..., :3], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC) for f in frames]
    else:
        got = [q[0][..., :3] for q in (film.enlarge(frames, K, way, jobs=1) if row else (alone(f, K, way) for f in frames))]
    return name, way, row, shimmer(got, true, flow, seen), float(np.mean([BB.near(a, t, _edges(t, s, EDGE * K)) for a, t, s in zip(got, true, seen)]))


def main(ways: list[str]) -> None:
    ways = ways or ["auto", "kirei", "kukkiri"]
    tasks = [(name, way, row) for way in ("kukkiri", "kirei", "auto", "補間")[:] if way in (*ways, "補間") for name in SCENES for row in (False, True) if way != "補間" or not row]
    with ProcessPoolExecutor(4) as pool:
        got = {q[:3]: q[3:] for q in pool.map(one, tasks)}
    print("ちらつき（1 枚ずつ → 連番）と、輪郭の近さ（1 枚ずつ → 連番）")
    for name in SCENES:
        print(name, " 補間 {:.1f}・{:.1f} dB".format(*got[name, "補間", False]))
        for way in ways:
            (a, p), (b, q) = got[name, way, False], got[name, way, True]
            print(f"    {way:8s} {a:5.2f} → {b:5.2f}    {p:5.1f} → {q:5.1f} dB")


if __name__ == "__main__":
    main(sys.argv[1:])
