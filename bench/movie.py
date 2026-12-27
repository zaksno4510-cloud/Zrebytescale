"""圧縮された動画のコマ（H.264、色は半分の細かさ）から、どこまで戻せるか。絵は自分で描く（自作。著作物は使わない）。ffmpeg が要る

使い方：python bench/movie.py [方式 …]                    既定は kirei と kukkiri

  輪郭       線や色の境のそばの近さ（PSNR。大きいほどよい）
  行きすぎ   縁のそばで、正解のまわりの、いちばん明るい所・暗い所をこえた量（白いふち・黒いふち。小さいほどよい）
  ざらつき   平らなはずの面に残った、むら（小さいほどよい）
"""
from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import borrow as BB  # noqa: E402
import depth  # noqa: E402

from zrebytescale.clear import LUMA  # noqa: E402

SIDE, FINE, EDGE = 208, 4, 8                  # コマの大きさ（px）・動かす時の細かさ・測らない縁
HARM = ((1.3, 18), (.9, 23), (.5, 28))        # ぼけ（px）と、圧縮の強さ（crf。18：よい書き出し、23：ふつう、28：配信）


def scenes() -> dict[str, np.ndarray]:
    out = {}
    for seed in (2, 5):
        (body, on), back = depth.figure(200), np.float32(depth.town(seed, 200))
        out[f"町と人 {seed}"] = back * (1 - on) + np.float32(body) * on
    return out | {f"顔 {seed}": np.float32(BB.pair("同じ絵", seed)[2]) for seed in (2, 7)}


def film(picture: np.ndarray, blur: float, crf: int) -> tuple[np.ndarray, np.ndarray]:
    """(圧縮されたコマ, 2 倍の細かさの正解)。ゆっくり動く 9 コマの、5 番目（前後のコマから作られたコマ）"""
    n = SIDE * FINE
    whole = cv2.resize(picture, (n, n), interpolation=cv2.INTER_AREA if picture.shape[0] > n else cv2.INTER_CUBIC)
    less = lambda a, s: np.uint8(np.clip(np.rint(cv2.resize(a, (s, s), interpolation=cv2.INTER_AREA)), 0, 255))      # noqa: E731
    frames = []
    for i in range(-4, 5):
        moved = cv2.warpAffine(whole, np.float32([[1, 0, 1.7 * i * FINE], [0, 1, .4 * i * FINE]]), (n, n), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        frames.append(less(cv2.GaussianBlur(moved, (0, 0), blur * FINE), SIDE))
    cut = lambda a, e: a[e:-e, e:-e]                                                                               # noqa: E731
    return cut(coded(frames, crf)[4], EDGE), cut(less(whole, 2 * SIDE), 2 * EDGE)


def coded(frames: list[np.ndarray], crf: int) -> np.ndarray:
    """H.264（色は半分の細かさ）で書いて、読み戻した列"""
    h, w = frames[0].shape[:2]
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    made = subprocess.run(["ffmpeg", "-v", "error", *raw, "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-f", "matroska", "-"],
                          input=b"".join(f.tobytes() for f in frames), capture_output=True, check=True).stdout
    seen = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", *raw, "-"], input=made, capture_output=True, check=True).stdout
    return np.frombuffer(seen, np.uint8).reshape(-1, h, w, 3)


def rims(x: np.ndarray, true: np.ndarray) -> float:
    x, t, near = np.float32(x), np.float32(true), np.ones((5, 5), np.uint8)
    grey = t @ LUMA
    edge = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)) > 60
    far = np.maximum(np.maximum(x - cv2.dilate(t, near), cv2.erode(t, near) - x), 0).max(-1)
    return float(np.sqrt((far[cv2.dilate(np.uint8(edge), np.ones((9, 9), np.uint8)) > 0] ** 2).mean()))


def rough(x: np.ndarray, true: np.ndarray) -> float:
    t, near = np.float32(true), np.ones((5, 5), np.uint8)
    d = (np.float32(x) - t) @ LUMA
    return float(np.sqrt(((d - cv2.GaussianBlur(d, (0, 0), 4))[(cv2.dilate(t, near) - cv2.erode(t, near)).max(-1) < 3] ** 2).mean()))


def one(task) -> tuple[str, int, list[float]]:
    from zrebytescale.draw.enlargefolder import one as enlarge
    way, crf, frame, true = task
    big = cv2.resize(frame, true.shape[1::-1], interpolation=cv2.INTER_CUBIC) if way == "補間" else enlarge(BB.rgba(frame), 2, way)[0][..., :3]
    return way, crf, [BB.near(big, true), rims(big, true), rough(big, true)]


def main(ways: list[str]) -> None:
    cv2.setNumThreads(1)
    ways = ["補間", *(ways or ["kirei", "kukkiri"])]
    tasks = [(way, crf, *film(picture, blur, crf)) for picture in scenes().values() for blur, crf in HARM for way in ways]
    with ProcessPoolExecutor(4) as pool:
        got = list(pool.map(one, tasks))
    print("crf  方式        輪郭   行きすぎ  ざらつき")
    for _, crf in HARM:
        for way in ways:
            a, b, c = np.mean([v for w, q, v in got if (w, q) == (way, crf)], 0)
            print(f"{crf}   {way:10s} {a:5.1f}  {b:5.1f}  {c:6.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
