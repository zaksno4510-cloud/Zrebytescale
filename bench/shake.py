"""Camera shake: how well the path is read and undone, and whether unshaken pictures are left alone.

  python bench/shake.py [--only sheet kao kanban ...] [--kinds l9 c8 no ...] [--seed 3]
  python bench/shake.py --hand [--only kao kanban ...] [--seed 3]

Self-made pictures are shaken in fine detail (8 times finer than the input), shrunk, and given noise or JPEG damage. Shown per picture:
edge PSNR of the shaken picture, after --unshake, and after undoing the true path (the best that could be reached), then what was read.

--hand: short straight shakes (35 degrees) undone by --shake with the length and angle given: right, and missed by 20 % and 10 degrees."""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import compare  # noqa: E402
import hard  # noqa: E402

from zrebytescale import shake as K  # noqa: E402

U, KINDS = hard.U, {"l5": (5, .45), "l9": (9, 2.), "l16": (16, .2), "c8": (8, None), "c14": (14, None), "l7n": (7, 1.2), "l7j": (7, 1.2),
                    "hand": (10, None), "no": (0, 0), "g12": (0, 0), "g2j": (0, 0)}                           # the length and angle of a straight shake; None: a curved one
NOTE = {"hand": "a phone that turns while it takes the photo: different at every place, JPEG 90", "l7n": "noise 4", "l7j": "JPEG 85", "no": "sharp", "g12": "blurred 1.2 px", "g2j": "blurred 2 px, JPEG 80"}


def curve(r, long: float) -> np.ndarray:
    """A bent path, run through at a changing speed (points in order of time, input px)"""
    t, turn = np.linspace(0, 1, 1200), r.uniform(0, np.pi)
    a, b = (.35 * np.sin(np.pi * t * r.uniform(.8, 1.6)) for _ in range(2))
    q = np.stack([np.cos(turn) * t + np.sin(turn) * a, np.sin(turn) * t - np.cos(turn) * b], 1)
    s = np.cumsum(1 + .6 * np.sin(2 * np.pi * (t * r.uniform(.7, 1.5) + r.uniform())))
    q = np.stack([np.interp(s / s[-1], t, q[:, i]) for i in (0, 1)], 1)
    q *= long / np.hypot(*np.diff(q, axis=0).T).sum()
    return q - q.mean(0)


def drawn(name: str, seed: int, sheet=("moji", "sen", "ha", "iro")) -> np.ndarray:
    """A picture, U times finer. "sheet": letters, line art, leaves and colour patches side by side (960 x 960 input px)"""
    if name != "sheet":
        return compare.drawn(name, seed)
    return np.vstack([np.hstack([compare.drawn(n, seed + i) for i, n in enumerate(row)]) for row in (sheet[:2], sheet[2:])])


def turned(big: np.ndarray, seed: int, roll: float = 5) -> tuple[np.ndarray, np.ndarray]:
    """A photo taken while the camera moves and turns: every place has its own path, and the light is summed (the picture; the true motion, K.Shake.move)"""
    r, fine, steps = np.random.default_rng(seed), 2, 60
    a = (np.float32(hard.shrink(big, U // fine)) / 255) ** K.TONE
    h, w = a.shape[:2]
    roll, wave = r.choice((-1, 1)) * roll, r.uniform(-1, 1, 2)                      # roll: px at the corners of the picture
    t = np.linspace(-.5, .5, K.POINTS)[:, None]
    move = t * np.float64([[3, 9, 0, roll, -roll, 0]]) + np.cos(2 * np.pi * t) * np.float64([[*wave, 0, 0, 0, 0]])
    move -= move.mean(0)
    y, x = np.float32(np.mgrid[:h, :w])
    u, v, out = (x - w / 2) / np.float32(np.hypot(h, w) / 2), (y - h / 2) / np.float32(np.hypot(h, w) / 2), 0
    for s in np.linspace(0, K.POINTS - 1, steps):
        m = fine * np.float32([np.interp(s, np.arange(K.POINTS), c) for c in move.T])
        out = out + cv2.remap(a, x - m[0] - u * m[2] - v * m[4], y - m[1] - u * m[3] - v * m[5], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    a = 255 * (cv2.resize(out / steps, None, fx=1 / fine, fy=1 / fine, interpolation=cv2.INTER_AREA)) ** (1 / K.TONE)
    a = compare.u8(a + r.normal(0, 1.5, a.shape))
    return cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)[..., ::-1].copy(), move


def shaken(big: np.ndarray, kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(the picture, U times finer, shaken, shrunk and damaged; the true path)"""
    if kind == "hand":
        return turned(big, seed)
    r = np.random.default_rng(seed)
    long, angle = KINDS[kind]
    path = curve(r, long) if angle is None else np.linspace(-.5, .5, 1200)[:, None] * long * np.float64([[np.cos(angle), np.sin(angle)]])
    k = K.spread(path[::6] * U, {"no": .4, "g12": 1.2, "g2j": 2.}.get(kind, .5) * U, int((np.abs(path).max() + 7) * U))
    a = hard.shrink(cv2.filter2D(np.float32(big), -1, k[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101), U)
    a = compare.u8(np.float32(a) + r.normal(0, 4 if kind == "l7n" else 1, a.shape))
    if kind in ("l7j", "g2j"):
        a = cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85 if kind == "l7j" else 80])[1], 1)[..., ::-1].copy()
    return a, path


def short(big: np.ndarray, long: float, light: bool, seed: int) -> np.ndarray:
    """A short straight shake at 35 degrees, in the numbers of the file (drawing) or in light (photo)"""
    k = K.spread(np.linspace(-.5, .5, 200)[:, None] * long * U * np.float64([[np.cos(np.radians(35)), np.sin(np.radians(35))]]), .5 * U, int((long / 2 + 7) * U))
    a = np.float32(big) / 255
    a = np.float32(hard.shrink(255 * cv2.filter2D(a ** K.TONE if light else a, -1, k[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101), U))
    a = 255 * np.clip(a / 255, 0, 1) ** (1 / K.TONE) if light else a
    return compare.u8(a + np.random.default_rng(seed).normal(0, 1, a.shape))


def by_hand(name: str, seed: int) -> None:
    big = drawn(name, seed)
    t = compare.u8(hard.shrink(big, U))
    for long in (3, 6):
        for kind, end in (("drawing", ",絵"), ("photo", "")):
            pic = short(big, long, not end, 1)
            row = [compare.score(pic, t)[0]] + [compare.score(K.unshaken(pic, hand=f"{l},{a},{n}{end}")[0], t)[0] for l, a in ((long, 35), (1.2 * long, 45)) for n in (1, 2)]
            print(f"{long} px {kind:8s}{name:8s}{row[0]:6.1f} → " + "  ".join(f"{what} {v:5.1f}" for what, v in zip(("right", "right, smoothing 2", "missed", "missed, smoothing 2"), row[1:])), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", default=["sheet", "kao", "kanban", "fuki", "telop", "iro", "sen", "moji", "ha", "nuno", "moyo"])
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--hand", action="store_true")
    a = p.parse_args()
    for name in a.only:
        if a.hand:
            if name != "sheet":
                by_hand(name, a.seed)
            continue
        big = drawn(name, a.seed)
        t = compare.u8(hard.shrink(big, U))
        for kind in a.kinds:
            if (kind == "hand") != (name == "sheet"):                              # a turning camera needs a picture large enough to see that places differ
                continue
            pic, path = shaken(big, kind, a.seed)
            begin = time.time()
            got = K.read(pic)
            sec, before = time.time() - begin, compare.score(pic, t)[0]
            best = compare.score(K.steady(pic, K.Shake(path, K.TIP, 0, True, pic.shape[:2]) if kind == "hand" else K.Shake(path[::6], K.TIP, 0)), t)[0] if KINDS[kind][0] else before
            print(f"{kind:4s}{name:8s}{before:6.1f} → {compare.score(K.steady(pic, got), t)[0] if got else before:5.1f}（known: {best:5.1f}）",
                  str(got.dict()) if got else "left alone", NOTE.get(kind, ""), f"{sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
