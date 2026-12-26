"""形の見本（上から見た、架空の乗り物）：sample の試験と試し描き用。どれも、ここで線を引いて作った物で、実在の機種や製品の形ではない。

    python bench/shapes.py 出力フォルダ          見本の PNG（背景は透明）を書き出す
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

KINDS = ("jet", "prop", "delta", "car", "boat")


def _mirror(p):
    return p + [(x, -y) for x, y in p[::-1]]


def _wing(root, tip, sweep, span, chord_root, chord_tip):
    """右の翼（x：前、y：右）。root：付け根の前縁の x"""
    return [(root, 0), (root - sweep, span), (root - sweep - chord_tip, span), (root - chord_root, 0)]


def parts(kind: str) -> list[tuple[tuple[int, int, int], list]]:
    """[(色, 多角形)]：物の長さの半分を 1 とした座標（x：前、y：右）。先の物ほど下"""
    white, grey, dark, red = (236, 238, 240), (196, 201, 207), (58, 66, 78), (196, 52, 48)
    body = [(1 - (1 - np.cos(t)) * .16, np.sin(t) * .085) for t in np.linspace(0, np.pi / 2, 7)]
    out = []

    def pair(colour, p):
        out.extend([(colour, p), (colour, [(x, -y) for x, y in p])])
    if kind == "jet":
        pair(grey, _wing(.28, 0, .46, .86, .5, .13))
        pair(dark, [(.24, .3), (.24, .4), (-.02, .4), (-.02, .3)])
        pair(red, _wing(-.72, 0, .2, .34, .24, .1))
        out += [(white, _mirror(body + [(-.6, .085), (-1, .02)])), (dark, _mirror([(.93, .045), (.86, .06)])), (red, _mirror([(-.62, .02), (-1, .02)]))]
    elif kind == "prop":
        pair(grey, _wing(.34, 0, .05, 1.05, .3, .18))
        pair(white, _wing(-.72, 0, .05, .38, .2, .13))
        pair(dark, [(.5, .3), (.5, .4), (.1, .4), (.1, .3)])
        out += [((226, 190, 70), _mirror(body + [(-.5, .1), (-1, .03)])), (dark, _mirror([(.84, .06), (.72, .075)]))]
    elif kind == "delta":
        pair(grey, [(.5, 0), (-.62, .7), (-.78, .7), (-.78, 0)])
        pair(dark, [(-.7, .05), (-.7, .16), (-.92, .15), (-.92, .05)])
        out += [(grey, _mirror([(1, .005), (.7, .07), (-.8, .09)])), (dark, _mirror([(.66, .02), (.58, .045), (.36, .045), (.3, .01)]))]
    elif kind == "car":
        out += [(red, _mirror([(1, .2), (.94, .36), (.6, .41), (-.8, .41), (-.97, .36), (-1, .2)])), (dark, _mirror([(.42, .33), (.2, .29), (.2, .0)])),
                (dark, _mirror([(-.52, .29), (-.72, .33), (-.72, .0)])), ((214, 74, 66), _mirror([(.18, .3), (-.5, .3)]))]
    elif kind == "boat":
        out += [(white, _mirror([(1, 0), (.72, .13), (.3, .22), (-.95, .2), (-1, .16)])), ((176, 128, 84), _mirror([(.8, .02), (.3, .16), (-.9, .15)])),
                (white, _mirror([(.2, .1), (.12, .13), (-.5, .13)])), (dark, _mirror([(.18, .09), (.08, .11), (.08, .0)]))]
    else:
        raise ValueError(kind)
    return out


def shape(kind: str, long: int = 480) -> np.ndarray:
    """見本（RGBA、背景は透明）。long：前後の長さ（px）。前は右"""
    k, r = 4, 1.12
    n = int(long * r)
    out, clear = np.zeros((n * k, n * k, 3), np.uint8), np.zeros((n * k, n * k), np.uint8)
    for colour, p in parts(kind):
        q = np.int32(np.rint((np.float64(p) * (long / 2) + n / 2) * k * 16))
        cv2.fillPoly(out, [q], colour, cv2.LINE_8, 4)
        cv2.fillPoly(clear, [q], 255, cv2.LINE_8, 4)
    a = np.float32(clear[..., None]) / 255
    small = cv2.resize(np.dstack([out * a, a * 255]), (n, n), interpolation=cv2.INTER_AREA)
    a = small[..., 3:]
    return np.uint8(np.rint(np.dstack([np.where(a > 0, small[..., :3] / np.maximum(a, 1e-3) * 255, 0), a]).clip(0, 255)))


def ground(size: tuple[int, int], seed: int = 0) -> np.ndarray:
    """地面（RGB、float）：草地・舗装・白線とざらつき"""
    w, h = size
    r = np.random.default_rng(seed)
    out = np.ones((h, w, 3), np.float32) * np.float32((112, 122, 92))
    for s, much in ((w / 5, 14), (w / 16, 8), (w / 60, 6), (2, 4)):
        q = cv2.resize(np.float32(r.normal(0, 1, (int(h / s) + 3, int(w / s) + 3, 1))), (w, h), interpolation=cv2.INTER_CUBIC)
        out += q[..., None] * much * np.float32((1, 1, .85))
    t = r.uniform(0, np.pi)
    d = np.float32((np.cos(t), np.sin(t)))
    yy, xx = np.mgrid[:h, :w]
    u = (xx - w * r.uniform(.4, .6)) * d[0] + (yy - h * r.uniform(.4, .6)) * d[1]
    road = np.clip(w * .17 - np.abs(u) + .5, 0, 1)[..., None]
    out = out * (1 - road) + (out * .15 + np.float32((138, 140, 142))) * road
    line = np.clip(w * .004 - np.abs(u) + .5, 0, 1)[..., None]
    return out * (1 - line) + np.float32((206, 204, 190)) * line


def photo(kind: str, turn: float, long: float, blur: float = .5, noise: float = 2., side: int = 48, seed: int = 0, sun=(.12, 300.), fine: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """(空から撮った小さな写真（RGB、uint8）, fine 倍の細かさの答え)。まん中に、長い辺が long px の kind を、turn 度回して置く。sun：影のずれ（長い辺の倍数, 向き）か None"""
    from zrebytescale.sample import _put, shape_of
    s, n = shape_of(shape(kind), kind), side * fine
    G, c = ground((n, n), seed), (n - 1) / 2
    a = _put(s, turn, long * fine, c, c, n)
    if sun:
        G = G * (1 - .62 * cv2.GaussianBlur(_put(s, turn, long * fine, c, c, n, (sun[0] * long * fine, sun[1]), True), (0, 0), fine * .06)[..., None])
    G = np.clip(G * (1 - a[..., 3:]) + a[..., :3], 0, 255)
    small = cv2.resize(cv2.GaussianBlur(G, (0, 0), blur * fine), (side, side), interpolation=cv2.INTER_AREA)
    small = small + np.random.default_rng(seed + 1).normal(0, noise, small.shape)
    return np.uint8(np.clip(np.rint(small), 0, 255)), np.uint8(np.rint(G))


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "見本")
    out.mkdir(parents=True, exist_ok=True)
    for q in KINDS:
        cv2.imwrite(str(out / f"{q}.png"), cv2.cvtColor(shape(q), cv2.COLOR_RGBA2BGRA))
        print(out / f"{q}.png")
