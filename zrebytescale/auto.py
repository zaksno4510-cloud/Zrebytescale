"""絵ごとに、描き直しの混ぜ具合を決める拡大（既定の方法）。

線を描き直す拡大（split）は、線のはっきりした絵では良いが、塗りの柔らかい絵では輪郭を硬く切りすぎて、ただの補間に負ける。どちらの絵かは、
絵そのものに聞ける：その絵を 1/k に縮めて、もう一度 k 倍にすれば、元の絵が答えになる。
  1. 二つ作る   なめらかな補間（Lanczos）と、描き直し（split）。どちらも「縮めたら入力に戻る」ように差し戻す
  2. 試す       縮めた絵でも同じ二つを作り、締め具合を変えた差も並べて、入力にいちばん近くなる混ぜ方を最小二乗で決める
  3. 混ぜる     その混ぜ方で本番の二つを混ぜ、もう一度差し戻す
JPEG のます目の跡がある絵では、差し戻すと汚れまで戻るので、2 で二つの混ぜ具合だけを決めて、差し戻さない。
絵の外の物（学習済みのモデルや、ほかの絵）は使わない。
"""
from __future__ import annotations

import cv2
import numpy as np

from .diagnose import BLOCKS, GRAIN, blocks_of
from .stack import noise_of

LEAST = 64           # px：試しの絵の短い辺が、これより小さくなる倍率では試さない
LOST = (14., 20.)    # 0〜255：試しの外れがこれを超える絵（網点など、縮めると別の物になる絵）は、試しを信じず描き直しに寄せる
THIN = (4.5, 8.5)    # 平らな面ばかりの絵での、同じ値。外れが大きいのは、縮めて線が細くなりすぎた時だけなので、早めに寄せる
FLAT = (.6, .8)      # となりとの差が 3 以下の px の割合。これより多ければ、平らな面ばかりの絵
CORE = 1.5           # 差し戻しで、雑音のこの倍までの食い違いは戻さない
TURNS = 20


def _blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s).reshape(a.shape)


def _small(a, size):
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], -1)


def settle(big: np.ndarray, pic: np.ndarray, turns: int = TURNS, noise: float = 0.) -> np.ndarray:
    """big を、縮めたら pic に戻る絵へ、なめらかに直す（差し戻し）"""
    h, w = pic.shape[:2]
    H, W = big.shape[:2]
    k, core = W / w, CORE * noise if noise > GRAIN else 0.
    X = np.float32(big).copy()
    for _ in range(turns):
        r = pic - _small(X, (w, h))
        if core:
            r = np.sign(r) * np.maximum(np.abs(r) - core, 0)
        X = np.clip(X + _blur(cv2.resize(r, (W, H), interpolation=cv2.INTER_NEAREST).reshape(X.shape), k / 2), 0, 255)
    return X


def _parts(L, D, s):
    """混ぜる材料：描き直しとの差と、二つの絵の締め具合。s：k / 2（材料の細かさを、倍率に合わせる）"""
    return [D - L, L - _blur(L, .7 * s), L - _blur(L, 1.5 * s), D - _blur(D, .7 * s), D - _blur(D, 1.5 * s),
            L - np.dstack([cv2.bilateralFilter(L[..., i], 0, 20, 1.5 * s) for i in range(L.shape[2])])]


def _flat(a):
    """平らな px の割合"""
    k = np.ones((3, 3), np.uint8)
    return float(((cv2.dilate(a, k) - cv2.erode(a, k)).reshape(a.shape).max(2) <= 3).mean())


def _both(pic, size, draw, noise, plain=False):
    L = cv2.resize(pic, size, interpolation=cv2.INTER_LANCZOS4).reshape(size[1], size[0], -1)
    if plain:
        return L, draw(pic, size)
    return settle(L, pic, noise=noise), settle(draw(pic, size), pic, noise=noise)


def _over(rgba):
    """透明な所のある絵は、色に不透明度を掛けた 4 色として扱う（ふちに、透明な所の色が混ざらない）"""
    a = np.float32(rgba)
    if rgba.shape[2] == 3 or (rgba[..., 3] == 255).all():
        return a[..., :3], False
    return np.dstack([a[..., :3] * a[..., 3:] / 255, a[..., 3]]), True


def _back(X, clear):
    if not clear:
        return np.dstack([np.uint8(np.clip(np.rint(X), 0, 255)), np.full(X.shape[:2], 255, np.uint8)])
    a = np.clip(X[..., 3:], 0, 255)
    rgb = np.where(a > .5, X[..., :3] * 255 / np.maximum(a, .5), 0)
    return np.uint8(np.clip(np.rint(np.dstack([rgb, a])), 0, 255))


def enlarge(rgba: np.ndarray, size: tuple[int, int], style: str = "cel") -> tuple[np.ndarray, dict]:
    """(size に拡大した RGBA, 決めたこと)。redraw：描き直しの混ぜ具合（0：補間だけ　1：描き直しだけ）　miss：試しの外れ（0〜255）"""
    from .draw.enlarge_set import over, shrink, split_picture
    pic, clear = _over(rgba)
    h, w = pic.shape[:2]
    k = size[0] / w

    def draw(p, to):
        f = over(to)
        big = split_picture(_back(p, clear), (int(round(to[0] * f)), int(round(to[1] * f))), style)
        return _over(shrink(big, to))[0] if clear else np.float32(shrink(big, to)[..., :3])

    noise = noise_of(pic)
    plain = blocks_of(rgba) > BLOCKS
    L, D = _both(pic, size, draw, noise, plain)
    little = (int(round(w / k)), int(round(h / k)))
    how = {"noise": round(noise, 2), "jpeg": plain}
    if min(little) < LEAST:                                              # 小さすぎて試せない絵
        return _back(D, clear), {**how, "redraw": 1., "tried": False}
    l, d = _both(_small(pic, little), (w, h), draw, noise, plain)        # noqa: E741
    if plain:
        t = float(np.clip(((d - l) * (pic - l)).sum() / max(float(((d - l) ** 2).sum()), 1e-6), 0, 1))
        return _back(L + (D - L) * t, clear), {**how, "redraw": round(t, 2), "tried": True}
    A = np.stack([q.ravel() for q in _parts(l, d, k / 2)])
    G, e = A @ A.T, (pic - l).ravel()
    g = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), A @ e)
    miss = float(np.sqrt(((e - g @ A) ** 2).mean()))
    much = np.clip((_flat(pic) - FLAT[0]) / (FLAT[1] - FLAT[0]), 0, 1)
    lo, hi = np.float64(LOST) * (1 - much) + np.float64(THIN) * much
    doubt = float(np.clip((miss - lo) / (hi - lo), 0, 1))
    g = g * (1 - doubt) + np.eye(len(g))[0] * doubt
    X = L + sum(v * q for v, q in zip(g, _parts(L, D, k / 2)))
    return _back(settle(X, pic, 8, noise), clear), {**how, "redraw": round(float(g[0]), 2), "miss": round(miss, 1), "tried": True}
