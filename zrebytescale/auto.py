"""絵ごとに、描き直しの混ぜ具合を決める拡大（既定の方法）。

線を描き直す拡大（split）は、線のはっきりした絵では良いが、塗りの柔らかい絵では輪郭を硬く切りすぎて、ただの補間に負ける。どちらの絵かは、
絵そのものに聞ける：その絵を 1/k に縮めて、もう一度 k 倍にすれば、元の絵が答えになる。
  1. 二つ作る   なめらかな補間（Lanczos）と、描き直し（split）。どちらも「縮めたら入力に戻る」ように差し戻す
  2. 試す       縮めた絵でも同じ二つを作り、締め具合を変えた差も並べて、入力にいちばん近くなる混ぜ方を最小二乗で決める
  3. 混ぜる     その混ぜ方で本番の二つを混ぜ、もう一度差し戻す
2 倍より大きい時（far）は、2 倍ずつ大きくした絵と、いちどに大きくした絵の平均をとり、縁に沿った向きにだけならす。描き直しの線は、大きくするほど元の画素の
段々をなぞって波打つので。混ぜ方は 2 倍の試しで決めた物を使う。小さく切り抜いた絵では試しができないので、切り抜く前の絵（teach）で試す。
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
FAR = 2.             # この倍率までは、いちどに大きくする
ONCE = 4.            # この倍率を超えたら、いちどに大きくした絵は混ぜない（2 倍ずつだけ）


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


def along(a: np.ndarray, s: float) -> np.ndarray:
    """縁に沿った向きにだけならす（縁をまたがないので、ぼけない）。縁の向きは、まわりの明暗の傾きから。s：px のものさし"""
    g = _blur(np.float32(a[..., :3].mean(2)), .8)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    xx, yy, xy = (_blur(q, 2 * s) for q in (x * x, y * y, x * y))
    turn = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    sure = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 4)          # 向きのはっきりした所だけ（角や、模様の無い所はそのまま）
    X, Y = np.meshgrid(np.arange(a.shape[1], dtype=np.float32), np.arange(a.shape[0], dtype=np.float32))
    c, q = np.float32(np.cos(turn)), np.float32(np.sin(turn))
    out, all_ = a.copy(), 1.
    for t in (.7, 1.4, 2.1, 2.8):
        v = float(np.exp(-(t / 1.4) ** 2 / 2))
        for d in (-t * s, t * s):
            out += v * cv2.remap(a, X + np.float32(d) * c, Y + np.float32(d) * q, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(a.shape)
            all_ += v
    return a + (out / all_ - a) * sure[..., None]


def _parts(L, D, s, far=False):
    """混ぜる材料：描き直しとの差と、二つの絵の締め具合（far：縁に沿ってならした差も）。s：k / 2（材料の細かさを、倍率に合わせる）"""
    return ([along(L, s) - L, along(D, s) - D] if far else []) + [D - L, L - _blur(L, .7 * s), L - _blur(L, 1.5 * s), D - _blur(D, .7 * s), D - _blur(D, 1.5 * s),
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


def _learn(pic, k, draw, noise, plain, far):
    """(混ぜ方, 決めたこと)。pic を 1/k に縮めて k 倍に戻す試しで決める。混ぜ方：_parts の順の重さ（plain の時は、描き直しの割合だけ）"""
    only = np.eye(8)[2] if far else np.eye(6)[0]                         # 描き直しだけ
    h, w = pic.shape[:2]
    little = (int(round(w / k)), int(round(h / k)))
    if min(little) < LEAST:                                              # 小さすぎて試せない絵
        return only, {"redraw": 1., "tried": False}
    l, d = _both(_small(pic, little), (w, h), draw, noise, plain)        # noqa: E741
    if plain:
        t = float(np.clip(((d - l) * (pic - l)).sum() / max(float(((d - l) ** 2).sum()), 1e-6), 0, 1))
        return only * t, {"redraw": round(t, 2), "tried": True}
    A = np.stack([q.ravel() for q in _parts(l, d, k / 2, far)])
    G, e = A @ A.T, (pic - l).ravel()
    g = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), A @ e)
    miss = float(np.sqrt(((e - g @ A) ** 2).mean()))
    much = 0. if far else np.clip((_flat(pic) - FLAT[0]) / (FLAT[1] - FLAT[0]), 0, 1)       # far では本番の線も同じように細いので、試しを信じる
    lo, hi = np.float64(LOST) * (1 - much) + np.float64(THIN) * much
    doubt = float(np.clip((miss - lo) / (hi - lo), 0, 1))
    g = g * (1 - doubt) + only * doubt
    return g, {"redraw": round(float(g @ only), 2), "miss": round(miss, 1), "tried": True}


def _mix(pic, size, g, draw, noise, plain, far):
    L, D = _both(pic, size, draw, noise, plain)
    if plain:
        return L + (D - L) * float(g.max())
    return L + sum(v * q for v, q in zip(g, _parts(L, D, size[0] / pic.shape[1] / 2, far)))


def enlarge(rgba: np.ndarray, size: tuple[int, int], style: str = "cel", teach: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """(size に拡大した RGBA, 決めたこと)。teach：混ぜ方を決めるのに使う、切り抜く前の絵（RGBA。無ければ rgba 自身）
    redraw：描き直しの混ぜ具合（0：補間だけ　1：描き直しだけ）　miss：試しの外れ（0〜255）"""
    from .draw.enlarge_set import over, shrink, split_picture
    whole = rgba if teach is None else teach
    clear = _over(rgba)[1] or _over(whole)[1]

    def lay(a):
        return _over(a)[0] if not clear or _over(a)[1] else np.dstack([np.float32(a[..., :3]), np.full(a.shape[:2], 255, np.float32)])
    pic, master = lay(rgba), lay(whole)
    h, w = pic.shape[:2]
    k = size[0] / w
    far = k > FAR + 1e-6

    def draw(p, to):
        f = over(to)
        big = split_picture(_back(p, clear), (int(round(to[0] * f)), int(round(to[1] * f))), style)
        return lay(shrink(big, to))

    noise, plain = noise_of(master), blocks_of(whole) > BLOCKS
    g, how = _learn(master, FAR if far else k, draw, noise, plain, far)
    how = {"noise": round(noise, 2), "jpeg": plain, **how}
    if not far:
        X = _mix(pic, size, g, draw, noise, plain, False)
        return _back(X if plain or not how["tried"] else settle(X, pic, 8, noise), clear), how
    X, at = pic, (w, h)
    while at != tuple(size):                                             # 2 倍ずつ
        now = tuple(size) if size[0] / at[0] <= FAR + 1e-6 else (int(at[0] * 2), int(at[1] * 2))
        Y = _mix(X, now, g, draw, noise if X is pic else 0., plain, True)
        X, at = Y if plain else settle(Y, X, 8, noise if X is pic else 0.), now
    if k <= ONCE + 1e-6:
        X = (X + _mix(pic, size, g, draw, noise, plain, True)) / 2
    X = along(X, k / 2)
    return _back(np.clip(X, 0, 255) if plain else settle(X, pic, 3, noise), clear), how
