"""きれいにする（アニメ絵）：ぼけ・にじんだ色・細った線を直して、描き上げたような絵にする。

正確に元へ戻すより、見た目のきれいさを取る方法。塗りの透明感はそのままに、線はなめらかに細く濃く、色は線の所でそろえる。
  1. 元の大きさ  引き伸ばされた絵なら、元の小ささを見抜いて、そこから始める（段々を強めないため）
  2. 傷みを読む  ぼけ・雑音・色のにじみ・まだら・JPEG の汚れ（clear.read）
  3. 解く        2 倍の細かさで、ぼけとにじみを逆算する（clear.solve）。線画・セル塗り・字の絵は、いちど仕上げた絵から始めて、
                 もう一度解く（細い線の濃さと位置が、はっきり正しくなる。塗りの絵では変わらないので、一度だけ）
  4. 字          小さな字の並ぶ所は、紙とインクの二色しかないものとして解き直す（lettering）
  5. 仕上げ      4 倍の細かさで、線の流れをそろえ、線を入れ、境を立てる（inking.finish）
  6. 大きさ      頼まれた大きさにする。1 倍（大きさはそのまま、直すだけ）でもよい
絵の外の物（学習済みのモデルや、ほかの絵）は使わない。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from . import inking as IK
from . import lettering
from .clear import CEL, LUMA, STEPS, Dirt, Proof, even, flat_share, read, solve

TILE, EDGE = 176, 24                     # 入力の px：いちどに解く升と、まわりに付けて後で落とす分
STRETCHED = (4 / 3, 1.5, 1.75, 2., 2.5, 3., 4., 5., 6.)      # 引き伸ばしと疑う倍率
DIP = .55                                # 縮めて戻した時の外れが、近くの倍率のこの割合より小さければ、その倍率で引き伸ばされた絵
SPOTTED = 1.                             # 色のまだらがこれより強ければ、字の解き直しは使わない
LEAST = 48                               # px：元の小ささの、短い辺の下限
KERNELS = (cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_LANCZOS4, cv2.INTER_NEAREST)
NEAR = .7                                # 16 倍から先は線が何画素もあるので、頼まれた大きさの 7 割まで描けば、残りは引き伸ばすだけで足りる
ENDS = (.003, .997)                      # この絵のいちばん濃いインク・いちばん明るい所と見なす、明るさの順位


@dataclass
class Way:
    """描く前に決めること。連番では、カットで一度だけ決めて、どのコマにも同じ物を使う（film）"""
    dirt: Dirt                           # 絵から読んだ傷み
    stretched: float = 1.                # 引き伸ばされた倍率
    cel: bool | None = None              # 線画・セル塗り・字の絵か（None：絵から決める）
    ends: tuple | None = None            # この絵の、いちばん濃いインク・いちばん明るい所の明るさ（None：絵から読む）


def _resize(a, size, how):
    return cv2.resize(np.float32(a), (int(size[0]), int(size[1])), interpolation=how).reshape(int(size[1]), int(size[0]), *a.shape[2:])


def _back(y, m, how, turns=4):
    """m で割った大きさへ縮めて、how で引き伸ばした時の外れ（輪郭の所）。引き伸ばした絵なら、ほとんど 0 になる"""
    h, w = y.shape
    small = (round(w / m), round(h / m))
    s = _resize(y, small, cv2.INTER_AREA)
    for _ in range(turns):
        s = s + _resize(y - _resize(s, (w, h), how), small, cv2.INTER_AREA)
    return y - _resize(s, (w, h), how)


def stretch_of(pic: np.ndarray) -> float:
    """引き伸ばされた倍率（1：引き伸ばされていない）"""
    y = np.float32(pic[..., :3]) @ LUMA
    if min(y.shape) < 2 * LEAST:
        return 1.
    g = np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)) / 8
    inner = np.zeros(y.shape, bool)
    inner[8:-8, 8:-8] = True
    edge = inner & (g > max(float(np.quantile(g, .9)), 2.))
    if edge.sum() < 200:
        return 1.

    def miss(m):
        return min(float(np.sqrt((_back(y, m, how)[edge] ** 2).mean())) for how in KERNELS)
    found = [m for m in STRETCHED if min(y.shape) / m >= LEAST]
    seen = {m: miss(m) for m in found}
    for m in sorted(found, key=seen.get):
        near = min(miss(m * .87), miss(m * 1.13))
        if seen[m] < DIP * near and seen[m] < .25 * float(np.sqrt((g[edge] ** 2).mean())):
            return float(m)
    return 1.


def _tiles(h, w):
    """(升の始まり, 終わり) の並び。小さな余りは、となりの升に含める"""
    def cut(n):
        k = max(1, round(n / TILE))
        at = [round(i * n / k) for i in range(k + 1)]
        return list(zip(at[:-1], at[1:]))
    return [(t, b, l, r) for t, b in cut(h) for l, r in cut(w)]


def _each(work, h, w, threads):
    """升ごとに work(升) を、いくつか同時に"""
    was = cv2.getNumThreads()
    n = max(1, was if threads is None else threads)
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(work, _tiles(h, w)))
    finally:
        cv2.setNumThreads(was)


def _piece(a, t, b, l, r, k=1, edge=EDGE):                       # noqa: E741
    """まわりに edge px を付けた升（float32）。a：k 倍の細かさの、絵の全体。絵の外は、折り返した絵"""
    h, w = a.shape[:2]
    y0, y1, x0, x1 = (t - edge) * k, (b + edge) * k, (l - edge) * k, (r + edge) * k
    if min(y0, x0) >= 0 and y1 <= h and x1 <= w:
        return np.array(a[y0:y1, x0:x1], np.float32)

    def fold(i, n):
        i = i % (2 * n)
        return np.where(i < n, i, 2 * n - 1 - i)
    return np.array(a[fold(np.arange(y0, y1), h)[:, None], fold(np.arange(x0, x1), w)], np.float32)


def _paint(f, dirt, need, threads, text, told, cel=None, ends=None):
    """RGB（float）→ need 倍以上の細かさの、描き上げた絵（uint8）と、その倍率"""
    h, w = f.shape[:2]
    again = is_cel(f) if cel is None else cel                    # 線画・セル塗り・字の絵
    f, dirt = even(f, dirt)
    e, two = EDGE, np.empty((2 * h, 2 * w, 3), np.float16)       # 途中の絵は、半分の細かさの小数で持つ（0〜255 で .1 ほどの差。4K の絵でメモリが半分になる）

    def drawn(at, X, k, rounds):
        """升ひとつの仕上げ。X：2 倍の細かさの絵 → k 倍"""
        p = _piece(f, *at)
        X = X if k == 2 else cv2.resize(X, None, fx=k // 2, fy=k // 2, interpolation=cv2.INTER_CUBIC)
        return IK.finish(X, p, dirt.blur, dirt.noise, dirt.bleed, ink=ink, glow=glow, rounds=rounds, proof=Proof(p, k, dirt))

    def pull(start=None, **how):
        """全体を、升ごとに解く"""
        def one(at):
            t, b, l, r = at                                      # noqa: E741
            X = solve(_piece(f, *at), dirt, start=None if start is None else _piece(start, *at, k=2), **how)
            two[2 * t:2 * b, 2 * l:2 * r] = X[2 * e:-2 * e, 2 * e:-2 * e]
        _each(one, h, w, threads)
        return ends or [float(q) for q in np.quantile(np.float32(two[::2, ::2]) @ LUMA, ENDS)]
    if again:
        ink, glow = pull(turns=2)
        first = np.empty_like(two)

        def rough(at):
            t, b, l, r = at                                      # noqa: E741
            first[2 * t:2 * b, 2 * l:2 * r] = IK.small(drawn(at, _piece(two, *at, k=2), 4, 1), 2)[2 * e:-2 * e, 2 * e:-2 * e]
        _each(rough, h, w, threads)
        ink, glow = pull(first, steps=STEPS[1:], turns=2)
        del first
    else:
        ink, glow = pull()
    told["ends"] = ink, glow
    K = 2 if need <= 1.001 else 4
    plan = lettering.find(two, dirt.blur, dirt.noise) if text and dirt.blots < SPOTTED else None           # 色やざらつきで汚れた絵では、字の形を決めつけない
    if plan is not None:
        told["lettering"] = round(plan.share(), 4)
    out = np.empty((K * h, K * w, 3), np.uint8)

    def draw(at):
        t, b, l, r = at                                          # noqa: E741
        half = _piece(two, *at, k=2)
        X = drawn(at, half, K, IK.ROUNDS)
        if plan is not None:
            X = np.clip(lettering.write(X, half, _piece(f, *at), plan, (2 * (t - e), 2 * (l - e)), dirt), 0, 255)
        out[K * t:K * b, K * l:K * r] = np.uint8(np.rint(X[K * e:-K * e, K * e:-K * e]))
    _each(draw, h, w, threads)
    return out, K


def _more(X, threads):
    """描き上げた絵を、もう 2 倍に（線の太さは変えず、境だけ立て直す）"""
    h, w = X.shape[:2]
    e, out = 12, np.empty((2 * h, 2 * w, 3), np.uint8)

    def draw(at):
        t, b, l, r = at                                          # noqa: E741
        p = _piece(X, *at, edge=e)
        Y = IK.finish(cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), p, .3, dark=1, light=1, rounds=1)
        out[2 * t:2 * b, 2 * l:2 * r] = np.uint8(np.rint(Y[2 * e:-2 * e, 2 * e:-2 * e]))
    _each(draw, h, w, threads)
    return out


def further(rgba: np.ndarray, threads: int | None = None) -> np.ndarray:
    """描き上げた絵（RGBA）を、もう 2 倍に。形は変えず、境だけ立て直す（切り抜きを、何度でも近づけるのに使う）"""
    a = rgba[..., 3:]
    a = np.full((2 * a.shape[0], 2 * a.shape[1]), 255, np.uint8) if (a == 255).all() else _more(np.ascontiguousarray(np.repeat(a, 3, 2)), threads)[..., 1]
    return np.dstack([_more(np.ascontiguousarray(rgba[..., :3]), threads), a])


def _fill(rgb, a):
    """透明な所の色を、いちばん近い不透明な所の色で埋める（ふちの色に、見えない色が混ざらない）"""
    solid = a >= 128
    if solid.all() or not solid.any():
        return rgb
    _, lab = cv2.distanceTransformWithLabels(np.uint8(~solid), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    at = np.zeros(lab.max() + 1, np.int64)
    on = np.flatnonzero(solid.ravel())
    at[lab.ravel()[on]] = on
    return np.where((a == 0)[..., None] | (~solid)[..., None], rgb.reshape(-1, 3)[at[lab.ravel()]].reshape(rgb.shape), rgb)


def _edge(big, a):
    """透明さ：はっきりしたふちの近くで、わずかに透けた・わずかに残った所を、すっきりさせる（うすい幕のような絵は変えない）"""
    def near(q):
        return cv2.resize(np.uint8(q), big.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    k = np.ones((5, 5), np.uint8)
    hard = near((cv2.dilate(a, k) == 255) & (cv2.erode(a, k) == 0))
    out = np.where(hard, np.uint8(np.rint(np.clip((np.float32(big) - 8) * (255 / 239), 0, 255))), big)
    out = np.where(near(cv2.erode(a, k[:3, :3]) == 255) & (out > 244), 255, out)               # 元が、まわりまで不透明・透明な所
    return np.uint8(np.where(near(cv2.dilate(a, k[:3, :3]) == 0) & (out < 11), 0, out))


def _seen(p):
    """傷みを読む絵：透明な所は、灰色に重ねる"""
    a = np.float32(p[..., 3:]) / 255 if p.shape[2] == 4 else 1.
    return np.float32(p[..., :3]) * a + 128 * (1 - a)


def is_cel(rgba) -> bool:
    """線画・セル塗り・字の絵か"""
    rgb = _fill(rgba[..., :3], rgba[..., 3]) if rgba.shape[2] == 4 else rgba
    return bool(flat_share(np.float32(rgb) @ LUMA) > sum(CEL) / 2)


def decide(rgba: np.ndarray, stretched: float | None = None) -> Way:
    """絵を読んで、描き方を決める。stretched：引き伸ばされた倍率が、もう分かっている時"""
    f = _seen(rgba)
    m = stretch_of(f) if stretched is None else stretched
    f = _resize(f, (max(1, round(f.shape[1] / m)), max(1, round(f.shape[0] / m))), cv2.INTER_AREA) if m > 1 else f
    dirt = read(f)
    if m > 1:
        dirt.noise = min(dirt.noise, 2.)                                         # 縮めた絵の細かさを、雑音と読み違えないように
    return Way(dirt, m)


def enlarge(rgba: np.ndarray, size: tuple[int, int], teach: np.ndarray | None = None, text: bool = True, way: Way | None = None, threads: int | None = None) -> tuple[np.ndarray, dict]:
    """(size の RGBA, 決めたこと)。teach：傷みを読むのに使う、切り抜く前の絵（無ければ rgba 自身）。way：もう決めてある描き方（連番）"""
    way = way or decide(rgba if teach is None else teach)
    h, w = rgba.shape[:2]
    clear = rgba.shape[2] == 4 and not (rgba[..., 3] == 255).all()
    m, dirt, told = way.stretched, way.dirt, {}
    small = (max(1, round(w / m)), max(1, round(h / m)))
    if m > 1:
        told["stretched"] = round(m, 2)

    def less(a):
        return _resize(a, small, cv2.INTER_AREA) if m > 1 else np.float32(a)
    told.update(dirt.dict())
    need = size[0] / small[0]

    def make(f, cel=None, ends=None):
        X, K = _paint(f, dirt, need, threads, text, told, cel, ends)
        while K < need * (.999 if K < 16 else NEAR):
            X, K = _more(X, threads), K * 2
        return X if X.shape[1::-1] == tuple(size) else cv2.resize(X, tuple(size), interpolation=cv2.INTER_AREA if K >= need else cv2.INTER_CUBIC)
    rgb = _fill(rgba[..., :3], rgba[..., 3]) if clear else rgba[..., :3]
    out = make(less(rgb), way.cel, way.ends)
    ends = told.pop("ends")
    if clear:
        a = _edge(make(less(np.repeat(rgba[..., 3:], 3, 2)))[..., 1], rgba[..., 3])
    else:
        a = np.full(out.shape[:2], 255, np.uint8)
    return np.dstack([out, a]), {**told, "ends": tuple(round(q, 1) for q in ends)}
