"""最初からぼけている背景を直す（「くっきり」の中身）。

手前の人物ははっきり、背景はぼけている絵では、絵ぜんたいのぼけを 1 つの大きさで解くと、背景は直らないか、人物に白いふちが出る。
場所ごとにぼけの幅を読んで、ぼけた所だけを、その幅で解く。線は足さない（無い線を足すと、背景が人物より目立つ）。
  1. ぼけの地図   縁の 1 点ごとに、2 つの細かさで見た傾きの比からぼけの幅を読み、同じ物の中へ広げる（widths・spread）
  2. 分ける       ぼけた所（背景）と、はっきりした所（人物）。小さな島（ほおの赤みや、やわらかい影など）は、ぼけと見ない（find）
  3. 直す         人物を抜いて、まわりの色で埋めた絵にする。ぼけが LEFT px になるまで縮めてから解いて、境を立て、もとの大きさへ戻す（mend）
ぼけの幅を大きく読み違えると、縁に輪が出る。迷ったら小さい方に読む。
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg

from .clear import LUMA, Dirt, soft, solve
from .inking import stand
from .kirei import EDGE, _each, _less, _more, _piece

PAIRS = (.6, 1.2), (1.2, 2.4), (2.4, 4.8), (4., 8.)          # px：傾きを見る 2 つの細かさ
SHARP = .45                                                  # px：ぼけの幅の下限（はっきりした縁）
LEFT, MUCH = .8, .8                                          # px：縮めた後に残すぼけ。読んだぼけの、何割を取るか
LEVELS = 1.2, 1.7, 2.4, 3.4, 4.8, 6.8                        # px：直すぼけの幅の段
SOFT = 1.05, 1.45                                            # px：絵ぜんたいのぼけを引いた残りが、この範囲で、はっきり → ぼけ と見なす
WHOLE = 1.4                                                  # 絵ぜんたいのぼけの、この倍までは、読みのぶれと見て引く
ISLAND, HOLE = 2500, 400                                     # px²：これより小さい、ぼけた島・はっきりした島は、まわりに合わせる
NEAR = .5                                                    # 描く大きさのこの割合まで描けば、残りは引き伸ばすだけで足りる
BEYOND, CLEAR = 2.5, 6.                                      # ぼけた所を、幅の何倍だけ外へ広げるか（にじんだ色を残さないため）。0〜255：そこで止まる、はっきりした縁の強さ
AWAY = 15                                                    # px：はっきりした縁の両側の、この幅の中へは広げない（人物のふちに、輪が出るため）
EVEN = 24                                                    # px：ぼけの幅をならす広さ（奥行きで決まる物なので、ゆっくりしか変わらない）


def _slope(y, s):
    b = soft(y, s)
    return cv2.Sobel(b, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(b, cv2.CV_32F, 0, 1) / 8


def widths(y: np.ndarray, noise: float = 1.) -> tuple[np.ndarray, np.ndarray]:
    """縁の点ごとの (ぼけの幅 px, 確かさ)。縁でない所は、確かさ 0。段差をぼかした物なら、傾きの比は、ぼけの幅だけで決まる"""
    h, w = y.shape
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    out, sure = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for a, b in PAIRS:
        A, (bx, by) = np.hypot(*_slope(y, a)), _slope(y, b)
        B = np.hypot(bx, by)
        n = np.maximum(B, 1e-6)

        def along(t):
            return cv2.remap(B, X + t * bx / n, Y + t * by / n, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        at = (B >= along(1.)) & (B > along(-1.)) & (B > noise * .9 / b) & (A > 0)                 # 傾きの向きに見て、いちばん急な所
        R2 = np.clip(A / n, 1.0005, None) ** 2
        s = np.sqrt(np.maximum((b * b - R2 * a * a) / (R2 - 1), 0))
        new = at & (s < 1.6 * b) & ((s > .45 * b) | (a == PAIRS[0][0])) & (sure == 0)
        out[new], sure[new] = s[new], B[new] * np.sqrt(np.maximum(s[new], b) ** 2 + b * b)
    return out, sure


def spread(rgb: np.ndarray, value: np.ndarray, much: np.ndarray, k: int = 4, tight: float = 7.) -> np.ndarray:
    """縁の点の値を、色の近いとなりへ広げる。色の段の所では止まる"""
    h, w = much.shape
    H, W = h // k, w // k

    def small(a):
        return cv2.resize(np.float32(a)[:H * k, :W * k], (W, H), interpolation=cv2.INTER_AREA)
    d = small(much)
    v = small(much * value) / np.maximum(d, 1e-9)
    c, at, r, co, q = small(rgb), np.arange(H * W).reshape(H, W), [], [], []
    for p, o in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        a = np.float64(np.exp(-np.sqrt(((c[p] - c[o]) ** 2).sum(2)) / tight) + 1e-3).ravel()
        i, j = at[p].ravel(), at[o].ravel()
        r, co, q = r + [i, j, i, j], co + [j, i, i, j], q + [-a, -a, a, a]
    d = np.float64(d).ravel() * .012 + 1e-6
    M = coo_matrix((np.concatenate(q), (np.concatenate(r), np.concatenate(co))), (H * W, H * W)).tocsr()
    M.setdiag(M.diagonal() + d)
    b = d * np.float64(v).ravel()
    x, _ = cg(M, b, x0=np.full(H * W, b.sum() / d.sum()), rtol=1e-4, maxiter=600)
    return cv2.resize(np.float32(x.reshape(H, W)), (w, h), interpolation=cv2.INTER_LINEAR)


def blurmap(rgb: np.ndarray, out: np.ndarray, sure: np.ndarray, p: float = 1.5) -> np.ndarray:
    """場所ごとのぼけの幅（px）。out・sure：縁の点ごとの幅と、確かさ（widths）。同じ所の中では、鋭い縁・はっきりした縁の方を信じる
    （やわらかい塗りを、ぼけと間違えないため）"""
    if not sure.any():
        return np.full(sure.shape, SHARP, np.float32)
    m = spread(rgb, np.maximum(out, SHARP) ** -p, np.where(sure > 0, np.minimum(sure * sure / 40, 60), 0))
    return np.maximum(m, 1e-4) ** (-1 / p)


def find(rgb: np.ndarray, blur: float = 0., noise: float = 1.) -> tuple[np.ndarray, np.ndarray]:
    """(ぼけた背景か 0〜1, そこのぼけの幅 px)。blur：絵ぜんたいのぼけ"""
    if min(rgb.shape[:2]) < 32:
        return np.zeros(rgb.shape[:2], np.float32), np.ones(rgb.shape[:2], np.float32)
    out, sure = widths(np.float32(rgb) @ LUMA, noise)
    m = soft(blurmap(rgb, out, sure), 2.)
    L = np.log(np.maximum(m, .5))

    def left(m):
        """絵ぜんたいのぼけを引いた残り"""
        return np.sqrt(np.maximum(m * m - (WHOLE * blur) ** 2, 0))
    w = np.float32(np.clip(np.log(np.maximum(left(m), .5) / SOFT[0]) / np.log(SOFT[1] / SOFT[0]), 0, 1))
    w = w * w * (3 - 2 * w)
    _, lab, st, _ = cv2.connectedComponentsWithStats(np.uint8(w > .5))
    w = w * cv2.dilate(np.uint8((st[:, 4] >= ISLAND)[lab] & (lab > 0)), np.ones((9, 9), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(np.uint8(w <= .5))
    w = np.where((lab > 0) & (st[:, 4] < HOLE)[lab], 1, w).astype(np.float32)
    far, wide = np.clip((w - .5) / .35, 0, 1), np.exp(soft(w * L, EVEN) / np.maximum(soft(w, EVEN), 1e-3))
    if not (far > .5).any():
        return far, wide
    near = np.clip(2 * BEYOND - cv2.distanceTransform(np.uint8(far <= .5), cv2.DIST_L2, 5) * 2 / wide, 0, 1)     # ぼけた縁の向こう側（平らな壁など）にも、にじんだ色がある
    keen = cv2.dilate(np.uint8((sure > CLEAR) & (left(out) < SOFT[0])), np.ones((AWAY, AWAY), np.uint8)) > 0       # はっきりした縁（人物の輪郭）には、近づかない
    _, lab = cv2.connectedComponents(np.uint8((far > .5) | ((near > 0) & ~keen)))
    return np.maximum(far, soft(np.float32(near * (np.isin(lab, np.unique(lab[far > .5])) & (lab > 0))), 1.)), wide


def _filled(a, on):
    """on でない所を、まわりの on の所の色で、なだらかに埋める"""
    w = np.float32(on)
    P = [(np.float32(a) * w[..., None], w)]
    while min(P[-1][1].shape) > 4:
        P.append(tuple(cv2.resize(q, ((q.shape[1] + 1) // 2, (q.shape[0] + 1) // 2), interpolation=cv2.INTER_AREA) for q in P[-1]))
    c = P[-1][0] / np.maximum(P[-1][1], 1e-3)[..., None]
    for v, q in P[-2::-1]:
        u, t = cv2.resize(c, q.shape[::-1], interpolation=cv2.INTER_LINEAR), np.clip(q, 0, 1)[..., None]
        c = np.where(q[..., None] > 1e-3, v / np.maximum(q, 1e-3)[..., None] * t + u * (1 - t), u)
    return c


def _clean(g, wide, noise, need, threads):
    """ぼけの幅が wide px の絵 g を直して、need 倍の NEAR 以上の細かさで描いた物（uint8）"""
    n, e = wide / LEFT, EDGE
    f = np.float32(_less(np.float32(g), n))
    h, w = f.shape[:2]
    dirt, out = Dirt(LEFT * MUCH, max(noise / n, 1.5), LEFT * MUCH, 0., 0., fine=.5), np.empty((4 * h, 4 * w, 3), np.uint8)

    def draw(at):
        t, b, l, r = at                                          # noqa: E741
        p = _piece(f, *at)
        X = np.clip(cv2.resize(solve(p, dirt), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 0, 255)
        out[4 * t:4 * b, 4 * l:4 * r] = np.uint8(np.rint(stand(X, p, dirt)[4 * e:-4 * e, 4 * e:-4 * e]))
    _each(draw, h, w, threads)
    while out.shape[1] < g.shape[1] * need * NEAR:
        out = _more(out, threads)
    return out


def mend(out: np.ndarray, f: np.ndarray, far: np.ndarray, wide: np.ndarray, noise: float = 0., threads: int | None = None) -> np.ndarray:
    """f を何倍かに描いた絵 out（uint8。書き換える）の、ぼけた所（find の far・wide）を、直した絵に入れ替える"""
    L, k = np.log(wide), out.shape[1] // f.shape[1]
    use = [q for q in LEVELS if ((np.abs(L - np.log(q)) < .2) & (far > .5)).mean() > .01]
    if not use:
        return out
    V, g, had = np.log(use), _filled(f, far > 0), 1 - far
    for i, q in enumerate(use):                                                   # 幅の段ごとに直して、間はなだらかに混ぜる
        t = far * np.float32(np.interp(np.clip(L, V[0], V[-1]), V, np.eye(len(V))[i]))
        had = had + t
        row, col = np.flatnonzero(t.max(1) > 0), np.flatnonzero(t.max(0) > 0)
        if not len(row):
            continue
        y0, y1, x0, x1 = row[0], row[-1] + 1, col[0], col[-1] + 1
        e = int(4 * q) + 8
        a, b, c, d = max(y0 - e, 0), min(y1 + e, len(far)), max(x0 - e, 0), min(x1 + e, far.shape[1])
        Y = _clean(g[a:b, c:d], q, noise, k, threads)
        Y = cv2.resize(Y, ((d - c) * k, (b - a) * k), interpolation=cv2.INTER_AREA if Y.shape[1] >= (d - c) * k else cv2.INTER_CUBIC)
        t = cv2.resize((t / np.maximum(had, 1e-6))[a:b, c:d], (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR)
        for r in range(0, len(Y), 256):
            here, w = out[a * k + r:min(a * k + r + 256, b * k), c * k:d * k], t[r:r + 256, :, None]
            here[:] = np.uint8(np.rint(here + (np.float32(Y[r:r + 256]) - here) * w))
    return out
