"""「最初からぼけている背景」を直す試作（作りかけ）。まだどの命令からも使っていない。

    python bench/trial_haikei.py 絵.png 出力.png [倍率]          縦横 2 倍の絵を書く（出力_地図.png に、ぼけていると見た所）

  1. ぼけの地図   縁の 1 点ごとに、2 つの細かさで見た傾きの比から、ぼけの幅を読み、同じ物の中へ広げる（widths・spread）
  2. 分ける       はっきりした所（キャラ）と、ぼけた所（背景）。小さな島（やわらかい影など）は、ぼけと見ない（split）
  3. キャラ       いつもの kirei のまま。線は足さない
  4. 背景         キャラを抜いて、まわりの色で埋めた絵にし、ぼけが 0.8 px になるまで縮めてから、ぼけを控えめに取り、境を立てて（crisp）、
                  もとの大きさへ戻す（clean）。縮めずに境を立てると、途中の色が帯になって残る。線は足さない
ぼけの幅を読み違えると、白と黒の輪が出る。迷ったら小さい方に読む（blurmap は、鋭い縁の方を信じる）。
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from trial_kukkiri import crisp, miss                        # noqa: E402

from zrebytescale import clear as C                          # noqa: E402
from zrebytescale import kirei as K                          # noqa: E402

PAIRS = (.6, 1.2), (1.2, 2.4), (2.4, 4.8), (4., 8.)          # px：傾きを見る 2 つの細かさ
LEFT, MUCH = .8, .8                                          # px：縮めた後に残すぼけ。読んだぼけの、何割を取るか
LEVELS = 1.2, 1.7, 2.4, 3.4, 4.8, 6.8                        # px：直すぼけの幅の段
SOFT = 1.05, 1.45                                            # px：この範囲で、はっきり → ぼけ と見なす
ISLAND, HOLE = 2500, 400                                     # px²：これより小さい、ぼけた島・はっきりした島は、まわりに合わせる


def blur(a, s):
    return cv2.GaussianBlur(np.float32(a), (0, 0), s)


def slope(y, s):
    b = blur(y, s)
    return cv2.Sobel(b, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(b, cv2.CV_32F, 0, 1) / 8


def widths(rgb, noise=1.):
    """縁の点ごとの (ぼけの幅 px, 確かさ)。縁でない所は、確かさ 0"""
    y = np.float32(rgb) @ C.LUMA
    h, w = y.shape
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    out, sure = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for a, b in PAIRS:
        (ax, ay), (bx, by) = slope(y, a), slope(y, b)
        A, B = np.hypot(ax, ay), np.hypot(bx, by)
        n = np.maximum(B, 1e-6)

        def along(t):
            return cv2.remap(B, X + t * bx / n, Y + t * by / n, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        at = (B >= along(1.)) & (B > along(-1.)) & (B > noise * .9 / b) & (A > 0)                 # 傾きの向きに見て、いちばん急な所
        R = np.clip(A / n, 1.0005, None)
        s = np.sqrt(np.maximum((b * b - R * R * a * a) / (R * R - 1), 0))                         # 段差をぼかした物なら、傾きの比は、ぼけの幅だけで決まる
        new = at & (s < 1.6 * b) & ((s > .45 * b) | (a == PAIRS[0][0])) & (sure == 0)
        out[new], sure[new] = s[new], B[new] * np.sqrt(np.maximum(s[new], b) ** 2 + b * b)
    return out, sure


def spread(rgb, value, much, k=4, tight=7.):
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


def blurmap(rgb, p=1.5):
    """場所ごとのぼけの幅（px）。同じ所の中では、鋭い縁・はっきりした縁の方を信じる（やわらかい塗りを、ぼけと間違えないため）"""
    out, sure = widths(rgb)
    m = spread(rgb, np.maximum(out, .45) ** -p, np.where(sure > 0, np.minimum(sure * sure / 40, 60), 0))
    return np.maximum(m, 1e-4) ** (-1 / p)


def split(m, wide=24):
    """(ぼけた所か 0〜1, ならしたぼけの幅)。ぼけの幅は奥行きで決まるので、ぼけた所の中では、ゆっくりしか変わらない"""
    L = np.log(np.maximum(m, .5))
    w = np.float32(np.clip((L - np.log(SOFT[0])) / np.log(SOFT[1] / SOFT[0]), 0, 1))
    w = w * w * (3 - 2 * w)
    _, lab, st, _ = cv2.connectedComponentsWithStats(np.uint8(w > .5))
    w = w * cv2.dilate(np.uint8((st[:, 4] >= ISLAND)[lab] & (lab > 0)), np.ones((9, 9), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(np.uint8(w <= .5))
    w = np.where((lab > 0) & (st[:, 4] < HOLE)[lab], 1, w).astype(np.float32)
    return np.clip((w - .5) / .35, 0, 1), np.exp(blur(w * L, wide) / np.maximum(blur(w, wide), 1e-3))


def fill(a, on):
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


def clean(g, wide, k):
    """ぼけの幅が wide px の絵 g を、直して k 倍に"""
    h, w = g.shape[:2]
    n, e = wide / LEFT, 16
    f = np.float32(K._less(np.float32(g), n))
    d = C.Dirt(LEFT * MUCH, 1.5, LEFT * MUCH, 0., 0., fine=.5)
    X = C.solve(np.pad(f, ((e, e), (e, e), (0, 0)), "reflect"), d)[2 * e:-2 * e, 2 * e:-2 * e]
    X = np.clip(cv2.resize(X, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 0, 255)
    H = crisp(X, 4)
    H = np.clip(crisp(np.float32(X + .7 * cv2.resize(miss(H, f, d), H.shape[1::-1], interpolation=cv2.INTER_CUBIC)), 3), 0, 255)
    Y = np.uint8(np.rint(H))
    while Y.shape[1] < w * k * .99:
        Y = K._more(Y, 1)
    return np.float32(cv2.resize(Y, (w * k, h * k), interpolation=cv2.INTER_AREA))


def haikei(rgb, k=2):
    """RGB（uint8）→ (k 倍の絵, ぼけた所のぼけの幅。はっきりした所は 0)"""
    h, w = rgb.shape[:2]
    far, M = split(blur(blurmap(rgb), 2.))
    base = np.float32(K.enlarge(np.dstack([rgb, np.full((h, w), 255, np.uint8)]), (w * k, h * k))[0][..., :3])
    L = np.log(M)
    use = [q for q in LEVELS if ((np.abs(L - np.log(q)) < .2) & (far > .5)).mean() > .01]
    if not use:
        return base, np.zeros((h, w), np.float32)
    V, g, back = np.log(use), fill(rgb, far > 0), np.zeros_like(base)
    for j, q in enumerate(use):
        t = np.float32(np.interp(np.clip(L, V[0], V[-1]), V, np.eye(len(V))[j]))
        back += clean(g, q, k) * cv2.resize(t, (w * k, h * k), interpolation=cv2.INTER_LINEAR)[..., None]
    t = cv2.resize(far, (w * k, h * k), interpolation=cv2.INTER_LINEAR)[..., None]
    return base * (1 - t) + back * t, np.where(far > .5, M, 0)


if __name__ == "__main__":
    src, dst, t0 = Path(sys.argv[1]), Path(sys.argv[2]), time.time()
    out, where = haikei(np.asarray(Image.open(src).convert("RGB")), int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    Image.fromarray(np.uint8(np.clip(np.rint(out), 0, 255))).save(dst)
    Image.fromarray(np.uint8(np.clip(where * 40, 0, 255))).save(dst.with_name(dst.stem + "_地図.png"))
    print(f"{dst} {out.shape[1]}×{out.shape[0]} px　ぼけた所 {(where > 0).mean():.0%}　{time.time() - t0:.1f} 秒")
