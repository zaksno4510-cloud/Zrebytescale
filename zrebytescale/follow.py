"""同じ画素をたどる（連番）：基準のコマの画素が、いまのコマのどこにあるかを、絵だけから読んで、いつも同じ絵から取る。

切り抜きを動かしたカット・パン・回り・ズームでは、どのコマにも同じ絵が写っている。1 コマずつ描くと、画素の区切りをまたぐたびに少しずつ違う絵に
なるので、基準のコマの画素に番号（基準の絵での場所。小数まで）を付け、同じ番号の画素は、基準のコマを描いた絵から取る。
  1. たどる    となりのコマとの動きをつないで、おおよその場所を知る
  2. 分ける    同じ動き（ずれ・回り・大きさ・傾き）をする物ごとに分ける。人物と背景のように、別々に動いてよい
  3. 詰める    物ごとに、基準のコマと直に重ねて、1/50 画素ほどまで詰める（直に重ねるので、コマが進んでも、ずれが積もらない）。
               髪のゆれのような曲がる動きは、なだらかなたわみを足して追う
  4. 確かめる  重ねて同じに見える所だけを使う。描き直された線・開いた口・隠れていた所は、使わない（呼ぶ側の、ふつうの直し方のまま）
基準に無い物が増えたら、見せた絵を、新しい基準に加える。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .clear import LUMA

BODIES = 4               # 別々に動く物の、いちばん多い数
HOLD = 2                 # 基準のコマの、いちばん多い数
STRONG = 5.              # 0〜255：明るさの傾きがこれより大きい画素を、手がかりにする
MANY = 16000             # 手がかりの、いちばん多い数
LEAST = 80               # 手がかりがこれより少ない物は、動きを決めない
SURE = 600               # 手がかりがこれより多い物は、偶然に合っただけとはみなさない
NEW = .2                 # 手がかりのうち、どの基準とも合わない物がこの割合を超えたら、基準を加える
GROWN = 1.15             # 基準より、これより大きく・小さく写った物には、使わない
SPAN = 9.                # px：たわみを読む広さ（ガウスの σ）
LEND = .8                # px：たわみの、いちばん大きい量。これに届くほど曲げないと合わない所は、別に動く物
RICHER = 1.08            # 回り・大きさ・傾きまで入れた動きは、ずれだけの動きの、この倍の点に合う時だけ使う
WORTH = .25              # たわみを入れて、輪郭の差（二乗）がこの割合より減る所だけ、たわみを使う
SHARE = .75              # 基準の絵を使う割合。残りは、前後のコマと平均した絵（1 コマ分の描きぐせが、ずっと残らないように）
DULL = .9, .97           # いまのコマが、基準よりこれだけぼけていたら、基準の絵だけを使う（この間は、なだらかに）
LONG = 12                # 基準の絵に平均する枚数の、重みの上限
CRISP = 1.12             # 基準より、輪郭がこの倍はっきりしているコマが来たら、そちらを基準にする


@dataclass
class Base:
    """基準のコマ"""
    soft: np.ndarray                     # float32 (h, w, 3 か 4)
    big: np.ndarray                      # float32 (H, W, 4)：見せた絵（混ぜる時の形）
    light: np.ndarray
    slope: tuple
    ways: list = field(default_factory=list)              # 物ごとの、いまのコマの px → 基準の px（2×3）
    whose: np.ndarray | None = None                       # int8 (h, w)：いまのコマの画素が、どの物か（-1：どれでもない）
    idle: int = 0
    seen: int = 2                                         # big に平均した枚数（はじめの絵は、もう前後のコマとつないである）


@dataclass
class Same:
    """いまのコマの、基準と同じ所"""
    base: Base
    way: np.ndarray
    good: np.ndarray                     # float32 (h, w)：使ってよい度合い 0〜1
    bend: np.ndarray                     # float32 (h, w, 2)：way からの、なだらかなたわみ（基準の px）
    crisp: float = 1.                    # いまのコマの輪郭は、基準の何倍はっきりしているか

    def at(self) -> np.ndarray:
        """いまのコマの px が、基準のどこにあるか"""
        h, w = self.good.shape
        return _field(self.way, w, h) + self.bend


def _slopes(y: np.ndarray) -> tuple:
    return cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=1 / 8)


def _light(soft: np.ndarray) -> np.ndarray:
    y = soft[..., :3] @ LUMA
    return np.float32(y + 128 - soft[..., 3] * (128 / 255) if soft.shape[2] == 4 else y)


def _put(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ M[:, :2].T + M[:, 2]


def _affine(p: np.ndarray, q: np.ndarray, w: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    """重みつきで、p → q の 2×3"""
    A = np.column_stack([(p - c) / r, np.ones(len(p))])
    X = np.linalg.lstsq((A * w[:, None]).T @ A + 1e-9 * np.eye(3), (A * w[:, None]).T @ q, rcond=None)[0].T
    return np.column_stack([X[:, :2] / r, X[:, 2] - X[:, :2] @ c / r])


def _shared(p: np.ndarray, q: np.ndarray, r: np.random.Generator, near: float = .6) -> tuple[np.ndarray, np.ndarray] | None:
    """いちばん多くの点に合う動き：(2×3, 合う点)。近い所の点どうしから決めて、試す"""
    n, best = len(p), None
    some = np.arange(n) if n <= 3000 else np.sort(r.choice(n, 3000, False))
    for t in range(48):
        a = p[r.integers(n)]
        d = np.abs(p - a).max(1)
        reach = (24., 60., 1e9)[t % 3]
        i = np.flatnonzero(d < reach)
        if len(i) < 12:
            continue
        i = i[r.integers(0, len(i), 40)]
        v = np.median(q[i] - p[i], 0)                                    # まず、ずれだけの当てはめ。点が広ければ、傾きまで
        ok = np.abs(q[i] - p[i] - v).max(1) < 2 + .06 * min(reach, 200.)
        tries = [(1., np.column_stack([np.eye(2), v]))]
        if ok.sum() >= 8 and np.ptp(p[i][ok], 0).min() >= 4:
            tries.append((RICHER, _affine(p[i][ok], q[i][ok], np.ones(ok.sum()), a, 20.)))
        for cost, M in tries:
            if abs(np.linalg.det(M[:, :2]) - 1) > .5:
                continue
            fit = float((np.abs(_put(M, p[some]) - q[some]).max(1) < near).sum()) / cost
            if best is None or fit > best[0]:
                best = fit, M
    if best is None:
        return None
    M = best[1]
    for _ in range(4):
        ok = np.abs(_put(M, p) - q).max(1) < near
        if ok.sum() < 12:
            return None
        if np.allclose(M[:, :2], np.eye(2), atol=1e-9):
            M = np.column_stack([np.eye(2), np.median(q[ok] - p[ok], 0)])
        else:
            M = _affine(p[ok], q[ok], np.ones(ok.sum()), p[ok].mean(0), max(float(p[ok].std()), 1.))
    return M, np.abs(_put(M, p) - q).max(1) < near


def _field(M: np.ndarray, w: int, h: int) -> np.ndarray:
    y, x = np.mgrid[:h, :w].astype(np.float32)
    M = np.float32(M)
    return np.dstack([M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]])


def _bent(M: np.ndarray, light: np.ndarray, base: Base, noise: float) -> np.ndarray:
    """まっすぐな動き M では残る、なだらかなたわみ（髪のゆれ・腕の曲がり）。まわり SPAN の中で、いちばん合うずれ。手がかりの弱い所は、0 に近づく"""
    h, w = light.shape
    at, out = _field(M, w, h), np.zeros((h, w, 2), np.float32)
    first = None
    mean = lambda a: cv2.GaussianBlur(a, (0, 0), SPAN, borderType=cv2.BORDER_REPLICATE)          # noqa: E731
    for turn in range(3):
        q = at + out
        take = lambda a: cv2.remap(a, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)            # noqa: E731, B023
        e, gx, gy = take(base.light) - light, take(base.slope[0]), take(base.slope[1])
        s = 3 * max(noise, 2.) + LEND * np.hypot(gx, gy)                 # LEND px までのずれは、別の物とはみなさない
        u = np.clip(1 - (e / s) ** 2, 0, None) ** 2
        if turn == 0:
            first = np.minimum(np.abs(e), s)
        pull = max(noise, 2.) ** 2 / (4 * np.pi * SPAN ** 2 * .3 ** 2)
        a, b, c = mean(u * gx * gx) + pull, mean(u * gx * gy), mean(u * gy * gy) + pull
        f, g = mean(u * gx * e) + pull * out[..., 0], mean(u * gy * e) + pull * out[..., 1]
        z = a * c - b * b
        out -= np.dstack([(c * f - b * g) / z, (a * g - b * f) / z])
        out = np.clip(out, -LEND, LEND)
    q = at + out
    e = cv2.remap(base.light, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - light
    g = np.hypot(*_slopes(light)) > STRONG                               # 物が曲がったのでなければ、輪郭の差はほとんど減らない。その時のたわみは、雑音の読み違い
    was, now = (cv2.GaussianBlur(np.float32(a * g), (0, 0), 2 * SPAN) for a in (first ** 2, np.minimum(np.abs(e), s) ** 2))
    much = np.clip((1 - now / np.maximum(was, 1e-3) - WORTH) / WORTH, 0, 1)
    return out * cv2.GaussianBlur(np.float32(much), (0, 0), SPAN)[..., None]


def _sample(a: np.ndarray, p: np.ndarray) -> np.ndarray:
    n = -len(p) % 256
    q = np.float32(np.vstack([p, np.zeros((n, 2))])).reshape(-1, 256, 2)
    return cv2.remap(a, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:len(p)]


def _exact(M: np.ndarray, p: np.ndarray, y: np.ndarray, base: Base, noise: float) -> np.ndarray:
    """明るさそのものを重ねて、動きを詰める。y：いまのコマの、p での明るさ。合わない点（ほかの物・描き直した所）は、数えない。
    ずれだけで足りる物は、ずれだけ。回り・大きさ・傾きは、合う点がはっきり増える時だけ足す（小さな物に、ありえない動きを当てはめない）"""
    c, r = p.mean(0), max(float(p.std()), 1.)
    h, w = base.light.shape

    def fits(M, whole):
        A = np.column_stack([(p - c) / r, np.ones(len(p))])[:, slice(None) if whole else [2]]
        for turn in range(14):
            q = _put(M, p)
            inside = (q > 0).all(1) & (q[:, 0] < w - 1) & (q[:, 1] < h - 1)
            e = (_sample(base.light, q) - y) * inside
            s = max(1.5 * float(np.median(np.abs(e[inside]))) if inside.any() else 0., noise, 1.) * (4 if turn > 3 else 8)
            u = np.clip(1 - (e / s) ** 2, 0, None) ** 2 * inside
            gx, gy = (_sample(g, q) for g in base.slope)
            J = np.hstack([A * gx[:, None], A * gy[:, None]])
            H = (J * u[:, None]).T @ J
            D = np.linalg.solve(H + np.eye(len(H)) * (1e-6 * np.trace(H) + 1e-9), -(J * u[:, None]).T @ e).reshape(2, -1)
            if not whole:
                D = np.column_stack([np.zeros((2, 2)), D])
            M = M + np.column_stack([D[:, :2] / r, D[:, 2] - D[:, :2] @ c / r])
            if np.abs(D).max() < 2e-3:
                break
        q = _put(M, p)
        g = np.hypot(*(_sample(g, q) for g in base.slope))
        e = np.abs(_sample(base.light, q) - y)
        return M, float((e < max(noise, 2.) + .1 * g).sum())             # 輪郭のずれが .1 px より小さい点の数
    plain = fits(np.column_stack([np.eye(2), (_put(M, p) - p).mean(0) if len(p) else M[:, 2]]), False)
    rich = fits(M, True)
    return rich[0] if rich[1] > RICHER * plain[1] else plain[0]


class Follow:
    """1 本の連番を、初めから順に。match：重ねた差から、使ってよい度合いを出す関数（film の、前後のコマと重ねる時と同じ物差し）"""

    def __init__(self, match):
        self.match, self.bases, self.cut = match, [], None

    def seek(self, d, cut: int, back: np.ndarray | None) -> list[Same]:
        """コマ d の、基準と同じ所。back：d の px が、前のコマではどこにあったか（ずれ）。カットの初めは None"""
        if cut != self.cut or back is None:
            self.bases, self.cut = [], cut
        light = _light(d.soft)
        gx, gy = _slopes(light)
        steep = np.hypot(gx, gy)
        self.now = light, (gx, gy), steep > STRONG
        self.found, self.lost = np.zeros(light.shape, np.float32), 1.
        y, x = np.nonzero(self.now[2])
        if len(x) < LEAST:
            self.lost = 0.
            return []
        keep = np.arange(0, len(x), max(1, len(x) // MANY))
        p = np.float64(np.column_stack([x, y])[keep])
        out = []
        for b in self.bases:
            out += self._one(d, b, light, p, back)
            b.idle = 0 if b.ways else b.idle + 1
        self.bases = [b for b in self.bases if b.idle < 3]
        # どの画素も、いちばん合う 1 つから
        if len(out) > 1:
            top = np.stack([s.good for s in out])
            sure = top > .8                                              # はっきり合うなら、いつも古い方の基準から（コマごとに取る絵が替わると、ちらつく）
            first = np.where(sure.any(0), sure.argmax(0), top.argmax(0))
            for i, s in enumerate(out):
                s.good = s.good * (first == i)
        for s in out:
            self.found = np.maximum(self.found, s.good)
        self.lost = 1 - float(self.found[self.now[2]].mean())
        out = [s for s in out if s.good.any()]
        for s in out:
            on, at = self.now[2] & (s.good > .9), s.at()
            if on.sum() >= LEAST:
                was = np.hypot(*(cv2.remap(g, at[..., 0], at[..., 1], cv2.INTER_CUBIC) for g in s.base.slope))
                s.crisp = float(np.sqrt((steep[on] ** 2).mean() / max(float((was[on] ** 2).mean()), 1e-6)))
        return out

    def _one(self, d, b: Base, light, p, back) -> list[Same]:
        h, w = light.shape
        old = p + np.column_stack([_sample(back[..., i], p) for i in (0, 1)])
        o = np.clip(np.rint(old).astype(int), 0, (w - 1, h - 1))
        who = b.whose[o[:, 1], o[:, 0]]
        to = np.zeros_like(p)
        for n, M in enumerate(b.ways):
            to[who == n] = _put(M, old[who == n])
        left, ways, out, r = np.flatnonzero(who >= 0), [], [], np.random.default_rng(7)
        y = _sample(light, p)
        errs = []
        first = sorted(range(len(b.ways)), key=lambda n: -int((who == n).sum()))      # 前のコマで追えていた物から。それから、残りの中の新しい物
        for n in [*first, *[None] * BODIES]:
            if len(left) < LEAST or len(ways) >= BODIES:
                break
            some = np.arange(len(left)) if n is None else np.flatnonzero(who[left] == n)
            got = _shared(p[left[some]], to[left[some]], r) if len(some) >= LEAST else None
            if got is None or got[1].sum() < LEAST:
                if n is None:
                    break
                continue
            mark = np.zeros(len(left), bool)
            mark[some] = got[1]
            got = got[0], mark
            M = _exact(got[0], p[left][got[1]], y[left][got[1]], b, d.noise)
            grown = np.sqrt(abs(np.linalg.det(M[:, :2])))
            mine = got[1]
            if 1 / GROWN < grown < GROWN:
                bend = _bent(M, light, b, d.noise)
                at = _field(M, w, h) + bend
                u, v = at[..., 0], at[..., 1]
                off = cv2.remap(b.soft, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(d.soft.shape) - d.soft
                good = self.match(d, off, (np.abs(bend).max(2) < .7 * LEND) & (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1))
                sees = good[np.int32(p[left][:, 1]), np.int32(p[left][:, 0])] > .5
                share = float(sees[got[1]].mean())                       # 人物の外の輪郭は、後ろが変わると合わないので、手がかりの多い物は半分に届かなくてよい
                if sees.sum() >= LEAST and share > (.3 if got[1].sum() > SURE else .5):
                    ways.append(M)
                    errs.append(cv2.blur(np.minimum(np.abs(off).max(2), 40), (9, 9)) + 40 * (good < .5))
                    out.append(Same(b, M, good, bend))
                mine = mine | sees
            left = left[~mine]
        if ways:
            e = np.stack(errs)
            whose = np.int8(e.argmin(0))
            for i, s in enumerate(out):                                  # 二つの物のどちらとも見える所（無地など）は、まわりのよく合う方
                s.good = s.good * (whose == i)
            whose[e.min(0) > 40] = -1
            # どれでもない所も、次のコマで見つけ直せるよう、近くの物のつもりで追う
            if (whose < 0).any() and (whose >= 0).any():
                _, lab = cv2.distanceTransformWithLabels(np.uint8(whose < 0), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                known = np.zeros(lab.max() + 1, np.int8)
                known[lab[whose >= 0]] = whose[whose >= 0]
                whose = known[lab]
            b.ways, b.whose = ways, whose
        else:
            b.ways = []
        return out

    def keep(self, d, laid: np.ndarray, same: list[Same]) -> None:
        """見せた絵 laid を、要れば、新しい基準にする"""
        light, slope, strong = self.now
        if not strong.any():
            return
        most = max(same, key=lambda s: float(s.good.sum()), default=None)
        crisper = most is not None and most.crisp > CRISP
        if self.lost > NEW or crisper:
            b = Base(d.soft, np.float32(laid), light, slope, [np.eye(2, 3)], np.zeros(light.shape, np.int8))
            self.bases = [b] if crisper else [*self.bases[-(HOLD - 1):], b]


def learn(own: np.ndarray, same: list[Same], size: tuple[int, int], rows: int = 256) -> None:
    """基準の絵に、いまのコマの絵 own の同じ所を少し足して平均する。進むほど、1 コマ分の描きぐせと雑音が減る"""
    H, W = own.shape[:2]
    k = np.float32((W / size[0], H / size[1]))
    for s in same:
        b = s.base
        if s.crisp < DULL[1] or not (s.good > .9).any():
            continue
        b.seen += s is next(q for q in same if q.base is b)
        back = cv2.invertAffineTransform(np.float64(s.way))
        for top in range(0, H, rows):
            n = min(rows, H - top)
            y, x = np.mgrid[top:top + n, :W].astype(np.float32)
            small = (np.dstack([x, y]) + .5) / k - .5
            far = lambda a, q: cv2.remap(a, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)             # noqa: E731
            at = small @ np.float32(back[:, :2]).T + np.float32(back[:, 2])
            at = (small - far(s.bend, at)) @ np.float32(back[:, :2]).T + np.float32(back[:, 2])                                   # たわみの分を戻す
            inside = (at[..., 0] > 0) & (at[..., 1] > 0) & (at[..., 0] < size[0] - 1) & (at[..., 1] < size[1] - 1)
            g = (far(s.good, at) * inside)[..., None] / min(b.seen, LONG)
            if not g.any():
                continue
            at = (at + .5) * k - .5
            v = cv2.remap(own, at[..., 0], at[..., 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            band = np.float32(b.big[top:top + n])
            b.big[top:top + n] = band + (v - band) * g


def lay(own: np.ndarray, same: list[Same], size: tuple[int, int], rows: int = 256) -> np.ndarray:
    """own（いまのコマの絵。混ぜる時の形）の、基準と同じ所を、基準の絵から取った絵。size：元の (w, h)。横長の帯に分けて進める"""
    H, W = own.shape[:2]
    k = np.float32((W / size[0], H / size[1]))
    out = own.copy()
    for top in range(0, H, rows):
        n = min(rows, H - top)
        y, x = np.mgrid[top:top + n, :W].astype(np.float32)
        small = (np.dstack([x, y]) + .5) / k - .5
        far = lambda a: cv2.remap(a, small[..., 0], small[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)         # noqa: E731, B023
        band = None
        for s in same:
            g = far(s.good)[..., None] * float(np.interp(s.crisp, DULL, (1., SHARE)))
            if not g.any():
                continue
            M = np.float32(s.way)
            at = small @ M[:, :2].T + M[:, 2] + far(s.bend)
            at = (at + .5) * k - .5
            v = cv2.remap(s.base.big, at[..., 0], at[..., 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            band = np.float32(own[top:top + n]) if band is None else band
            band += (v - band) * g
        if band is not None:
            out[top:top + n] = np.uint8(np.clip(np.rint(band), 0, 255))
    return out
