"""複数枚の重ね：同じ物を少しずつずれて写した何枚かから、1 枚には写りきらなかった細かさを取り戻す。

  1. 合わせる   どの写真が、基準の写真から何 px ずれているか（回り・大きさも）を、画素より細かく測る（measure/align.py）
  2. 分ける     ずらしても合わない所（動いた人・物）は、そこだけでもう一度合わせる。それでも合わない所（隠れた所）は、その写真のその画素だけを使わない
  3. 解く       「ずらして縮めると、どの写真にもなる」絵を探す（共役勾配法）。どの写真からも決まらない細かさは、描き直しの絵（draw）に
                寄せる。draw が無い時は、縁を残してなめらかにするだけで、何も描き足さない
  4. 任せる     重ねられる写真が無かった所は、描き直しの絵にする（draw がある時だけ）

効くのは、写真どうしのずれに小数の部分がある時。止まった絵では、ノイズが減るだけで細かさは増えない。
考え方の元：Irani & Peleg 1991（差し戻し）、Farsiu ほか 2004（合わない所に引っ張られない重ね）。式から書いた物で、他のコードは使っていない。
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .bend import Bend
from .measure import align as AL
from .shift import slide

LUMA = np.float32((.299, .587, .114))
TURN = .02          # px：四隅での、回り・大きさの分の動きがこれより小さければ、ずれだけとみなす
LOOSE = .5          # 一回目に「合わない」と言う前に許す、まわりの明暗の幅に対する割合（粗い画素では、ずらしただけでも縁の値は変わる）
TIGHT = .12         # 二回目（重ねた絵で言い当てた後）の、その割合
SMOOTH = 1.         # なめらかさの重み（雑音の分散 ÷ 枚数 に掛ける）
TRUST = .25         # 描き直しの絵の、まわりの明暗の幅に対する外れの見込み
EVEN = 1.5          # 描き直しの絵の、平らな所での外れの見込み（0〜255）
GAIN = .8            # 場所ごとに違う動きの道（視差）を使うのは、写真の食い違いがこの割合より小さくなる時だけ（視差の無い連番は .82 以上、有る連番は .76 以下だった）
PATCH = 16           # px：雑音を読む区画
MOVERS = 2          # 動いた物を、何組まで分けて合わせるか
LEFT = .6           # 重ねた後の残りのうち、雑音とみなす割合（残りには、k 倍の絵でも表せない細かさも入っている）
PART = .004         # 合わない所が、絵のこの割合より狭ければ、もう一度は合わせない
SPREAD = .15        # 写真のずれの小数の部分が、これだけ散らばっていれば、細かさは写真だけでほぼ決まる
SOFT = 2.           # これより小さい明暗の差は、縁とみなさない（0〜255）


@dataclass
class Stacked:
    picture: np.ndarray                         # (h*k, w*k, 色) float32、0〜255 の外もありうる
    used: np.ndarray                            # (h, w) 画素ごとの、使えた写真の数（基準も入れて）
    noise: float                                # 1 枚の雑音（0〜255）
    places: list = field(default_factory=list)  # 写真ごとの、ずれ・誤差・使ったか
    apart: float = 0.                           # 0〜1：写真どうしのずれの小数の部分が、どれだけ散らばっているか（0：止まった絵）


def _grey(a: np.ndarray) -> np.ndarray:
    return a @ LUMA[:a.shape[2]] if a.shape[2] == 3 else a.mean(2)


def noise_of(a: np.ndarray) -> float:
    """1 枚の絵の雑音の大きさ（0〜255。ふつうの雑音 σ の 1.3 倍ほどに出る）。となりと打ち消し合う差（まっすぐな変化には 0 になる形）を読む。
    絵ぜんたいの小さい方の半分から読んだ値と、いちばん平らな区画から読んだ値の、小さい方。瓦や葉で埋まった絵の細かさを、雑音と間違えないため。"""
    k = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6
    a = np.float32(a).reshape(a.shape[0], a.shape[1], -1)
    d = np.abs(cv2.filter2D(a, cv2.CV_32F, k).reshape(a.shape)[1:-1, 1:-1]).max(2)
    if not d.size:
        return 0.
    whole = float(np.median(d[d <= np.quantile(d, .5)]) / .40)
    h, w = d.shape[0] // PATCH * PATCH, d.shape[1] // PATCH * PATCH
    if h * w < 40 * PATCH ** 2:
        return whole

    def cut(x):
        return x[:h, :w].reshape(h // PATCH, PATCH, w // PATCH, PATCH).swapaxes(1, 2).reshape(-1, PATCH ** 2)
    inner = a[1:-1, 1:-1]
    seen = cut((inner.min(2) > 8) & (inner.max(2) < 247)).mean(1) > .9        # 真っ白・真っ黒の所は、雑音が切れているので読まない
    parts = cut(d)[seen] if seen.sum() >= 20 else cut(d)
    return min(whole, float(np.quantile(np.quantile(parts, .25, axis=1), .05)) / .40 * .65)


class _Road:
    """基準の絵（k 倍）→ 一枚の写真。と、その逆向き。"""

    def __init__(self, M: np.ndarray, size: tuple, k: int):
        h, w = size
        self.k, self.size = k, size
        inv = np.linalg.inv(np.vstack([M[:2], [0, 0, 1]]))[:2]          # 基準の場所 → 写真の場所
        self.photo = inv
        far = np.float64([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]])
        move = far @ inv.T - far[:, :2]
        self.shift = move.mean(0)
        self.plain = float(np.abs(move - self.shift).max()) < TURN
        if not self.plain:                                               # 画素の真ん中どうしを合わせて、k 倍の絵の上の動きに直す
            c = (k - 1) / 2
            up = np.float64([[k, 0, c], [0, k, c], [0, 0, 1]])
            self.there = (up @ np.vstack([inv, [0, 0, 1]]) @ np.linalg.inv(up))[:2]

    def go(self, big: np.ndarray, back: bool = False) -> np.ndarray:
        if self.plain:
            s = -self.k if back else self.k
            return slide(big, *(self.shift * s))
        how = cv2.INTER_LANCZOS4 | (cv2.WARP_INVERSE_MAP if back else 0)
        return cv2.warpAffine(big, self.there, big.shape[1::-1], flags=how, borderMode=cv2.BORDER_REFLECT_101).reshape(big.shape)

    def shoot(self, big: np.ndarray) -> np.ndarray:
        return cv2.resize(self.go(big), self.size[::-1], interpolation=cv2.INTER_AREA).reshape(*self.size, -1)

    def spread(self, small: np.ndarray) -> np.ndarray:
        return self.go(np.repeat(np.repeat(small, self.k, 0), self.k, 1), back=True)

    def inside(self) -> np.ndarray:
        """写真の画素のうち、基準の絵の中にある所（端の、折り返しで埋めた所を使わない）"""
        h, w = self.size
        one = cv2.warpAffine(np.ones((h, w), np.float32), np.float64([[1, 0, self.shift[0]], [0, 1, self.shift[1]]]), (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        see = cv2.erode(np.pad(one, 1), np.ones((5, 5)))[1:-1, 1:-1]
        return see


def _span(a: np.ndarray, n: int = 3) -> np.ndarray:
    """まわり n×n の明暗の幅（いちばん大きい色で）"""
    one = np.ones((n, n), np.uint8)
    a = cv2.GaussianBlur(a, (0, 0), .6).reshape(a.shape)
    return np.dstack([cv2.dilate(a[..., i], one) - cv2.erode(a[..., i], one) for i in range(a.shape[2])]).max(2)


def _fits(got: np.ndarray, said: np.ndarray, noise: float, share: float) -> np.ndarray:
    """写真が、言い当てた絵と合っている所（1）と、合わない所（0）"""
    off = np.abs(cv2.GaussianBlur(got - said, (0, 0), 1.).reshape(got.shape)).max(2)
    bad = np.uint8(off > 1.3 * noise + 2. + share * _span(said))
    bad = cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return np.float32(1 - cv2.dilate(bad, np.ones((5, 5), np.uint8)))


def _off(got: np.ndarray, said: np.ndarray) -> np.ndarray:
    """まわりでならした、写真と言い当てた絵の食い違い（どの動きに入るかを選ぶ時に比べる）"""
    return cv2.GaussianBlur(np.abs(got - said).max(2), (0, 0), 2.)


def _left(f: np.ndarray, road, base: np.ndarray, see: np.ndarray, noise: float) -> float:
    """重ねた絵で言い当てた後の、縁のある所での残り（雑音と、JPEG の汚れ）。平らな所だけで測ると、JPEG の絵は雑音が無いように見える"""
    said = road.shoot(base)
    r = np.sqrt(((f - said) ** 2).mean(2))[(see > .5) & (_span(said) > 4 * noise + 8)]
    return float(np.sqrt((np.minimum(r, np.quantile(r, .98)) ** 2).mean())) if r.size > 500 else 0.


def _again(ref: np.ndarray, f: np.ndarray, first, see: np.ndarray, size: tuple, k: int):
    """合わなかった所だけで、もう一度位置を合わせた道（動いた物の動き）。合わせられなければ None"""
    none = np.ones((9, 9), np.uint8)
    bad = cv2.dilate(np.uint8(see * first.inside() < .5) & np.uint8(first.inside() > 0), none)
    if bad.mean() < PART:
        return None
    there = cv2.dilate(np.uint8(cv2.resize(first.spread(np.float32(bad)[..., None]), size[::-1], interpolation=cv2.INTER_AREA) > .5), none)
    if there.all() or bad.all():
        return None
    laid = AL.align(_grey(ref), _grey(f), there == 0, bad == 0)
    if laid.how not in ("重ねた", "そのまま") or laid.M.shape != (2, 3):
        return None
    road = _Road(laid.M, size, k)
    return road if np.abs(road.shift - first.shift).max() > .1 else None


def _pull(V, q):
    """なめらかさ：となりとの差を q で重みづけて小さくする向き"""
    dx, dy = np.diff(V, axis=1, append=V[:, -1:]) * q, np.diff(V, axis=0, append=V[-1:]) * q
    out = -dx - dy
    out[:, 1:] += dx[:, :-1]
    out[1:] += dy[:-1]
    return out


def solve(frames: list, roads: list, sees: list, start: np.ndarray, noise: float, near: np.ndarray | None = None, hold: np.ndarray | None = None,
          smooth: float = SMOOTH, rounds: int = 3, turns: int = 7, n: int | None = None) -> np.ndarray:
    """start から始めて、全部の写真を説明できる絵へ。near・hold：寄せる絵と、画素ごとの寄せる強さ（1 ÷ 外れの見込みの 2 乗）。"""
    many, n = len(frames), n or len(frames)                              # n：写真の枚数（同じ写真を、動いた物の分でもう一度使う時は、道の数より少ない）
    var = max(noise, .5) ** 2 / n
    X = np.float32(start).copy()
    pool = ThreadPoolExecutor(min(many, os.cpu_count() or 1))                # 写真ごとの計算は、互いに関わらない（足す順は決まっているので、答えは同じ）

    def each(f):
        return pool.map(f, range(many))
    lam = smooth * var
    pin = None if near is None else np.float32(var * hold)[..., None]
    room = 32.                                                           # 写真の明るさの範囲を、これより外れた値にはしない
    low, high = min(float(f.min()) for f in frames) - room, max(float(f.max()) for f in frames) + room
    for _ in range(rounds):
        dx, dy = np.diff(X, axis=1, append=X[:, -1:]), np.diff(X, axis=0, append=X[-1:])
        q = lam / np.sqrt((dx ** 2 + dy ** 2).sum(2, keepdims=True) + SOFT ** 2)

        def H(V):
            out = _pull(V, q)                                            # noqa: B023
            if pin is not None:
                out += pin * V
            for part in each(lambda i: roads[i].spread(roads[i].shoot(V) * sees[i][..., None])):      # noqa: B023
                out += part / n
            return out
        r = -_pull(X, q)
        if pin is not None:
            r += pin * (near - X)
        for part in each(lambda i: roads[i].spread((frames[i] - roads[i].shoot(X)) * sees[i][..., None])):
            r += part / n
        p, rr = r.copy(), float((r * r).sum())
        best, least = X.copy(), rr
        for _ in range(turns):
            Hp = H(p)
            bend = float((p * Hp).sum())
            if bend <= 0 or rr <= 1e-9 * r.size:
                break
            a = rr / bend
            X += a * p
            r -= a * Hp
            new = float((r * r).sum())
            if new < least:
                best, least = X.copy(), new
            elif new > 25 * least:                                       # 逆向きの道は近似なので、細かい縞などで発散することがある：いちばん良かった所へ戻る
                break
            p = r + new / rr * p
            rr = new
        X = np.clip(best, low, high)
    pool.shutdown()
    return X


def _share(frames, roads, sees, mine: list, big: np.ndarray) -> None:
    """同じ写真のどの画素を、どの動きで使うか：食い違いの小さい方だけに残す"""
    if len(mine) > 1:
        off = np.stack([np.where(sees[j] > .5, _off(frames[j], roads[j].shoot(big)), np.inf) for j in mine])
        best = off.argmin(0)
        for a, j in enumerate(mine):
            sees[j] = sees[j] * np.float32(best == a)


def _apart(roads: list) -> float:
    s = np.array([r.shift for r in roads])
    return float(1 - np.abs(np.exp(2j * np.pi * s).mean(0)).max()) if len(s) > 1 else 0.


def stack(frames: list, k: int = 2, at: int = 0, draw=None, noise: float | None = None, smooth: float = SMOOTH, trust: float = TRUST, even: float = EVEN) -> Stacked:
    """frames：同じ大きさの写真（0〜255、何色でも）。at：基準にする写真の番号。draw：(h, w, 色) の絵を k 倍に描き直す関数（無ければ描き足さない）。"""
    fr = [np.float32(f).reshape(f.shape[0], f.shape[1], -1) for f in frames]
    if len({f.shape for f in fr}) != 1:
        raise ValueError("写真の大きさが揃っていません")
    ref, size = fr[at], fr[at].shape[:2]
    noise = noise_of(ref) if noise is None else float(noise)
    plain = noise
    none = np.zeros(size, bool)
    keep, roads, places = [ref], [_Road(np.eye(2, 3), size, k)], [None] * len(fr)
    places[at] = {"shift": [0., 0.], "error_px": 0., "used": True}
    for i, f in enumerate(fr):
        if i == at:
            continue
        laid = AL.align(_grey(ref), _grey(f), none, none)
        good = laid.how in ("重ねた", "そのまま") and laid.M.shape == (2, 3)
        road = _Road(laid.M, size, k)
        places[i] = {"shift": [round(float(v), 4) for v in road.shift], "error_px": round(float(laid.error), 4) if np.isfinite(laid.error) else None, "used": good}
        if good:
            keep.append(f)
            roads.append(road)
    base = cv2.resize(ref, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC).reshape(size[0] * k, size[1] * k, -1)
    inside = [r.inside() for r in roads]
    sees = [inside[0]] + [_fits(f, _Road.shoot(r, base), noise, LOOSE) * i for f, r, i in zip(keep[1:], roads[1:], inside[1:])]
    sees[0] = np.ones(size, np.float32)
    n = len(keep)
    who = list(range(n))                                                 # 写真の番号（動いた物の分は、同じ写真をもう一度、別の動きで使う）

    def part(big, share, most):
        """写真ごとに、合わない所をもう一度合わせて、画素をどの動きで使うかを分ける"""
        for i in range(1, n):
            mine = [j for j in range(len(who)) if who[j] == i]
            see = np.max([sees[j] for j in mine], axis=0)
            while len(mine) <= most:
                road = _again(ref, keep[i], roads[i], see, size, k)
                if road is None or min(np.abs(road.shift - roads[j].shift).max() for j in mine) < .1:
                    break
                fit = _fits(keep[i], road.shoot(big), noise, share) * road.inside()
                if (fit * (1 - see)).mean() < PART / 4:                  # 合わなかった所が、新しい動きでも合わない
                    break
                for row, v in ((keep, keep[i]), (roads, road), (sees, fit), (who, i)):
                    row.append(v)
                mine.append(len(keep) - 1)
                see = np.maximum(see, fit)
            if not isinstance(roads[i], Bend):                           # 視差：場所ごとに動きが違い、いくつかの動きでは足りない写真だけ、道を入れ替える
                road = Bend(_grey(ref), _grey(keep[i]), roads[i], size, k)
                here = (inside[i] > 0) & (road.inside() > 0)
                was = np.min([np.where(roads[j].inside() > 0, _off(keep[i], roads[j].shoot(big)), 255) for j in mine], axis=0)
                if here.any() and _off(keep[i], road.shoot(big))[here].mean() < GAIN * was[here].mean():
                    roads[i], inside[i] = road, road.inside()
                    sees[i] = _fits(keep[i], road.shoot(big), noise, share) * inside[i]
                    for j in reversed(mine[1:]):
                        for row in (keep, roads, sees, who):
                            del row[j]
                    mine = [i]
            _share(keep, roads, sees, mine, big)
    part(base, LOOSE, MOVERS)
    X = solve(keep, roads, sees, base, noise, smooth=smooth, rounds=2, n=n)
    if n > 1:
        noise = max(noise, LEFT * float(np.median([_left(keep[i], roads[i], X, sees[i], noise) for i in range(1, n)])))
        sees = sees[:1] + [_fits(f, r.shoot(X), noise, TIGHT) * r.inside() for f, r in zip(keep[1:], roads[1:])]
        part(X, TIGHT, MOVERS + 1)
    used = sum(cv2.resize(r.spread(see[..., None]), size[::-1], interpolation=cv2.INTER_AREA) for r, see in zip(roads, sees))
    used, apart = np.clip(used.reshape(size), 0, n), _apart(roads[:n])
    many = np.clip((cv2.GaussianBlur(np.float32(used), (0, 0), 1.) - 1.2) / 2, 0, 1)[..., None]       # 0：ほぼ基準の 1 枚だけ　1：3 枚以上重なった
    near = hold = None
    miss = np.abs(cv2.GaussianBlur(ref - _Road.shoot(roads[0], X), (0, 0), 1.5).reshape(ref.shape)).max(2)
    doubt = np.clip((miss - .5 * plain - 1 - .04 * _span(ref, 5)) / (.5 * plain + 2), 0, 1)       # 検算：基準の写真と食い違う所は、重ねを信じない
    doubt = cv2.dilate(np.float32(doubt), np.ones((5, 5), np.uint8))
    many = many * (1 - doubt)[..., None]
    if doubt.max() > .1:
        wide = cv2.resize(doubt, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)[..., None]
        sees = sees[:1] + [see * np.clip(1 - r.shoot(wide)[..., 0], 0, 1) for see, r in zip(sees[1:], roads[1:])]
        X = X + (base - X) * wide
    start = X
    if draw is not None:
        low = cv2.resize(X, size[::-1], interpolation=cv2.INTER_AREA).reshape(ref.shape)
        near = np.float32(draw(ref + (low - ref) * many)).reshape(X.shape)
        hold = 1 / (even ** 2 + (trust * _span(near, 2 * k + 1)) ** 2)
        # 解き始めの絵：写真だけで決まる所は、重ねと描き直しの間から（描き直しの線の癖を残さない）。決まらない所は、描き直しから
        lead = 1 - .5 * min(1., apart / SPREAD) * many[..., 0]
        start = X + (near - X) * cv2.resize(np.float32(lead), None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)[..., None]
    X = solve(keep, roads, sees, start, noise, near, hold, smooth=smooth, n=n)
    if near is not None:                                                 # 重ねられなかった所の縁は、描き直しの絵のまま（平らな所は、ならした方）
        edge = np.clip((_span(near, 2 * k + 1) - 2 * noise) / (3 * noise + 1), 0, 1)[..., None]
        X = X + (near - X) * edge * (1 - cv2.resize(many, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)[..., None])
    return Stacked(X, used, noise, places, apart)


def redraw(k: int, method: str = "split"):
    """stack の draw に渡す、1 枚からの拡大の関数。method：split（描き直しだけ。雑音の残る絵で強い）か auto（混ぜ具合を絵ごとに決める）"""
    if method not in ("split", "auto"):
        raise ValueError(f"method は split か auto です：{method}")

    def draw(a: np.ndarray) -> np.ndarray:
        from .auto import enlarge
        from .draw.enlarge_set import shrink
        from .draw.splitup import split_enlarge
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
        a = np.repeat(a, 3, 2) if a.shape[2] == 1 else a
        h, w = a.shape[:2]
        pic = np.ascontiguousarray(np.dstack([a, np.full((h, w), 255, np.uint8)]))
        if method == "auto":
            return enlarge(pic, (w * k, h * k))[0][..., :3]
        return shrink(split_enlarge(pic, (w * k * 2, h * k * 2))[0], (w * k, h * k))[..., :3]
    return draw
