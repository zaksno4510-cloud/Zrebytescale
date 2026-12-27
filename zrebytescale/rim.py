"""切り抜きの外枠：半透明の無い、1 px の段々の縁を、なめらかな 1 本の線として読んで、どんな大きさにも描く。

段々は、もとの線を画素に区切った跡なので、線は「となり合う、中の画素の真ん中と、外の画素の真ん中の間」のどこかを通る。
その範囲から出ない線のうち、いちばん曲がりの少ない物を選ぶ（角では、曲がりを 1 か所に集めてよいことにする）。
どの画素の真ん中も、中は中、外は外のままなので、もとの大きさに区切り直すと、もとの段々と 1 画素も違わない。
縁が半透明でなめらかな絵や、うすい幕のような所には使わない。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

SOFT = .05               # 縁の画素のうち、半透明の画素がこの割合より多い絵は、段々の縁とみなさない
REACH, FAR = .43, .485   # px：線が動いてよい幅（2 つの画素の真ん中の間の、まん中から）。ゆるい坂では、段の長さに合わせて FAR まで
CORNER = .03             # 1/px：曲がりがこれより強い所は、角とみなして、それ以上は嫌わない
HOLD = 1e-4              # 真ん中へ寄せる弱い力（どこを通ってもよい所で、決まるように）
EVEN, ROUND = .003, 4     # 近くでならした出入りを 0 に寄せる力（太りも痩せもしない）と、ならす回数
TURNS, STEPS = 5, 120    # 角の読み直しの回数と、1 回の中の計算の回数
TREAD, EASE = 8, 4       # px：これより長い段では、寄せる力を (TREAD / 段の長さ) の EASE 乗に弱める
STIFF = .05              # 計算の刻み（答えは変わらず、速さだけが変わる）
NEAR = .1                # px：点の間隔を、これより短いとはみなさない
PAD = 6                  # px：絵の端で切れた縁は、外へまっすぐ延ばしてから読む
FINE = 4                 # 仕上げの 1 px を、縦横この数に分けて塗る
STRIP = 256              # 一度に塗る行の数


def stepped(a: np.ndarray) -> bool:
    """半透明の無い、段々の縁の絵か"""
    clear, solid = a == 0, a == 255
    if not clear.any() or not solid.any():
        return False
    k = np.ones((3, 3), np.uint8)
    hard = (cv2.dilate(np.uint8(clear), k) > 0) & solid
    part = ~clear & ~solid
    return bool(part.sum() <= SOFT * hard.sum())


def _walk(m: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """縁を 1 周ずつたどる：(中と外の画素の間の点 (x, y), 中から外への向き)。斜めに触れるだけの画素は、中どうしをつなぐ（細い髪が切れない）"""
    h, w = m.shape
    m = np.pad(m, 1)
    # 画素の角から角への辺。中を右手に見て進む
    up, down = m[1:-1, 1:-1] & ~m[:-2, 1:-1], m[1:-1, 1:-1] & ~m[2:, 1:-1]
    left, right = m[1:-1, 1:-1] & ~m[1:-1, :-2], m[1:-1, 1:-1] & ~m[1:-1, 2:]
    W = w + 1
    parts = []
    for on, (y0, x0), (y1, x1), n in ((up, (0, 0), (0, 1), (0, -1)), (right, (0, 1), (1, 1), (1, 0)), (down, (1, 1), (1, 0), (0, 1)), (left, (1, 0), (0, 0), (-1, 0))):
        y, x = np.nonzero(on)
        parts.append(np.column_stack([(y + y0) * W + x + x0, (y + y1) * W + x + x1, 2 * x + n[0], 2 * y + n[1], np.full(len(y), n[0]), np.full(len(y), n[1])]))
    e = np.concatenate(parts)
    if not len(e):
        return []
    start = e[np.argsort(e[:, 0], kind="stable")]
    first = np.searchsorted(start[:, 0], start[:, 1])
    after = first.copy()
    two = (first + 1 < len(start)) & (start[np.minimum(first + 1, len(start) - 1), 0] == start[:, 1])
    if two.any():                                                        # 斜めに触れた角：左へ曲がって、となりの中の画素へ渡る
        i = np.flatnonzero(two)
        n, a = start[i, 4:6], start[first[i], 4:6]
        # 進む向き d＝(-ny, nx)。中どうしをつなぐのは、次の縁の外向き n' ＝ 進む向きの逆
        go = np.column_stack([-n[:, 1], n[:, 0]])
        after[i] = np.where((a == -go).all(1), first[i], first[i] + 1)
    seen = np.zeros(len(start), bool)
    to, out = after.tolist(), []
    for s in range(len(start)):
        if seen[s]:
            continue
        loop, i = [], s
        while not seen[i]:
            seen[i] = True
            loop.append(i)
            i = to[i]
        q = start[loop]
        out.append((q[:, 2:4] / 2., np.float64(q[:, 4:6])))
    return out


def _run(P: np.ndarray, N: np.ndarray, after: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """点ごとの、段の長さ（同じ段の上に続く点の数）"""
    on = (N == N[after]).all(1) & (np.abs(P[after] - P).sum(1) == 1)     # 次の点も、同じ段の上
    step = np.cumsum(np.concatenate([[True], ~on[:-1]])) - 1
    for i, j in zip(ends[:-1], ends[1:] - 1):                            # たどり始めの点が、段の途中の時
        if on[j] and step[i] != step[j]:
            step[step == step[j]] = step[i]
    return np.float64(np.bincount(step)[step])


def _straighten(loops: list) -> list[np.ndarray]:
    """どの線も、動いてよい幅の中で、いちばん曲がりの少ない形へ"""
    P0, N = np.concatenate([p for p, _ in loops]), np.concatenate([n for _, n in loops])
    sizes = [len(p) for p, _ in loops]
    ends = np.cumsum([0, *sizes])
    n = len(P0)
    after, before = np.arange(n) + 1, np.arange(n) - 1
    after[ends[1:] - 1], before[ends[:-1]] = ends[:-1], ends[1:] - 1
    t, row = np.zeros(n), np.arange(n)
    P = P0.copy()
    for _ in range(2):                                                   # 間隔を測るための、おおよその線
        P = (P[before] + 2 * P + P[after]) / 4
    run = _run(P0, N, after, ends)
    reach = np.clip(.5 - .5 / run, REACH, FAR)                           # n px に 1 段の、まっすぐな坂を通すには、(1 - 1/n) / 2 px 要る
    for _ in range(2):                                                   # 段と段の間の点は、となりの段の長さに合わせる
        run = np.maximum(run, np.maximum(run[before], run[after]))
    soft = np.minimum(TREAD / run, 1) ** EASE                            # 長い段ほど、曲がりが小さい。寄せる力も、それに合わせて弱める
    heavy = np.ones(n)
    mean, j = sparse.identity(n, format='csr'), sparse.csr_matrix((np.ones(n), (row, after)), (n, n))
    for _ in range(ROUND):                                               # 縁に沿って、近くでならす
        mean = (j.T @ mean + 2 * mean + j @ mean) / 4
    even = mean.T @ sparse.diags(soft) @ mean
    for turn in range(TURNS):
        a = np.maximum(np.linalg.norm(P - P[before], axis=1), NEAR)
        b = np.maximum(np.linalg.norm(P[after] - P, axis=1), NEAR)
        way = (P[after] - P[before])                                     # 線の向き。曲がりは、これに直角な分だけを数える（点の間隔の違いを、曲がりと間違えない）
        for _ in range(2):
            way = way[before] + 2 * way + way[after]
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
        side = (-way[:, 1], way[:, 0])
        s = np.sqrt(heavy * (a + b) / 2)
        c = (2 / (a * (a + b)) * s, -2 / (a * b) * s, 2 / (b * (a + b)) * s)
        D = sparse.csr_matrix((np.concatenate(c), (np.tile(row, 3), np.concatenate([before, row, after]))), (n, n))
        A = sum(sparse.diags(side[ax]) @ D @ sparse.diags(N[:, ax]) for ax in (0, 1))
        Q, g = A.T @ A, A.T @ sum(side[ax] * (D @ P0[:, ax]) for ax in (0, 1))
        size = float(np.median(Q.diagonal()))
        Q = Q + sparse.diags(HOLD * size * soft) + EVEN * size * even
        rho = STIFF * size * soft
        solve = splu((Q + sparse.diags(rho)).tocsc()).solve
        z, u = t.copy(), np.zeros(n)
        for _ in range(STEPS):
            t = solve(rho * (z - u) - g)
            v = 1.6 * t + (1 - 1.6) * z
            z = np.clip(v + u, -reach, reach)
            u += v - z
        t = z
        P = P0 + N * t[:, None]
        bend = np.abs(sum(side[ax] * (D @ P[:, ax]) for ax in (0, 1))) / s
        heavy = CORNER / np.maximum(bend, CORNER)
    return [P[i:j] for i, j in zip(ends, ends[1:])]


def _curve(p: np.ndarray, many: int) -> np.ndarray:
    """点をなめらかにつなぐ（Catmull-Rom。間を many 個に分ける）"""
    if len(p) < 5 or many < 2:
        return p
    a, b, c, d = np.roll(p, 1, 0), p, np.roll(p, -1, 0), np.roll(p, -2, 0)
    la, lb, lc = (np.sqrt(np.maximum(np.linalg.norm(y - x, axis=1), 1e-3))[:, None] for x, y in ((a, b), (b, c), (c, d)))
    m1 = lb * ((b - a) / la - (c - a) / (la + lb) + (c - b) / lb)        # 点の間隔が違っても、輪を作らない置き方
    m2 = lb * ((c - b) / lb - (d - b) / (lb + lc) + (d - c) / lc)
    s = (np.arange(many) / many)[None, :, None]
    h = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return (h[0] * b[:, None] + h[1] * m1[:, None] + h[2] * c[:, None] + h[3] * m2[:, None]).reshape(-1, 2)


@dataclass
class Rim:
    """読んだ外枠。線は、もとの絵の座標（左上の画素の真ん中が 0, 0）"""
    size: tuple                  # (w, h)
    lines: list

    def draw(self, size: tuple[int, int]) -> np.ndarray:
        """(W, H) の透明さ（0〜255）"""
        W, H = size
        kx, ky = W / self.size[0], H / self.size[1]
        lines = [_curve(p, max(1, int(np.ceil(max(kx, ky) * 1.5)))) for p in self.lines]
        S = 16                                                           # 塗る時の座標の細かさ（1/16 画素）
        q = [np.int32(np.rint(((p + .5) * (kx * FINE, ky * FINE) - .5) * S)) for p in lines]
        top, low = np.array([p[:, 1].min() for p in q]) if q else [], np.array([p[:, 1].max() for p in q]) if q else []
        out = np.zeros((H, W), np.uint8)
        for y in range(0, H, STRIP):
            n = min(STRIP, H - y)
            y0, y1 = y * FINE * S, (y + n) * FINE * S
            mine = [p - (0, y0) for p, a, b in zip(q, top, low) if b >= y0 - S and a <= y1 + S]
            if not mine:
                continue
            big = np.zeros((n * FINE, W * FINE), np.uint8)
            hole = np.zeros_like(big)
            frame = np.int32([[-9, -9], [W * FINE + 9, -9], [W * FINE + 9, n * FINE + 9], [-9, n * FINE + 9]]) * S
            cv2.fillPoly(big, mine, 255, shift=4)                        # 塗る時に、線の上の画素も入るので、中と外の両方から塗って平均する
            cv2.fillPoly(hole, [frame, *mine], 255, shift=4)
            out[y:y + n] = cv2.resize(cv2.addWeighted(big, .5, 255 - hole, .5, 0), (W, n), interpolation=cv2.INTER_AREA)
        return out


def read(a: np.ndarray) -> Rim:
    """透明さ (h, w) から外枠を読む"""
    m = np.pad(a >= 128, PAD, mode="edge")
    loops = _walk(m)
    lines = [p - PAD for p in _straighten(loops)] if loops else []
    return Rim((a.shape[1], a.shape[0]), lines)


def finish(big: np.ndarray, small: np.ndarray, filled: bool = False, hard: bool = False) -> np.ndarray:
    """big：small（RGBA）を大きくした RGBA。small が段々の切り抜きなら、透明さを、読み直した外枠で描き直す（そうでなければ、そのまま返す）。
    filled：big の透明な所にも、もう、となりの色が入っている。hard：新しい色も半透明も作らない（色数の決まった絵）"""
    a = small[..., 3]
    size = big.shape[1::-1]
    if size[0] <= a.shape[1] or not stepped(a):
        return big
    new = read(a).draw(size)
    part = (a > 0) & (a < 255)
    if hard:
        if part.any():
            return big
        new = np.uint8(new >= 128) * np.uint8(255)
    if part.any():                                                       # わずかに半透明の所がある時は、そこだけ、もとの描き方のまま
        keep = cv2.resize(np.float32(cv2.dilate(np.uint8(part), np.ones((5, 5), np.uint8))), size, interpolation=cv2.INTER_LINEAR)
        new = np.uint8(np.rint(new + (np.float32(big[..., 3]) - new) * keep))
    rgb = big[..., :3]
    if not filled:                                                       # 透明だった所へ外枠が広がった分は、いちばん近い絵の色
        from .kirei import _fill
        rgb = _fill(np.ascontiguousarray(rgb), np.where(big[..., 3] >= 200, 255, 0).astype(np.uint8))
        rgb = np.where(((big[..., 3] < 200) & (new > 0))[..., None], rgb, big[..., :3])
    out = np.dstack([rgb, new])
    if hard:                                                             # 透明な所は、もとの透明な色のまま
        out[new == 0] = small[a == 0][0]
    return out
