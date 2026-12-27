"""写真どうしを合わせる：星の並びから、ずれ・回り・大きさ・曲がりを画素より細かく測り、空の明るさの差と、カメラのむらを見分ける。`sky` の 2 つ目の段。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .skyread import Seen, _bend, _cubic, _curve, _seen, _wide

LEAN = 3.                # 空の明るさの差を、写真ごとの傾きや、カメラのむらのせいにする、しにくさ
HOLD = .1                # むらを 0 に寄せる強さ


def _triangles(p: np.ndarray, most: int = 45) -> tuple[np.ndarray, np.ndarray]:
    """近くの星どうしの三角形：(形の 2 つの数, 頂点の番号。向かいの辺の短い順)"""
    p = p[:most]
    k = min(7, len(p))
    near = cKDTree(p).query(p, k)[1]
    three = {tuple(sorted((int(i), int(near[i, a]), int(near[i, b])))) for i in range(len(p)) for a in range(1, k) for b in range(a + 1, k)}
    t = np.array(sorted(q for q in three if len(set(q)) == 3), int).reshape(-1, 3)
    if not len(t):
        return np.zeros((0, 2)), t
    side = np.stack([np.linalg.norm(p[t[:, (i + 1) % 3]] - p[t[:, (i + 2) % 3]], axis=1) for i in range(3)], 1)
    q = np.argsort(side, 1)
    side, t = np.take_along_axis(side, q, 1), np.take_along_axis(t, q, 1)
    good = side[:, 0] > 4
    return side[good, :2] / side[good, 2:], t[good]


def _affine(p: np.ndarray, q: np.ndarray, w: np.ndarray, free: bool) -> np.ndarray:
    """p → q の動き。free：伸び縮みと歪みも（そうでなければ、ずれ・回り・大きさだけ）"""
    s = np.sqrt(w)
    if free:
        A = np.column_stack([p, np.ones(len(p))]) * s[:, None]
        return np.linalg.lstsq(A, q * s[:, None], rcond=None)[0].T
    x, y, o, i = p[:, 0], p[:, 1], np.zeros(len(p)), np.ones(len(p))
    A = np.vstack([np.column_stack([x, -y, i, o]), np.column_stack([y, x, o, i])]) * np.tile(s, 2)[:, None]
    a, b, c, d = np.linalg.lstsq(A, q.T.ravel() * np.tile(s, 2), rcond=None)[0]
    return np.float64([[a, -b, c], [b, a, d]])


def _pairs(p, q, M, far):
    d, j = cKDTree(q).query(p @ M[:, :2].T + M[:, 2])
    i = np.flatnonzero(d < far)
    if not len(i):
        return i, i
    _, once = np.unique(j[i][np.argsort(d[i], kind="stable")], return_index=True)             # 1 つの星は 1 度だけ
    i = i[np.argsort(d[i], kind="stable")][once]
    return i, j[i]


def _vote(p, q, reach=None):
    """星の並びの、いちばん多くが重なるずれ（回っていない時）"""
    d = (q[None, :60] - p[:60, None]).reshape(-1, 2)
    t = cKDTree(d)
    n = t.query_ball_point(d, 1.5, return_length=True)
    i = int(np.argmax(n))
    s = d[t.query_ball_point(d[i], 1.5)].mean(0)
    return np.column_stack([np.eye(2), s]), int(n[i])


def match(ref: np.ndarray, got: np.ndarray, wide: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """星の表どうしを合わせる：(基準 → 写真 の動き, 基準の星の番号, 写真の星の番号)。wide：星の太さ"""
    p, q = ref[:, :2], got[:, :2]
    if min(len(p), len(q)) < 1:
        return None
    tries = [_vote(p, q)[0]]
    if min(len(p), len(q)) >= 3:
        (a, ta), (b, tb) = _triangles(p), _triangles(q)
        if len(a) and len(b):
            d, j = cKDTree(b).query(a)
            good = np.flatnonzero(d < .012)[:4000]
            if len(good):
                u, v = p[ta[good]], q[tb[j[good]]]
                eu, ev = u[:, 1] - u[:, 0], v[:, 1] - v[:, 0]
                z = (ev[:, 0] + 1j * ev[:, 1]) / (eu[:, 0] + 1j * eu[:, 1])                    # 回りと大きさ
                keep = (np.abs(z) > .8) & (np.abs(z) < 1.25)
                z, cu, cv = z[keep], u[keep].mean(1), v[keep].mean(1)
                if len(z):
                    t = cKDTree(np.column_stack([z.real, z.imag]) * 100)
                    n = t.query_ball_point(t.data, 1., return_length=True)
                    for i in np.argsort(-n, kind="stable")[:40:8]:
                        a_, b_ = z[i].real, z[i].imag
                        L = np.float64([[a_, -b_], [b_, a_]])
                        shift = cv - cu @ L.T
                        s = cKDTree(shift)
                        k = int(np.argmax(s.query_ball_point(shift, 4., return_length=True)))
                        tries.append(np.column_stack([L, np.median(shift[s.query_ball_point(shift[k], 4.)], axis=0)]))
    best = None
    for M in tries:
        far = max(4., wide)
        for _ in range(6):
            i, j = _pairs(p, q, M, far)
            if len(i) < 3:
                break
            M = _affine(p[i], q[j], np.ones(len(i)), False)
            r = np.linalg.norm(p[i] @ M[:, :2].T + M[:, 2] - q[j], axis=1)
            far = float(np.clip(4 * np.median(r), .5, far))
        i, j = _pairs(p, q, M, far)
        if len(i) and (best is None or len(i) > len(best[1])):
            best = M, i, j
    if best is None:
        return None
    M, i, j = best
    c = got[j, 2] / ref[i, 2]                                            # 同じ星なら、明るさの比もそろう
    c = c / np.median(c)
    i, j = i[(c > .6) & (c < 1.67)], j[(c > .6) & (c < 1.67)]
    if len(i) < max(3 if len(p) * len(q) <= 60 else 4, .2 * min(len(p), len(q), 30)):
        return None
    return M, i, j


def _chain(seen: list[Seen], at: int) -> None:
    """基準と重ならない写真を、もう合っている写真を順にたどって合わせる（広い空）"""
    on, left = [n for n, s in enumerate(seen) if s.move is not None], [n for n, s in enumerate(seen) if s.move is None and len(s.stars) >= 3]
    fresh = on
    while left and fresh:
        added = []
        for n in left:
            s, best = seen[n], None
            for m in fresh:
                got = match(seen[m].stars, s.stars, max(seen[m].shape[0], s.shape[0]))
                if got is not None and (best is None or len(got[1]) > len(best[1])):
                    best = (*got, m)
                    if len(got[1]) >= .6 * min(len(s.stars), len(seen[m].stars)):
                        break
            if best is not None and len(best[1]) >= 5:
                s.move = (np.vstack([best[0], [0, 0, 1]]) @ np.vstack([seen[best[3]].move, [0, 0, 1]]))[:2]
                s.why = ""
                added.append(n)
        left, fresh = [n for n in left if n not in added], added


def _union(seen: list[Seen], at: int) -> tuple[np.ndarray, dict]:
    """全部の写真の星を、基準の座標の 1 つの表にまとめる：(表, 写真 → (表の番号, 写真の星の番号))"""
    base = seen[at].stars.copy()
    middle = [np.linalg.inv(s.move[:, :2]) @ (seen[at].stars[:, :2].mean(0) - s.move[:, 2]) if s.move is not None and len(s.stars) else None for s in seen]
    order = sorted((n for n, q in enumerate(middle) if q is not None), key=lambda n: float(np.linalg.norm(middle[n] - middle[at])))         # 基準に近い写真から
    for n in order:
        s = seen[n]
        got = s.stars.copy()
        got[:, :2] = (s.stars[:, :2] - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T
        i, j = _pairs(base[:, :2], got[:, :2], np.eye(2, 3), 1.5)
        c = float(np.median(got[j, 2] / base[i, 2])) if len(i) else 1.
        new = np.setdiff1d(np.arange(len(got)), j)
        if len(new):
            new = new[cKDTree(base[:, :2]).query(got[new, :2])[0] > 3.]
        got[:, 2:] /= c
        base = np.vstack([base, got[new]])
    return base, {n: _pairs(base[:, :2], seen[n].stars[:, :2], seen[n].move, 1.5) for n in order}


def together(seen: list[Seen], at: int, size: tuple, wide: bool = False) -> np.ndarray:
    """全部の写真を合わせる。返り値：基準の座標での、星の場所（何枚もの平均）と明るさ (x, y, 明るさ)。wide：基準と重ならない写真も、ほかの写真をたどって合わせる"""
    ref = seen[at]
    base = ref.stars.copy()
    links = {}
    for n, s in enumerate(seen):
        s.move, s.bend, s.base = None, None, None
        got = (np.eye(2, 3), np.arange(len(base)), np.arange(len(base))) if n == at else match(base, s.stars, max(ref.shape[0], s.shape[0])) if len(s.stars) else None
        if got is None:
            s.why = s.why or "星の並びが、基準の写真と合わない"
            continue
        links[n] = got[1:]
        s.move, s.why = got[0], ""
    if not wide:
        return _settle(seen, at, size, base, links, False)
    _chain(seen, at)
    for _ in range(2):                                                   # 合わせ直すと、同じ星がより確かに分かるので、表も作り直す
        out = _settle(seen, at, size, *_union(seen, at), True)
    return out


def _settle(seen: list[Seen], at: int, size: tuple, base: np.ndarray, links: dict, wide: bool) -> np.ndarray:
    mid = (np.float64(size[::-1]) - 1) / 2
    if wide:
        for n in links:
            s = seen[n]
            s.bend, s.base = None, np.linalg.inv(s.move[:, :2]) @ (mid - s.move[:, 2]) - mid
    where = base[:, :2].copy()
    light = base[:, 2].copy()
    for turn in range(3):                                                # 星の場所を何枚もで平均して、それに合わせ直す
        add, much, lit = np.zeros_like(where), np.zeros(len(where)), [[] for _ in where]
        for n, (i, j) in links.items():
            s = seen[n]
            q = s.stars[j]
            err = np.hypot(.45 * s.shape[0] * q[:, 3] / q[:, 2], .01)    # px：星の場所の見込みの誤差
            w = 1 / err ** 2
            free = len(i) >= 8
            M = s.move
            for _ in range(4):
                r = np.linalg.norm(where[i] @ M[:, :2].T + M[:, 2] - q[:, :2], axis=1)
                loose = 1.5 * np.median(r / err) + 1e-6
                M = _affine(where[i], q[:, :2], w / (1 + (r / err / (2 * loose)) ** 2) ** 2, free) if len(i) >= 3 else np.column_stack([np.eye(2), (q[:, :2] - where[i]).mean(0)])
            if n == at and turn < 2:
                M = np.eye(2, 3)
            s.move = M
            r = q[:, :2] - (where[i] @ M[:, :2].T + M[:, 2])
            s.bend = _bend(where[i] if s.base is None else where[i] - s.base, r, w, size) if turn else None
            curve = _curve(s, where[i], size)
            r = r - curve
            strong = q[:, 2] > 20 * q[:, 3]
            s.off = float(np.sqrt(np.median((r[strong if strong.any() else slice(None)] ** 2).sum(1)) / 1.386)) if len(r) else np.nan
            ratio = q[:, 2] / light[i]
            top = np.argsort(q[:, 3] / q[:, 2])[:40]
            s.clear = float(np.median(ratio[top]))
            back = (q[:, :2] - curve - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
            ok = np.linalg.norm(r, axis=1) < max(5 * s.off, .3)
            np.add.at(add, i[ok], back[ok] * w[ok, None])
            np.add.at(much, i[ok], w[ok])
            for a, b in zip(i[ok], (q[:, 2] / s.clear)[ok]):
                lit[a].append(b)
        got = much > 0
        where[got] = add[got] / much[got, None]
        light = np.array([np.median(v) if v else o for v, o in zip(lit, light)])
        c = seen[at].move                                                # 基準の写真の座標に戻す
        where = where @ c[:, :2].T + c[:, 2]
        if seen[at].bend is not None and not wide:                       # 基準の写真は、曲げない（ほかの写真の曲がりを、その分変える）
            A = _cubic(where, size)
            for s in seen:
                if s.move is not None and s is not seen[at]:
                    s.bend = (0. if s.bend is None else s.bend) - seen[at].bend @ s.move[:, :2].T
            where = where + A @ seen[at].bend
            seen[at].bend = None
        inv = np.linalg.inv(np.vstack([c, [0, 0, 1]]))
        for s in seen:
            if s.move is not None:
                s.move = (np.vstack([s.move, [0, 0, 1]]) @ inv)[:2]
        scale = seen[at].clear
        for s in seen:
            s.clear /= scale
        light *= scale
    return np.column_stack([where, light])


def level(seen: list[Seen], at: int, size: tuple) -> None:
    """空の明るさの差を、写真ごとに平らな面として読む（星雲などの広がった光は、どの写真にもあるので残る）。

    基準の 1 枚とだけ比べると、少ししか重ならない写真や、カメラ自身のむら（すみの暗さなど）のせいで、写真の端に明るさの段が残る。
    全部の写真の粗い地図が「同じ空 × うす雲 ＋ 写真ごとの面 ＋ カメラのむら（写真のいつも同じ場所）」になるように、まとめて解く。
    むらと空は、写真がよくずれていないと見分けられない。引いた方が、写真どうしの食い違いがはっきり減る時だけ、むらを引く"""
    use = [i for i, s in enumerate(seen) if s.move is not None]
    for s in seen:
        s.tilt, s.flat = (0., 0., 0.), None
    if len(use) < 2:
        return
    mine = [seen[i] for i in use]
    mid = np.float64([(size[1] - 1) / 2, (size[0] - 1) / 2])
    d = np.array([s.move[:, :2] @ mid + s.move[:, 2] for s in mine])
    d = d - mid
    (tilt, flat), uneven = _even(mine, size, False), False
    if len(use) >= 8 and d.std(0).max() > max(size) / max(mine[0].mesh.shape):         # 升 1 つより大きくずれている時だけ、試す
        J = np.column_stack([np.ones(len(d)), d / max(size)])
        rest = tilt[:, 1:] - J @ np.linalg.lstsq(J, tilt[:, 1:], rcond=None)[0]
        free, own = max(len(d) - 3, 1), ((tilt[:, 1:] - tilt[:, 1:].mean(0)) ** 2).sum()
        sign = (own - (rest ** 2).sum()) / 4 / max((rest ** 2).sum() / (2 * free), 1e-12)     # 写真の傾きが、向いている場所に比例して変わる＝すみほど暗いカメラ
        plain = _left(mine, tilt, flat, size)
        lean = float(np.clip(plain / max(np.sqrt((rest ** 2).sum() / (2 * free)), 1e-9), .02, LEAN))       # 写真ごとに勝手に変わる傾きの大きさに合わせる
        other = _even(mine, size, True, lean)
        now = _left(mine, *other, size)
        uneven = now < .94 * plain or sign > 8 and now < 1.05 * plain
        tilt, flat = other if uneven else (tilt, flat)
    p, _ = _grid(flat, size)
    J = np.column_stack([np.ones(len(p)), (p - mid) / max(size)])        # むらの中の平らな面は、空の傾きと見分けがつかない：むらから外して、写真ごとの面へ
    even = np.linalg.lstsq(J, flat.ravel(), rcond=None)[0]
    flat, tilt = flat - (J @ even).reshape(flat.shape), tilt + even
    clear = np.array([s.clear for s in mine])
    way = np.stack([c[1:] @ s.move[:, :2] for s, c in zip(mine, tilt)])  # 基準の座標での傾き
    keep = (way / clear[:, None]).mean(0)                                # どの写真にも同じだけある傾きは、空の側に残す（広い星雲を消さない）
    zero = tilt[:, 0] + ((tilt[:, 1:] / max(size)) * d).sum(1)           # 基準の写真のまん中が写っている所での、明るさの差
    zero = zero - clear * zero[use.index(at)] / clear[use.index(at)]     # 基準の写真の空の明るさは、そのまま残す
    for s, c, g in zip(mine, zero, way - clear[:, None] * keep):
        s.tilt = (float(c - g @ mid / max(size)), float(g[0]), float(g[1]))
        s.flat = np.float32(flat) if uneven else None


def _grid(mesh: np.ndarray, size: tuple) -> tuple[np.ndarray, np.ndarray]:
    """粗い地図の升のまん中の場所と、升の大きさ (x, y)"""
    gh, gw = mesh.shape
    y, x = np.meshgrid((np.arange(gh) + .5) * size[0] / gh - .5, (np.arange(gw) + .5) * size[1] / gw - .5, indexing="ij")
    return np.column_stack([x.ravel(), y.ravel()]), np.float64([size[1] / gw, size[0] / gh])


def _even(mine: list[Seen], size: tuple, uneven: bool, lean: float = LEAN) -> tuple[np.ndarray, np.ndarray]:
    """写真ごとの面（まん中での差, 横の傾き, 縦の傾き）と、カメラのむらを、まとめて解く"""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import splu
    p, cell = _grid(mine[0].mesh, size)
    c, n = len(mine), len(p)
    u = np.stack([(p - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T for s in mine]) / cell
    u -= u.min((0, 1))
    wide, high = np.floor(u.max((0, 1))).astype(int) + 2
    o = np.floor(u).astype(int)
    fx, fy = (u - o).reshape(-1, 2).T
    spot, sky = (o[..., 1] * wide + o[..., 0]).ravel(), wide * high
    clear, each = np.repeat([s.clear for s in mine], n), np.repeat(np.arange(c), n)
    far = np.tile((p - (np.float64(size[::-1]) - 1) / 2) / max(size), (c, 1))
    v = np.concatenate([s.mesh.ravel() - s.clear * np.median(mine[0].mesh) for s in mine])
    A = csr_matrix((np.concatenate([clear * (1 - fx) * (1 - fy), clear * fx * (1 - fy), clear * (1 - fx) * fy, clear * fx * fy, np.ones(c * n), *far.T, np.full(c * n, float(uneven))]),
                    (np.tile(np.arange(c * n), 8), np.concatenate([spot, spot + 1, spot + wide, spot + wide + 1, *(sky + 3 * each + z for z in range(3)), sky + 3 * c + np.tile(np.arange(n), c)]))),
                   (c * n, sky + 3 * c + n))
    held = np.concatenate([np.full(sky, 1e-3), np.tile([1e-3, lean, lean] if uneven else [1e-3] * 3, c), np.full(n, HOLD)])           # むらを解く時は、傾きと見分けのつかない形を、むらの方に
    A, w = A.tocsc(), np.ones(c * n)
    S, T = A[:, :sky], A[:, sky:] if uneven else A[:, sky:sky + 3 * c]
    more = held[sky:sky + T.shape[1]]
    for _ in range(5):                                                   # 空は格子なので、先に消せる。残るのは、写真の面とむらの、小さな連立だけ
        q = diags(w * w)
        St = (S.T @ q).tocsc()
        first = splu((St @ S + diags(held[:sky] ** 2)).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options={"SymmetricMode": True})
        cross, b, d = (St @ T).toarray(), St @ v, T.T @ q
        back = first.solve(cross)
        rest = np.linalg.solve((d @ T).toarray() + np.diag(more ** 2) - cross.T @ back, d @ v - back.T @ b)
        got = np.concatenate([first.solve(b - cross @ rest), rest, np.zeros(A.shape[1] - sky - len(rest))])
        r = np.abs(v - A @ got)
        w = 1 / np.sqrt(np.maximum(r / (1.5 * np.median(r) + 1e-9), 1))   # 星や人工衛星の残りに引っ張られないように
    return got[sky:sky + 3 * c].reshape(c, 3), got[sky + 3 * c:].reshape(mine[0].mesh.shape)


def _mean_sky(mine: list[Seen], tilt: np.ndarray, flat: np.ndarray, size: tuple) -> tuple[np.ndarray, np.ndarray]:
    """面とむらを引いて、ふつうに平均した粗い空（全部の写真の範囲）と、その左上の升のまん中の場所"""
    p, cell = _grid(mine[0].mesh, size)
    ends = np.concatenate([(np.float64([[0, 0], [size[1], 0], [0, size[0]], [size[1], size[0]]]) - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T for s in mine])
    low = p[0] + np.floor((ends.min(0) - p[0]) / cell) * cell
    wide, high = (np.ceil((ends.max(0) - low) / cell).astype(int) + 1)
    y, x = np.mgrid[:high, :wide]
    g, zero = np.column_stack([x.ravel(), y.ravel()]) * cell + low, np.median(mine[0].mesh)
    far, out, count = (p - (np.float64(size[::-1]) - 1) / 2) / max(size), np.zeros(len(g)), np.zeros(len(g))
    for s, c in zip(mine, tilt):
        q = g @ s.move[:, :2].T + s.move[:, 2]
        ok = ((q > 0) & (q < np.float64(size[::-1]) - 1)).all(1)
        z = s.mesh / s.clear - zero - (c[0] + far @ c[1:]).reshape(flat.shape) / s.clear - flat / s.clear
        out += ok * map_coordinates(z, [(q[:, 1] + .5) / cell[1] - .5, (q[:, 0] + .5) / cell[0] - .5], order=1, mode="nearest")
        count += ok
    return np.where(count >= 2, out / np.maximum(count, 1), np.nan).reshape(high, wide), low


def _left(mine: list[Seen], tilt: np.ndarray, flat: np.ndarray, size: tuple) -> float:
    """平均した空では説明できない、写真ごとの食い違いの大きさ"""
    p, cell = _grid(mine[0].mesh, size)
    far, out = (p - (np.float64(size[::-1]) - 1) / 2) / max(size), []
    sky, low = _mean_sky(mine, tilt, flat, size)
    for s, c in zip(mine, tilt):
        q = ((p - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T - low) / cell
        g = map_coordinates(sky, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=np.nan) * s.clear
        off = s.mesh.ravel() - c[0] - far @ c[1:] - flat.ravel() - g
        off = off[np.isfinite(off)]
        out.append(off - np.median(off) if len(off) else off)
    out = np.concatenate(out)
    return float(np.median(np.abs(out))) if len(out) else np.inf


def _hot(load, seen: list[Seen], use: list, guess: np.ndarray, common: float, size: tuple, corner: tuple = (0, 0)) -> np.ndarray | None:
    """空は動いても、いつも同じ画素だけが、空の見当（何枚もの真ん中の値）より光っている・暗いなら、カメラの傷"""
    c = np.float64([(size[1] - 1) / 2, (size[0] - 1) / 2, 1])
    if len(use) < 4 or np.ptp([seen[i].move @ c for i in use], axis=0).max() < 2 * max(1., common):
        return None
    count, seen_ = np.zeros(size, np.float32), np.zeros(size, np.float32)
    some = [use[int(q)] for q in np.unique(np.rint(np.linspace(0, len(use) - 1, min(len(use), 24))))]
    for i in some:
        s = seen[i]
        a = _evened(s, _seen(load(i)))
        M = _from(s.move, corner)
        g = cv2.warpAffine(guess, M, size[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan) * s.clear + _plane(s, *size, size, s.move)
        off = a - g
        ok = np.isfinite(off)
        odd = (common / max(s.shape[0], 1.)) ** 2
        g = np.nan_to_num(g)
        count += ok & (np.abs(np.nan_to_num(off)) > 5 * s.noise + (.3 + .5 * max(odd, 1.)) * _span(g) + abs(odd - 1) * np.maximum(g - np.median(g), 0))
        seen_ += ok
    hot = (count >= 3) & (count >= .6 * seen_)
    return hot if hot.any() and hot.mean() < .05 else None


def _span(a: np.ndarray) -> np.ndarray:
    one = np.ones((3, 3), np.uint8)
    return cv2.dilate(a, one) - cv2.erode(a, one)


def _plane(s: Seen, h: int, w: int, size: tuple, move: np.ndarray) -> np.ndarray:
    """この写真の座標での、空の明るさの差"""
    inv = np.linalg.inv(np.vstack([move, [0, 0, 1]]))
    y, x = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)[None]
    u, v = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2], inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
    return np.float32(s.tilt[0] + (s.tilt[1] * u + s.tilt[2] * v) / max(size))


def _from(M: np.ndarray, corner: tuple) -> np.ndarray:
    """基準の座標 → 写真 の動きを、左上が corner (y, x) の絵の座標 → 写真 の動きに直す"""
    return np.column_stack([M[:, :2], M[:, 2] + M[:, :2] @ np.float64(corner[::-1])])


def _evened(s: Seen, a: np.ndarray) -> np.ndarray:
    return a if s.flat is None else a - _wide(s.flat, a.shape)
