"""空を解く：波に分けて、波ごとの小さな連立方程式にする。食い違う画素を見つけ、どこまでの細かさなら写っているかを決める。`sky` の 3 つ目の段。"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import fft as FT
from scipy.spatial import cKDTree

from .skymatch import _pairs
from .skyread import FINE, LEAST, Seen, moffat

FLOOR = 2e-5             # 解く時の下じき（写真が何も言わない波を 0 に寄せる強さ。いちばん良く写る波に対する割合）
KEEP = .55               # 仕上げの細さ：点の見つけやすさが、いちばん良い時のこの割合を下回らない、いちばん細いぼけにする
THIN = .95               # px：星の太さがこれより細い写真は、写りきらない細かさを決めようとしない（星は形で引いて戻し、残りはなめらかに解く）
DIP = .6                 # 途中だけ消えている細かさは、写っている強さのこの倍までしか使わない
DENT = .03                # 明るい星のすぐ脇の、引きすぎのへこみとみなす、いちばん深い所（星のまん中に対する割合）


class _Waves:
    """1 か所（n×m 画素）の、波ごとの連立方程式"""

    def __init__(self, n: int, m: int, k: int):
        self.n, self.m, self.k, self.A = n, m, k, k * k
        a = np.fft.fftfreq(k, 1 / k).astype(int)
        jy, jx = np.fft.fftfreq(n), np.fft.fftfreq(m)
        # 粗い波 j に折り返して重なる、細かい波（k² 個）
        self.iy = (np.arange(n)[None] + n * np.arange(k)[:, None])       # 細かい並びでの番号
        self.ix = (np.arange(m)[None] + m * np.arange(k)[:, None])
        fy, fx = np.fft.fftfreq(n * k) * k, np.fft.fftfreq(m * k) * k
        self.uy, self.ux = np.float32(fy[self.iy]), np.float32(fx[self.ix])
        self.pair = [(i, j) for i in range(k) for j in range(k)]
        self.edge_y, self.edge_x = np.abs(np.abs(self.uy) - k / 2) < 1e-6, np.abs(np.abs(self.ux) - k / 2) < 1e-6
        del a, jy, jx

    def split(self, fine: np.ndarray) -> np.ndarray:
        """細かい並び (nk, mk) → (k², n, m)"""
        return fine.reshape(self.k, self.n, self.k, self.m).transpose(0, 2, 1, 3).reshape(self.A, self.n, self.m)

    def join(self, parts: np.ndarray) -> np.ndarray:
        return parts.reshape(self.k, self.k, self.n, self.m).transpose(0, 2, 1, 3).reshape(self.n * self.k, self.m * self.k)

    def blur(self, shape, box: float = 1.) -> np.ndarray:
        fy, fx = np.fft.fftfreq(self.n * self.k) * self.k, np.fft.fftfreq(self.m * self.k) * self.k
        P = moffat(fy[:, None], fx[None], shape) * np.sinc(fy * box)[:, None] * np.sinc(fx * box)[None]
        P[np.abs(np.abs(fy) - self.k / 2) < 1e-6] = 0
        P[:, np.abs(np.abs(fx) - self.k / 2) < 1e-6] = 0
        return self.split(np.float32(P / self.A))

    def stamp(self, v: np.ndarray, J: np.ndarray) -> np.ndarray:
        """星の形の小さな絵 v（1/FINE px ごと）を、波で。J：この写真の向き → v の向き"""
        c = (len(v) - 1) / 2
        if np.abs(J - np.eye(2)).max() > 1e-4:
            v = cv2.warpAffine(np.float32(v), np.column_stack([J, [c, c] - J @ [c, c]]), v.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP) * abs(np.linalg.det(J))
        q = (np.arange(len(v)) - c) / FINE
        fy, fx = np.fft.fftfreq(self.n * self.k) * self.k, np.fft.fftfreq(self.m * self.k) * self.k
        ey, ex = (np.complex64(np.exp(-2j * np.pi * f[:, None] * q[None])) * np.float32(np.abs(f) < min(FINE, self.k) / 2 - 1e-6)[:, None] for f in (fy, fx))
        return self.split((ey @ np.float32(v) @ ex.T) / (FINE ** 2 * self.A))

    def move(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = .5 / self.k - .5
        return np.complex64(np.exp(-2j * np.pi * self.uy * (d[1] + r))), np.complex64(np.exp(-2j * np.pi * self.ux * (d[0] + r)))

    def road(self, P: np.ndarray, d: np.ndarray, clear: float) -> np.ndarray:
        ey, ex = self.move(d)
        return P * clear * np.stack([ey[i][:, None] * ex[j][None] for i, j in self.pair])


class _Sum:
    """写真を足しこむ入れ物。B：k²×k² の連立の左、C：右"""

    def __init__(self, w: _Waves):
        self.w = w
        self.low = [(a, b) for a in range(w.A) for b in range(a, w.A)]
        self.B = np.zeros((len(self.low), w.n, w.m), np.complex64)
        self.C = np.zeros((w.A, w.n, w.m), np.complex64)
        self.used = np.zeros((w.n, w.m), np.float32)
        self.lost = np.zeros((w.n, w.m), np.float32)
        self.many = 0

    def add(self, V: np.ndarray, y: np.ndarray, weight: float) -> None:
        Y = FT.fft2(y) * weight
        U = V.conj()
        self.C += U * Y[None]
        U *= weight
        for i, (a, b) in enumerate(self.low):
            self.B[i] += U[a] * V[b]
        self.many += 1

    def with_stars(self, known: np.ndarray, cx: int, cy: int, sky: np.ndarray) -> np.ndarray:
        """C に、写真から引いておいた星の分を戻し、広い空の明るさ sky (n, m) の分を引いた物（星を探すのに使う）。
        区画ごとに、重なる写真のぼけの太さが違っても、空の明るさの段が残らないように、写真と同じぼけに通してから引く"""
        w, k = self.w, self.w.k
        q = known[(np.abs(known[:, 0] - cx - w.m / 2) < w.m / 2) & (np.abs(known[:, 1] - cy - w.n / 2) < w.n / 2)] - [cx - .5 + .5 / k, cy - .5 + .5 / k, 0]
        X = -w.split(np.complex64(FT.fft2(cv2.resize(sky, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR))))
        if len(q):
            fy, fx = np.fft.fftfreq(w.n * k) * k, np.fft.fftfreq(w.m * k) * k
            X += w.split(np.complex64((np.exp(-2j * np.pi * fy[:, None] * q[None, :, 1]) * q[None, :, 2] * k * k) @ np.exp(-2j * np.pi * fx[:, None] * q[None, :, 0]).T))
        out = self.C.copy()
        for i, (a, b) in enumerate(self.low):
            out[a] += self.B[i] * X[b]
            if a != b:
                out[b] += self.B[i].conj() * X[a]
        return out

    def solve(self, calm: float = 0.) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(空の波, 波ごとの雑音の強さ, 波ごとに写真が言っている強さ)。calm：細かい波ほど、証拠がなければ 0 に寄せる強さ"""
        A, w = self.w.A, self.w
        full = np.zeros((w.n, w.m, A, A), np.complex64)
        for i, (a, b) in enumerate(self.low):
            full[..., a, b] = self.B[i]
            full[..., b, a] = self.B[i].conj()
        top = float(max(full[..., a, a].real.max() for a in range(A)))
        said = np.stack([full[..., a, a].real for a in range(A)])
        still = np.full((w.n, w.m, A), FLOOR * top + 1e-30)
        if calm:
            far = np.stack([np.hypot(w.uy[i][:, None], w.ux[j][None]) for i, j in w.pair], -1)
            still = still + calm * top * (far / .5) ** 4
        L = np.linalg.inv(np.complex128(full) + np.eye(A) * still[..., None])
        X = np.einsum("yxab,byx->ayx", L, self.C)
        noise = np.einsum("yxab,yxbc,yxca->ayx", L, full, L, optimize=True).real
        return np.complex64(X), np.float32(noise), said


def _round(w: _Waves, fwhm: float) -> np.ndarray:
    s = fwhm / 2.3548
    fy, fx = np.fft.fftfreq(w.n * w.k) * w.k, np.fft.fftfreq(w.m * w.k) * w.k
    return w.split(np.float32(np.exp(-2 * np.pi ** 2 * s * s * (fy[:, None] ** 2 + fx[None] ** 2))))


def _grain(w: _Waves, G: np.ndarray, noise: np.ndarray) -> float:
    """仕上げた絵の、1 点の雑音（標準偏差）"""
    return float(np.sqrt((np.float64(G) ** 2 * noise).sum() / (w.A ** 2 * w.n * w.m)))


def finest(w: _Waves, noise: np.ndarray, said: np.ndarray, keep: float = KEEP) -> float:
    """仕上げのぼけの太さ：点の見つけやすさを keep より落とさず、途中だけ消えた細かさを持ち上げなくて済む、いちばん細い物。
    ピントのずれた写真では、途中の細かさだけがほとんど写っていない。そこを無理に戻すと、ぼけのわずかな読み違いが、星のまわりの波や、無い星になる"""
    best = np.sqrt(float(said.sum()) * w.A ** 2 / (w.n * w.m))           # 点の明るさ 1 あたりの、いちばん良い「雑音の何倍」
    fy, fx = np.fft.fftfreq(w.n * w.k) * w.k, np.fft.fftfreq(w.m * w.k) * w.k
    far = np.int32(np.hypot(fy[:, None], fx[None]) * 50)                 # 細かさを .02 ごとに分けて、写っている強さの平均を見る
    seen = np.sqrt(np.bincount(far.ravel(), w.join(said).ravel()) / np.maximum(np.bincount(far.ravel()), 1))
    mid = (np.arange(len(seen)) + .5) / 50
    seen = np.maximum(seen / max(float(seen.max()), 1e-30), 1e-9)
    dip = seen < .8 * np.maximum.accumulate(seen[::-1])[::-1]            # もっと細かい所より弱い＝途中だけが消えている
    out, sizes = None, np.geomspace(12, 2.1 / w.k, 90)
    worth = [1 / (2 * np.pi * (f / 2.3548) ** 2) / max(_grain(w, _round(w, f), noise), 1e-30) for f in sizes]
    keep = min(keep, .97 * max(worth) / best)                            # どの太さでも keep に届かない写真では、いちばん良い所の近くまで
    for f, got in zip(sizes, worth):
        s = f / 2.3548
        G = np.exp(-2 * (np.pi * s * mid) ** 2)
        if got >= keep * best and ((G < .02) | (G <= DIP * seen) | ~dip).all():
            out = f
        elif out is not None:
            break
    return float(out or 3.)


def _held(w: _Waves, said: np.ndarray) -> np.ndarray:
    """波ごとの、解いた値をどれだけ使うか（1：そのまま）。もっと細かい所は写っているのに、途中だけが消えている波（ピントのずれ）では、
    ぼけのわずかな読み違いが何十倍にもなって、明るい星のまわりの波紋になる。そこだけを弱める"""
    fy, fx = np.fft.fftfreq(w.n * w.k) * w.k, np.fft.fftfreq(w.m * w.k) * w.k
    far = np.int32(np.hypot(fy[:, None], fx[None]) * 50)
    P = np.sqrt(np.maximum(w.join(said), 0))
    ring = np.sqrt(np.bincount(far.ravel(), (P * P).ravel()) / np.maximum(np.bincount(far.ravel()), 1))
    top = np.maximum.accumulate(ring[::-1])[::-1]
    if not (ring < .8 * top).any():
        return np.ones_like(said)
    return w.split(np.float32(np.clip((P / np.maximum(top[far], 1e-30) - .3) / .5, 0, 1)))


def _covers(seen: list[Seen], use: list, p: np.ndarray, size: tuple) -> np.ndarray:
    """基準の座標の場所 p が、何枚の写真の範囲に入っているか"""
    out = np.zeros(len(p))
    for i in use:
        q = p @ seen[i].move[:, :2].T + seen[i].move[:, 2]
        out += ((q > 0) & (q < np.float64(size[::-1]) - 1)).all(1)
    return out


def _known(seen: list[Seen], use: list, at: int, size: tuple | None = None) -> np.ndarray:
    """何枚もで測った、明るい星の場所と明るさ（基準の座標の x, y, 明るさ）"""
    def table(s):
        q = s.stars if s.over is None else np.vstack([s.stars, s.over])
        miss = np.zeros(len(q))
        if s.miss is not None and len(s.miss) == len(s.stars):
            miss[:len(s.miss)] = s.miss
        return np.column_stack([(q[:, :2] - s.move[:, 2]) @ np.linalg.inv(s.move[:, :2]).T, q[:, 2] / s.clear, miss, np.arange(len(q)) >= len(s.stars)])
    base, all_ = np.zeros((0, 5)), []
    for n in [at, *[n for n in use if n != at]]:                         # 1 枚で読めなかった星も、ほかの写真から
        got = table(seen[n])
        i, j = _pairs(base[:, :2], got[:, :2], np.eye(2, 3), 1.) if len(base) and len(got) else (np.zeros(0, int),) * 2
        for a, b in zip(i, j):
            all_[a].append(got[b])
        new = np.setdiff1d(np.arange(len(got)), j)
        if len(base) and len(new):
            new = new[cKDTree(base[:, :2]).query(got[new, :2])[0] > 1.]
        base = np.vstack([base, got[new]])
        all_ += [[v] for v in got[new]]
    many = np.full(len(base), len(use)) if size is None or not len(base) else _covers(seen, use, base[:, :2], size)
    out = np.array([_agreed(np.array(v)) for v, n in zip(all_, many) if len(v) >= max(1, .3 * n)]).reshape(-1, 4)
    if np.median([seen[i].shape[0] for i in use]) >= THIN and len(out):  # 形が 1 つの星に合わない物（重なった 2 つの星・銀河の芯）は、引かずに解く
        top = np.sort(out[:, 3])[:max(3, len(out) // 3)]
        out = out[out[:, 3] < max(.04, 3 * float(np.median(top)))]
    return out[:, :3]


def _agreed(v: np.ndarray) -> np.ndarray:
    """1 つの星の、何枚もの読み (x, y, 明るさ, 食い違い, 振り切れたか) をまとめる。振り切れていない写真があれば、明るさはそちらから"""
    out = np.median(v[:, :4], 0)
    clean = v[:, 4] == 0
    if not clean.all():
        out[2] = np.median(v[clean, 2]) if clean.sum() >= max(3, .2 * len(v)) else np.quantile(v[:, 2], LEAST)
        out[3] = np.median(v[clean, 3]) if clean.any() else 0.
    return out


def _lift(pic: np.ndarray, err: np.ndarray, known: np.ndarray, fwhm: float, k: int) -> None:
    """明るい星を引いた残りの、引きすぎのへこみを、まわりの空まで戻す（pic と err を書き換える）。

    星のすぐ脇が、まわりの空より暗いことは、本物ではまず無い。星の形の読み違いで説明のつく深さ（星のまん中の DENT 倍）までだけを戻すので、
    ほんとうに暗い所は残る。埋めるだけなので、星は増えない。戻した分は、誤差にも足す"""
    near, out = 2.5 * fwhm * k, 4 * fwhm * k
    q = int(np.ceil(out))
    for x, y, f in known:
        u, v = (x + .5) * k - .5, (y + .5) * k - .5
        x0, y0, x1, y1 = max(int(u) - q, 0), max(int(v) - q, 0), min(int(u) + q + 2, pic.shape[1]), min(int(v) + q + 2, pic.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        cut, doubt = pic[y0:y1, x0:x1], err[y0:y1, x0:x1]
        most = DENT * f / (1.133 * fwhm ** 2)
        if most < float(np.median(doubt)):
            continue
        dy, dx = np.arange(y0, y1)[:, None] - v, np.arange(x0, x1)[None] - u
        far = np.hypot(dy, dx)
        ring = (far > near) & (far < out)
        if ring.sum() < 20:
            continue
        J = np.stack(np.broadcast_arrays(np.ones_like(far), dx / out, dy / out), -1)
        R, v = J[ring], np.float64(cut[ring])                            # まわりの空：傾きのある面（星雲の中の星のため）。となりの星や暗い穴には引っ張られない
        c = np.float64([np.median(v), 0, 0])
        for _ in range(4):
            off = v - R @ c
            mid = np.median(off)
            wide = 1.5 * 1.4826 * np.median(np.abs(off - mid)) + 1e-9
            c = c + np.linalg.lstsq(R, np.clip(off, mid - wide, mid + wide), rcond=None)[0]
        up = np.clip(J @ c - doubt - cut, 0, most) * (far <= near)
        cut += np.float32(up)
        doubt[:] = np.hypot(doubt, up)


def _beams(pic: np.ndarray, known: np.ndarray, s: float, k: int) -> None:
    """引いておいた星を、仕上げの丸いぼけ（標準偏差 s px）で戻す"""
    r = int(np.ceil(5.5 * s * k))
    for x, y, f in known:
        u, v = (x + .5) * k - .5, (y + .5) * k - .5
        x0, y0, x1, y1 = max(int(u) - r, 0), max(int(v) - r, 0), min(int(u) + r + 2, pic.shape[1]), min(int(v) + r + 2, pic.shape[0])
        if x1 > x0 and y1 > y0:
            gx, gy = (np.exp(-.5 * ((np.arange(a, b) - c) / (s * k)) ** 2) for a, b, c in ((x0, x1, u), (y0, y1, v)))
            pic[y0:y1, x0:x1] += np.float32(f / (2 * np.pi * s * s) * gy[:, None] * gx[None])
