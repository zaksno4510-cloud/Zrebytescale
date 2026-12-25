# 元：Z-Resocorevec 2026-12-25 版 zreso/work.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""手分け：同じ計算を、いくつかの物に別々に行う所を、CPU の数だけ並べて進める。答えの順番も中身も、一つずつ行った時と同じ。

並べる数は ZRESO_THREADS（無ければ OMP_NUM_THREADS、それも無ければ CPU の数。多くて 8）。1 なら並べない。
"""
from __future__ import annotations

import numpy as np


def median(v):
    """np.median(v) と同じ値（向きの指定なし）。並べ替えを一か所だけで済ませるので、数倍速い"""
    v = np.asarray(v)
    n = v.size
    if not n or v.dtype not in (np.float32, np.float64):
        return np.median(v)
    k = n // 2
    q = np.partition(v, k, axis=None)
    top = q[k:].max()
    if top != top:                                            # 数でない値が混ざっていれば、np.median と同じく、それを返す
        return top
    return q[k] if n % 2 else np.mean(np.array([q[:k].max(), q[k]]))


CUT = 4096                               # 画素：最小二乗の材料を、一度に作る数（CPU の手元の記憶に収まる大きさ）


def gather(terms, wt, e=None):
    """重みつき最小二乗の材料：(JᵀWJ, JᵀWe)。e を渡さなければ JᵀWJ だけ。J をまるごと持つと、画素の数 × 決める数だけの場所が要り、読み書きの待ちで何倍も遅くなるので、少しずつ作って足す。
    terms：画素の範囲 → J の列（決める数だけの並び）　wt：画素ごとの重み（0 以上）　e：残り"""
    S = right = 0.
    for at in range(0, len(wt), CUT):
        s = np.s_[at:at + CUT]
        root, w = np.sqrt(wt[s]), np.stack(terms(s))
        w *= root
        S = S + w @ w.T
        if e is not None:
            right = right + w @ (root * e[s])
    return S if e is None else (S, right)


def pulls(terms, we, area, parts: int):
    """区画ごとの JᵀWe（区画, 決める数）。we：重み × 残り　area：画素ごとの区画の番号"""
    out = 0.
    for at in range(0, len(we), CUT):
        s = np.s_[at:at + CUT]
        out = out + np.stack([np.bincount(area[s], q * we[s], parts) for q in terms(s)], 1)
    return out
