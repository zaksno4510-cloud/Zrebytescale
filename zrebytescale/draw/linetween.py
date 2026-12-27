# 元：長編制作デスク v2.14 anime/linetween.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""線の芯を、1 画素の細さに整える。

元のファイル（線の中割り）から写したのは、下の `thin8` と、その目安の `SURE_LINE` だけ。中割りそのものは、このソフトには入っていない。"""
from __future__ import annotations

import numpy as np

from .lines import thin

SURE_LINE = 0.75  # line strength from which a pixel is traced as a stroke


def thin8(mask: np.ndarray) -> np.ndarray:
    """A one-pixel skeleton with the staircase corners taken out (lines.thin leaves 2×2 clumps on diagonals,
    each of them a false junction that cuts a stroke into bits)."""
    sk = np.pad(thin(mask), 1)
    # (the two set 4-neighbours, the two empty 4-neighbours, the empty diagonal between the empty ones)
    N, S, E, W = (-1, 0), (1, 0), (0, 1), (0, -1)
    for (a, b), (c, d) in (((N, E), (S, W)), ((E, S), (W, N)), ((S, W), (N, E)), ((W, N), (E, S))):
        for _ in range(2):
            sh = lambda o: np.roll(sk, (-o[0], -o[1]), axis=(0, 1))
            diag = (c[0] + d[0], c[1] + d[1])
            gone = sk & sh(a) & sh(b) & ~sh(c) & ~sh(d) & ~sh(diag)
            if not gone.any():
                break
            ys, xs = np.nonzero(gone)
            for y, x in zip(ys, xs):                       # one at a time: two corners side by side keep one
                if sk[y + a[0], x + a[1]] and sk[y + b[0], x + b[1]]:
                    sk[y, x] = False
    return sk[1:-1, 1:-1]
