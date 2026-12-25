# 元：長編制作デスク v2.14 anime/linetween.py（Apache-2.0、同じ作者）。要る所だけを写した。
"""In-betweens drawn as lines: the lines of both keys are taken out as strokes, moved, and drawn again each
frame, so a line is never seen twice (the picture in-between of tween.py blends two pictures and a line
that moved far shows double for a few frames).

1. Each key's line art (`lines.strength`) is thinned and traced into strokes (`reink.trace`): points with a
   width, a darkness and the line's colour. The fill under the lines is the key with its lines taken out.
2. Both keys are carried to the bones in between (tween.between_bones): the stroke points by the weights of
   the key's mesh, the fill by the mesh itself.
3. Every point of a stroke of one key is paired with the nearest point of a stroke of the other key that
   runs the same way, within MATCH of the character's height. A point goes the share of the time toward
   its pair, so the two keys' strokes meet on one line. Points of a stroke left without a pair take the
   move of the paired points along the same stroke; a stroke with no pair at all fades.
4. The fills follow the lines (a smooth field made from the strokes' moves) and are blended; the strokes are
   drawn again on top, crisp, with their own widths and colours.

Guide layers (parts.py) a person can draw over each key to steer it:
   rough.png   rough lines are strokes too: they are paired and moved like the picture's lines but never
               drawn — a line where the picture has a gap or none (an open outline, a fold to follow);
   pair.png    strokes drawn in one colour over a line in both keys are the same line: they are paired only
               with each other. A line found in one key only (the far eye in a turn to the side) is drawn
               over in a colour, and a short mark in the same colour where it goes in the other key (the
               edge of the face it goes behind): it then moves there instead of fading."""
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
