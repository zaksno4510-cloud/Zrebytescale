"""検査：直した絵を、もう一度カメラと同じようにぼかして、写っていた物と合うかを見る。

直した絵が本物なら、同じぼけを掛け直せば、元の写りに戻る（雑音の分だけ違う）。雑音より大きく食い違う所は、直した絵が間違っている。
見つけられる：描き足した物・消した物・明るさを切った跡。
見つけられない：ぼけの強さそのものの読み違い（同じ間違ったぼけを掛け直すので、合ってしまう）・写した時に真っ白に振り切れた所。"""
from __future__ import annotations

import cv2
import numpy as np

SURE = 3.          # 食い違いが、雑音のこの倍を超えたら「合わない」
FAINT = .01        # 絵の明暗の幅に対して、これより小さい食い違いは数えない


def misfit(said: np.ndarray, got: np.ndarray, noise, wide: float = 2., faint: float = FAINT, span: float | None = None) -> np.ndarray:
    """場所ごとの食い違い（1 を超えたら、雑音では説明できない）。said：直した絵をぼかし直した物。got：写っていた物（どちらも (h, w)）。
    noise：got の雑音の強さ（数か、雑音の見本の絵）。wide：比べる広さ（px）"""
    even = lambda a: cv2.GaussianBlur(np.float32(a) ** 2, (0, 0), wide)                # noqa: E731
    floor = even(noise) if isinstance(noise, np.ndarray) else np.float32(noise) ** 2
    if span is None:                                                     # 絵の明るさの幅（色味を比べる時は、明るさの幅を渡す）
        low, high = np.percentile(got, (1, 99))
        span = float(high - low)
    return np.sqrt(even(said - got) / (SURE ** 2 * floor + (faint * max(span, 1e-9)) ** 2))


def share(off: np.ndarray, edge: int = 0) -> float:
    """合った所の割合（0〜1）"""
    k = off[edge:-edge, edge:-edge] if edge else off
    return float((k <= 1).mean())
